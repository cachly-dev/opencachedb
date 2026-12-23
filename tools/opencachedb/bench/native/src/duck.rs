//! DuckDB, im Prozess, über seine C-API. Pakete gehen als Arrow-Spalten durch den Appender, dem schnellsten Weg hinein.
//! Einzelne Anfragen sind vorbereitete Anweisungen auf dem Primärschlüssel.

use std::sync::{Arc, Mutex};

use arrow_array::{ArrayRef, BooleanArray, Int64Array, RecordBatch, StringArray, UInt64Array};
use duckdb::{params, params_from_iter, Connection, Row};
use opencachedb_hot::{Record, TenantId, UsageEvent};

use crate::{kind, on_conflict, Client, System, TopCost, COLUMNS, MANY, TOP_COST};

pub struct Duck(Mutex<Connection>);

pub struct DuckClient {
    con: Connection,
    put: String,
    put_many: String,
    get: String,
    get_many: String,
}

const TYPES: &str =
    "tenant_id VARCHAR, record_id VARCHAR, ts_ms BIGINT, event VARCHAR, query_hash VARCHAR, hit BOOLEAN, \
    latency_us UBIGINT, cost_tokens UBIGINT, lesson_row_id UBIGINT, injected_tokens UBIGINT, prevented_tokens UBIGINT, \
    prevented_error BOOLEAN";

fn event(r: &Row<'_>) -> duckdb::Result<UsageEvent> {
    Ok(UsageEvent {
        ts_ms: r.get(0)?,
        event: kind(r.get_ref(1)?.as_str()?),
        query_hash: r.get(2)?,
        hit: r.get(3)?,
        latency_us: r.get(4)?,
        cost_tokens: r.get(5)?,
        lesson_row_id: r.get(6)?,
        injected_tokens: r.get(7)?,
        prevented_tokens: r.get(8)?,
        prevented_error: r.get(9)?,
    })
}

fn columns(tenant: &TenantId, rows: &[Record]) -> RecordBatch {
    let num = |f: fn(&UsageEvent) -> Option<u64>| {
        Arc::new(UInt64Array::from_iter(rows.iter().map(|r| f(&r.event)))) as ArrayRef
    };
    let flag = |f: fn(&UsageEvent) -> Option<bool>| {
        Arc::new(BooleanArray::from_iter(rows.iter().map(|r| f(&r.event)))) as ArrayRef
    };
    let tenants = StringArray::from_iter_values(rows.iter().map(|_| tenant.as_str()));
    let all: [ArrayRef; 12] = [
        Arc::new(tenants),
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| &r.id))),
        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.event.ts_ms))),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.event.event.as_str()),
        )),
        Arc::new(StringArray::from_iter(
            rows.iter().map(|r| r.event.query_hash.as_deref()),
        )),
        flag(|e| e.hit),
        num(|e| e.latency_us),
        num(|e| e.cost_tokens),
        num(|e| e.lesson_row_id),
        num(|e| e.injected_tokens),
        num(|e| e.prevented_tokens),
        flag(|e| e.prevented_error),
    ];
    RecordBatch::try_from_iter_with_nullable(COLUMNS.into_iter().zip(all).map(|(n, a)| (n, a, true))).unwrap()
}

/// Wiederholt, wenn ein anderer Client denselben Block geändert hat. Der neue Versuch zählt zur Latenz.
fn retry(mut f: impl FnMut() -> duckdb::Result<()>) {
    while let Err(e) = f() {
        assert!(e.to_string().contains("onflict"), "{e}");
    }
}

impl System for Duck {
    type Client<'a> = DuckClient;
    fn open(target: &str, strict: bool) -> Self {
        assert!(strict, "DuckDB kennt keine schwächere Einstellung");
        let con = Connection::open(target).unwrap();
        con.execute_batch(&format!(
            "CREATE TABLE IF NOT EXISTS records ({TYPES}, PRIMARY KEY (tenant_id, record_id))"
        ))
        .unwrap();
        Duck(Mutex::new(con))
    }
    fn client(&self) -> DuckClient {
        let con = self.0.lock().unwrap().try_clone().unwrap();
        con.execute_batch(&format!("CREATE TEMP TABLE staging ({TYPES})"))
            .unwrap();
        let (all, fields) = (COLUMNS.join(", "), COLUMNS[2..].join(", "));
        DuckClient {
            con,
            put: format!(
                "INSERT INTO records ({all}) VALUES ({}) {}",
                ["?"; 12].join(", "),
                on_conflict()
            ),
            put_many: format!("INSERT INTO records SELECT * FROM staging {}", on_conflict()),
            get: format!("SELECT {fields} FROM records WHERE tenant_id = ? AND record_id = ?"),
            get_many: format!(
                "SELECT {fields} FROM records WHERE tenant_id = ? AND record_id IN ({})",
                ["?"; MANY].join(", ")
            ),
        }
    }
    fn flush(&self) -> bool {
        self.0.lock().unwrap().execute_batch("CHECKPOINT").unwrap();
        true
    }
    fn warm(&self) {
        let con = self.0.lock().unwrap();
        con.execute_batch("SELECT count(DISTINCT COLUMNS(*)) FROM records")
            .unwrap();
        // Kleine Anfragen sind ohne Hilfsthreads schneller. Clients laufen weiter nebeneinander; Laden und SQL nutzen alle.
        con.execute_batch("SET threads = 1").unwrap();
    }
}

impl Client for DuckClient {
    fn insert(&mut self, tenant: &TenantId, rows: &[Record]) {
        let tx = self.con.transaction().unwrap();
        let mut a = tx.appender("records").unwrap();
        a.append_record_batch(columns(tenant, rows)).unwrap();
        a.flush().unwrap();
        drop(a);
        tx.commit().unwrap();
    }
    fn put_many(&mut self, tenant: &TenantId, rows: &[Record]) {
        let batch = columns(tenant, rows);
        retry(|| {
            let tx = self.con.transaction()?;
            let mut a = tx.appender_to_catalog_and_db("staging", "temp", "main")?;
            a.append_record_batch(batch.clone())?;
            a.flush()?;
            drop(a);
            tx.prepare_cached(&self.put_many)?.execute([])?;
            tx.prepare_cached("DELETE FROM staging")?.execute([])?;
            tx.commit()
        });
    }
    fn put(&mut self, tenant: &TenantId, id: &str, e: &UsageEvent) {
        let mut s = self.con.prepare_cached(&self.put).unwrap();
        retry(|| {
            s.execute(params![
                tenant.as_str(),
                id,
                e.ts_ms,
                e.event.as_str(),
                e.query_hash,
                e.hit,
                e.latency_us,
                e.cost_tokens,
                e.lesson_row_id,
                e.injected_tokens,
                e.prevented_tokens,
                e.prevented_error
            ])
            .map(|_| ())
        });
    }
    fn get(&mut self, tenant: &TenantId, id: &str) -> Option<UsageEvent> {
        let mut s = self.con.prepare_cached(&self.get).unwrap();
        let mut rows = s.query(params![tenant.as_str(), id]).unwrap();
        rows.next().unwrap().map(|r| event(r).unwrap())
    }
    fn get_many(&mut self, tenant: &TenantId, ids: &[String]) -> Vec<UsageEvent> {
        let mut s = self.con.prepare_cached(&self.get_many).unwrap();
        let p = std::iter::once(tenant.as_str()).chain(ids.iter().map(String::as_str));
        let rows = s.query_map(params_from_iter(p), event).unwrap();
        rows.map(Result::unwrap).collect()
    }
    fn delete(&mut self, tenant: &TenantId, id: &str) {
        let sql = "DELETE FROM records WHERE tenant_id = ? AND record_id = ?";
        self.con.execute(sql, params![tenant.as_str(), id]).unwrap();
    }
    fn top_cost(&mut self, tenant: &TenantId) -> Option<TopCost> {
        let mut s = self.con.prepare_cached(TOP_COST).unwrap();
        let rows = s
            .query_map([tenant.as_str()], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap();
        Some(rows.map(Result::unwrap).collect())
    }
}
