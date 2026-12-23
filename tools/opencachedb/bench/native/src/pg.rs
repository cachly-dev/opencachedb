//! PostgreSQL über einen Unix-Socket. Pakete gehen mit binärem COPY hinein, alles andere über vorbereitete Anweisungen auf
//! dem Primärschlüssel. Ohne Row-Level-Security: sie kostet Zeit, und Valkey, Redis, RocksDB und DuckDB haben hier auch
//! nur den Mandanten im Schlüssel. `fillfactor = 85` lässt Platz für HOT-Updates, das machte sie in Vorversuchen schneller.

use opencachedb_hot::{Record, TenantId, UsageEvent};
use postgres::binary_copy::BinaryCopyInWriter;
use postgres::types::{ToSql, Type};
use postgres::{Client as Connection, NoTls, Row, Statement};

use crate::{kind, on_conflict, Client, System, TopCost, COLUMNS, TOP_COST};

pub struct Pg {
    dsn: String,
    strict: bool,
}

pub struct PgClient {
    con: Connection,
    put: Statement,
    put_many: Statement,
    get: Statement,
    get_many: Statement,
    top_cost: Statement,
}

const TYPES: [Type; 12] = [
    Type::TEXT,
    Type::TEXT,
    Type::INT8,
    Type::TEXT,
    Type::TEXT,
    Type::BOOL,
    Type::INT8,
    Type::INT8,
    Type::INT8,
    Type::INT8,
    Type::INT8,
    Type::BOOL,
];

fn event(r: &Row) -> UsageEvent {
    let n = |i| r.get::<_, Option<i64>>(i).map(|v| v as u64);
    UsageEvent {
        ts_ms: r.get(0),
        event: kind(r.get(1)),
        query_hash: r.get(2),
        hit: r.get(3),
        latency_us: n(4),
        cost_tokens: n(5),
        lesson_row_id: n(6),
        injected_tokens: n(7),
        prevented_tokens: n(8),
        prevented_error: r.get(9),
    }
}

fn n(v: Option<u64>) -> Option<i64> {
    v.map(|v| v as i64)
}

/// Ruft `f` mit den zwölf Werten der Zeile auf.
fn with_values<T>(tenant: &str, id: &str, e: &UsageEvent, f: impl FnOnce(&[&(dyn ToSql + Sync)]) -> T) -> T {
    f(&[
        &tenant,
        &id,
        &e.ts_ms,
        &e.event.as_str(),
        &e.query_hash,
        &e.hit,
        &n(e.latency_us),
        &n(e.cost_tokens),
        &n(e.lesson_row_id),
        &n(e.injected_tokens),
        &n(e.prevented_tokens),
        &e.prevented_error,
    ])
}

impl System for Pg {
    type Client<'a> = PgClient;
    fn open(target: &str, strict: bool) -> Self {
        let mut con = Connection::connect(target, NoTls).unwrap();
        con.batch_execute(
            "SET client_min_messages = warning; CREATE TABLE IF NOT EXISTS records (tenant_id text, record_id text, \
             ts_ms bigint, event text, query_hash text, hit boolean, latency_us bigint, cost_tokens bigint, \
             lesson_row_id bigint, injected_tokens bigint, prevented_tokens bigint, prevented_error boolean, \
             PRIMARY KEY (tenant_id, record_id)) WITH (fillfactor = 85)",
        )
        .unwrap();
        Pg {
            dsn: target.to_owned(),
            strict,
        }
    }
    fn client(&self) -> PgClient {
        let mut con = Connection::connect(&self.dsn, NoTls).unwrap();
        if !self.strict {
            con.batch_execute("SET synchronous_commit = off").unwrap();
        }
        let (all, fields) = (COLUMNS.join(", "), COLUMNS[2..].join(", "));
        let marks: Vec<_> = (1..=12).map(|i| format!("${i}")).collect();
        let put = format!(
            "INSERT INTO records ({all}) VALUES ({}) {}",
            marks.join(", "),
            on_conflict()
        );
        // Eine Anweisung mit Feldern statt hundert einzelner.
        let put_many = format!(
            "INSERT INTO records ({all}) SELECT * FROM unnest($1::text[], $2::text[], $3::bigint[], $4::text[], \
             $5::text[], $6::boolean[], $7::bigint[], $8::bigint[], $9::bigint[], $10::bigint[], $11::bigint[], \
             $12::boolean[]) {}",
            on_conflict()
        );
        let get = format!("SELECT {fields} FROM records WHERE tenant_id = $1 AND record_id = ");
        PgClient {
            put: con.prepare(&put).unwrap(),
            put_many: con.prepare(&put_many).unwrap(),
            get: con.prepare(&format!("{get}$2")).unwrap(),
            get_many: con.prepare(&format!("{get}ANY($2)")).unwrap(),
            top_cost: con.prepare(TOP_COST).unwrap(),
            con,
        }
    }
    fn settle(&self) {
        let mut con = self.client().con;
        con.batch_execute("VACUUM (FREEZE, ANALYZE) records").unwrap();
        con.batch_execute("CHECKPOINT").unwrap();
    }
    fn warm(&self) {
        let mut con = self.client().con;
        con.batch_execute("SELECT sum(cost_tokens) FROM records").unwrap();
        con.batch_execute("SET enable_seqscan = off; SELECT max(ts_ms) FROM (SELECT ts_ms FROM records ORDER BY tenant_id, record_id) t")
            .unwrap();
    }
}

impl Client for PgClient {
    fn insert(&mut self, tenant: &TenantId, rows: &[Record]) {
        let sink = self.con.copy_in("COPY records FROM STDIN (FORMAT binary)").unwrap();
        let mut w = BinaryCopyInWriter::new(sink, &TYPES);
        for r in rows {
            with_values(tenant.as_str(), &r.id, &r.event, |v| {
                w.write_raw(v.iter().map(|v| *v as &dyn ToSql)).unwrap();
            });
        }
        assert_eq!(w.finish().unwrap(), rows.len() as u64);
    }
    fn put_many(&mut self, tenant: &TenantId, rows: &[Record]) {
        fn col<'a, T>(rows: &'a [Record], f: impl Fn(&'a UsageEvent) -> T) -> Vec<T> {
            rows.iter().map(|r| f(&r.event)).collect()
        }
        let ids: Vec<_> = rows.iter().map(|r| r.id.as_str()).collect();
        let done = self
            .con
            .execute(
                &self.put_many,
                &[
                    &vec![tenant.as_str(); rows.len()],
                    &ids,
                    &col(rows, |e| e.ts_ms),
                    &col(rows, |e| e.event.as_str()),
                    &col(rows, |e| e.query_hash.as_deref()),
                    &col(rows, |e| e.hit),
                    &col(rows, |e| n(e.latency_us)),
                    &col(rows, |e| n(e.cost_tokens)),
                    &col(rows, |e| n(e.lesson_row_id)),
                    &col(rows, |e| n(e.injected_tokens)),
                    &col(rows, |e| n(e.prevented_tokens)),
                    &col(rows, |e| e.prevented_error),
                ],
            )
            .unwrap();
        assert_eq!(done, rows.len() as u64);
    }
    fn put(&mut self, tenant: &TenantId, id: &str, event: &UsageEvent) {
        with_values(tenant.as_str(), id, event, |v| self.con.execute(&self.put, v).unwrap());
    }
    fn get(&mut self, tenant: &TenantId, id: &str) -> Option<UsageEvent> {
        let r = self.con.query_opt(&self.get, &[&tenant.as_str(), &id]).unwrap();
        r.as_ref().map(event)
    }
    fn get_many(&mut self, tenant: &TenantId, ids: &[String]) -> Vec<UsageEvent> {
        let rows = self.con.query(&self.get_many, &[&tenant.as_str(), &ids]).unwrap();
        rows.iter().map(event).collect()
    }
    fn delete(&mut self, tenant: &TenantId, id: &str) {
        let sql = "DELETE FROM records WHERE tenant_id = $1 AND record_id = $2";
        self.con.execute(sql, &[&tenant.as_str(), &id]).unwrap();
    }
    fn top_cost(&mut self, tenant: &TenantId) -> Option<TopCost> {
        let rows = self.con.query(&self.top_cost, &[&tenant.as_str()]).unwrap();
        Some(rows.iter().map(|r| (r.get(0), r.get(1), r.get(2))).collect())
    }
}
