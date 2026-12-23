//! Zehn Abfragen aus ClickBench auf einer Tabelle `hits`, für openCacheDB, DuckDB und PostgreSQL. RocksDB, Valkey und Redis
//! haben keine Abfragesprache und keine Spalten.
//!
//! openCacheDB hat ein festes Schema. `hits` steht deshalb darin so: `EventTime` in `ts_ms`, `URL` in `query_hash` (höchstens
//! 128 Byte), `IsRefresh` in `hit`, `DontCountHits` in `prevented_error`, `RegionID` in `latency_us`, `AdvEngineID` in
//! `cost_tokens`, `UserID` in `lesson_row_id`, `ResolutionWidth` in `injected_tokens`, `CounterID` in `prevented_tokens`. So
//! liegt auch die Quelldatei vor. DuckDB und PostgreSQL bekommen die Namen und die schmalen Typen aus ClickBench.
//!
//! **openCacheDB hat keine SQL-Maschine in Rust.** Seine Abfragen sind hier von Hand geschrieben, über [`Ingestor::scan`].
//! Das spart Parser, Planer und allgemeine Operatoren. Zum Vergleich gibt es dieselben Dateien durch DuckDBs SQL (`sql`).

use std::collections::VecDeque;
use std::fs::File;
use std::hash::{BuildHasher, Hash};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Barrier, Mutex};
use std::time::{Instant, SystemTime};

use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, UInt64Type};
use arrow_array::{BooleanArray, RecordBatch, StringArray};
use duckdb::types::ValueRef;
use hashbrown::{DefaultHashBuilder, HashMap, HashSet};
use opencachedb_ingest::{Config, Filter, Ingestor, Metric, TenantId};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use postgres::binary_copy::BinaryCopyInWriter;
use postgres::types::Type;
use postgres::NoTls;
use serde_json::{json, Value};

use crate::{cpu_seconds, status_kib};

/// Nummer der Zeile in ClickBenchs `queries.sql` und Text. Abweichungen: ein zweites Sortierfeld, damit bei Gleichstand alle
/// dieselbe Antwort geben; `AVG` als `FLOAT8`; in 43 `EventTime` statt `EventDate`, und kein `OFFSET 1000`, weil es dafür
/// bei so wenigen Zeilen zu wenige Minuten gibt.
const QUERIES: [(u32, &str); 10] = [
    (1, "SELECT COUNT(*) FROM hits"),
    (2, "SELECT COUNT(*) FROM hits WHERE AdvEngineID <> 0"),
    (
        3,
        "SELECT SUM(AdvEngineID), COUNT(*), AVG(ResolutionWidth)::FLOAT8 FROM hits",
    ),
    (5, "SELECT COUNT(DISTINCT UserID) FROM hits"),
    (
        8,
        "SELECT AdvEngineID, COUNT(*) FROM hits WHERE AdvEngineID <> 0 GROUP BY AdvEngineID \
         ORDER BY COUNT(*) DESC, AdvEngineID",
    ),
    (
        9,
        "SELECT RegionID, COUNT(DISTINCT UserID) AS u FROM hits GROUP BY RegionID ORDER BY u DESC, RegionID LIMIT 10",
    ),
    (
        16,
        "SELECT UserID, COUNT(*) FROM hits GROUP BY UserID ORDER BY COUNT(*) DESC, UserID LIMIT 10",
    ),
    (21, "SELECT COUNT(*) FROM hits WHERE URL LIKE '%google%'"),
    (
        34,
        "SELECT URL, COUNT(*) AS c FROM hits GROUP BY URL ORDER BY c DESC, URL LIMIT 10",
    ),
    (
        43,
        "SELECT DATE_TRUNC('minute', EventTime) AS M, COUNT(*) AS PageViews FROM hits WHERE CounterID = 62 \
         AND EventTime >= '2013-07-14' AND EventTime < '2013-07-16' AND NOT IsRefresh AND NOT DontCountHits \
         GROUP BY DATE_TRUNC('minute', EventTime) ORDER BY DATE_TRUNC('minute', EventTime) LIMIT 10",
    ),
];
const DAY: i64 = 86_400_000;
const JULY_14: i64 = 15_900 * DAY;

type Rows = Vec<Vec<Value>>;

trait Hits {
    fn open(target: &str, variant: &str) -> Self;
    /// `nr` ist die Nummer aus [`QUERIES`].
    fn query(&mut self, nr: u32, sql: &str) -> Rows;
}

// ------------------------------------------------------------------ openCacheDB

struct Ocdb(Ingestor);

fn tenant() -> TenantId {
    TenantId::new("hits").unwrap()
}

/// Verteilt die Pakete auf alle Kerne. Je Thread ein Zwischenstand.
fn fold<'a, T: Default + Send>(b: &'a [RecordBatch], f: impl Fn(&mut T, &'a RecordBatch) + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let work = || {
        let mut state = T::default();
        while let Some(b) = b.get(next.fetch_add(1, Ordering::Relaxed)) {
            f(&mut state, b);
        }
        state
    };
    std::thread::scope(|s| {
        let threads: Vec<_> = (0..cores()).map(|_| s.spawn(work)).collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    })
}

fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

fn numbers(b: &RecordBatch, m: Metric) -> &[u64] {
    b.column(m as usize).as_primitive::<UInt64Type>().values()
}

fn urls(b: &RecordBatch) -> &StringArray {
    b.column(2).as_string()
}

type Counts<K> = HashMap<K, i64>;

/// Je Thread so viele Teile, nach dem Streuwert des Schlüssels. Gleiche Teile lassen sich nebeneinander zusammenführen.
const PARTS: usize = 16;

fn part<K: Hash>(seed: &DefaultHashBuilder, k: &K) -> usize {
    seed.hash_one(k) as usize % PARTS
}

/// Führt Teil `p` aller Threads zusammen, für alle `p` auf allen Kernen.
fn merge<T: Send, R: Send>(threads: Vec<Vec<T>>, join: impl Fn(Vec<T>) -> R + Sync) -> Vec<R> {
    let mut parts: Vec<Vec<T>> = (0..PARTS).map(|_| Vec::new()).collect();
    for t in threads {
        parts.iter_mut().zip(t).for_each(|(p, t)| p.push(t));
    }
    let (todo, done) = (Mutex::new(parts), Mutex::new(Vec::new()));
    std::thread::scope(|s| {
        for _ in 0..cores() {
            s.spawn(|| loop {
                let next = todo.lock().unwrap().pop();
                let Some(p) = next else { return };
                let r = join(p);
                done.lock().unwrap().push(r);
            });
        }
    });
    done.into_inner().unwrap()
}

/// Anzahl je Schlüssel, in Teilen mit verschiedenen Schlüsseln.
fn count<'a, K: Hash + Eq + Send, I: Iterator<Item = K>>(
    b: &'a [RecordBatch],
    keys: impl Fn(&'a RecordBatch) -> I + Sync,
) -> Vec<Counts<K>> {
    let seed = DefaultHashBuilder::default();
    let threads = fold(b, |m: &mut Vec<Counts<K>>, b| {
        m.resize_with(PARTS, Counts::new);
        keys(b).for_each(|k| *m[part(&seed, &k)].entry(k).or_default() += 1);
    });
    merge(threads, |maps| {
        let add = |mut a: Counts<K>, b: Counts<K>| {
            b.into_iter().for_each(|(k, n)| *a.entry(k).or_default() += n);
            a
        };
        maps.into_iter().reduce(add).unwrap_or_default()
    })
}

/// Verschiedene Werte, in Teilen ohne Überschneidung.
fn distinct<'a, K: Hash + Eq + Send, I: Iterator<Item = K>>(
    b: &'a [RecordBatch],
    keys: impl Fn(&'a RecordBatch) -> I + Sync,
) -> Vec<HashSet<K>> {
    let seed = DefaultHashBuilder::default();
    let threads = fold(b, |s: &mut Vec<HashSet<K>>, b| {
        s.resize_with(PARTS, HashSet::new);
        keys(b).for_each(|k| {
            s[part(&seed, &k)].insert(k);
        });
    });
    merge(threads, |sets| {
        let add = |mut a: HashSet<K>, b| {
            a.extend(b);
            a
        };
        sets.into_iter().reduce(add).unwrap_or_default()
    })
}

/// Größte Zahl zuerst, bei Gleichstand der kleinere Schlüssel.
fn top<K: Ord>(counts: Vec<Counts<K>>, n: usize, json: impl Fn(&K) -> Value) -> Rows {
    let mut v: Vec<_> = counts.into_iter().flatten().collect();
    let order = |a: &(K, i64), b: &(K, i64)| (b.1, &a.0).cmp(&(a.1, &b.0));
    if v.len() > n {
        v.select_nth_unstable_by(n, order);
        v.truncate(n);
    }
    v.sort_unstable_by(order);
    v.iter().map(|(k, c)| vec![json(k), json!(c)]).collect()
}

impl Hits for Ocdb {
    /// `variant`: Größe des Block-Caches in MiB, oder `default`.
    fn open(target: &str, variant: &str) -> Self {
        let mut c = Config::default();
        if variant != "default" {
            c.block_cache_bytes = variant.parse::<usize>().unwrap() << 20;
        }
        Ocdb(Ingestor::open(Path::new(target), c).unwrap())
    }

    fn query(&mut self, nr: u32, _: &str) -> Rows {
        let read = |ts_ms, at_least| self.0.scan(&tenant(), &Filter { ts_ms, at_least }).unwrap().batches;
        let all = || read(i64::MIN..i64::MAX, None);
        let ads = || read(i64::MIN..i64::MAX, Some((Metric::CostTokens, 1)));
        let users = |b| numbers(b, Metric::LessonRowId).iter().copied();
        match nr {
            // Wie DuckDB: die Zeilenzahl steht in den Metadaten.
            1 => vec![vec![json!(self.0.snapshot(&tenant()).rows())]],
            2 => vec![vec![json!(ads().iter().map(RecordBatch::num_rows).sum::<usize>())]],
            3 => {
                let b = all();
                let parts = fold(&b, |s: &mut (u64, u64, u64), b| {
                    s.0 += numbers(b, Metric::CostTokens).iter().sum::<u64>();
                    s.1 += b.num_rows() as u64;
                    s.2 += numbers(b, Metric::InjectedTokens).iter().sum::<u64>();
                });
                let s = parts.iter().fold((0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
                vec![vec![json!(s.0), json!(s.1), json!(s.2 as f64 / s.1 as f64)]]
            }
            5 => vec![vec![json!(distinct(&all(), users)
                .iter()
                .map(HashSet::len)
                .sum::<usize>())]],
            8 => {
                let b = ads();
                let engines = |b| numbers(b, Metric::CostTokens).iter().copied();
                top(count(&b, engines), usize::MAX, |k| json!(k))
            }
            9 => {
                let pairs = |b| {
                    let region = numbers(b, Metric::LatencyUs).iter().copied();
                    region.zip(numbers(b, Metric::LessonRowId).iter().copied())
                };
                let mut regions = Counts::new();
                for (region, _) in distinct(&all(), pairs).into_iter().flatten() {
                    *regions.entry(region).or_default() += 1;
                }
                top(vec![regions], 10, |k| json!(k))
            }
            16 => top(count(&all(), users), 10, |k| json!(k)),
            21 => {
                let google = memchr::memmem::Finder::new("google");
                let parts = fold(&all(), |n: &mut usize, b| {
                    let urls = urls(b).iter().flatten();
                    *n += urls.filter(|u| google.find(u.as_bytes()).is_some()).count();
                });
                vec![vec![json!(parts.iter().sum::<usize>())]]
            }
            34 => top(count(&all(), |b| urls(b).iter().flatten()), 10, |k| json!(k)),
            43 => {
                // Nur nach Zeit: das gibt Ausschnitte ohne Kopie. `CounterID >= 62` träfe fast alles und kopierte es.
                let b = read(JULY_14..JULY_14 + 2 * DAY, None);
                let minutes = count(&b, |b| {
                    let ts = b.column(0).as_primitive::<Int64Type>().values();
                    let counter = numbers(b, Metric::PreventedTokens);
                    let (refresh, skip) = (b.column(3).as_boolean(), b.column(9).as_boolean());
                    let fits = move |i: &usize| counter[*i] == 62 && !refresh.value(*i) && !skip.value(*i);
                    (0..b.num_rows()).filter(fits).map(|i| ts[i] - ts[i] % 60_000)
                });
                let mut v: Vec<_> = minutes.into_iter().flatten().collect();
                v.sort_unstable();
                v.truncate(10);
                v.into_iter().map(|(m, n)| vec![json!(m), json!(n)]).collect()
            }
            other => panic!("unbekannte Abfrage {other}"),
        }
    }
}

// ------------------------------------------------------------------ DuckDB

struct Duck(duckdb::Connection);

const DUCK_COLUMNS: &str = "epoch_ms(ts_ms) AS EventTime, query_hash AS URL, hit AS IsRefresh, \
    prevented_error AS DontCountHits, latency_us::INTEGER AS RegionID, cost_tokens::SMALLINT AS AdvEngineID, \
    lesson_row_id::BIGINT AS UserID, injected_tokens::SMALLINT AS ResolutionWidth, prevented_tokens::INTEGER AS CounterID";

impl Hits for Duck {
    /// `sql`: `target` ist ein Ordner von openCacheDB, gelesen werden dessen Parquet-Dateien.
    fn open(target: &str, variant: &str) -> Self {
        if variant != "sql" {
            return Duck(duckdb::Connection::open(target).unwrap());
        }
        let now = Ingestor::open(Path::new(target), Config::default())
            .unwrap()
            .snapshot(&tenant());
        assert!(now.hot.is_empty(), "nach dem Verdichten steht alles in Dateien");
        let files: Vec<_> = now.files.iter().map(|f| format!("'{}'", f.path.display())).collect();
        let con = duckdb::Connection::open_in_memory().unwrap();
        con.execute_batch(&format!(
            "SET parquet_metadata_cache = true; CREATE VIEW hits AS SELECT {DUCK_COLUMNS} FROM read_parquet([{}])",
            files.join(", ")
        ))
        .unwrap();
        Duck(con)
    }

    fn query(&mut self, _: u32, sql: &str) -> Rows {
        let mut s = self.0.prepare_cached(sql).unwrap();
        let mut rows = s.query([]).unwrap();
        let mut out = Rows::new();
        while let Some(r) = rows.next().unwrap() {
            let cell = |i| match r.get_ref(i).unwrap() {
                ValueRef::SmallInt(v) => json!(v),
                ValueRef::Int(v) => json!(v),
                ValueRef::BigInt(v) => json!(v),
                ValueRef::HugeInt(v) => json!(v as i64),
                ValueRef::Double(v) => json!(v),
                ValueRef::Timestamp(unit, v) => json!(unit.to_micros(v) / 1000),
                ValueRef::Text(v) => json!(std::str::from_utf8(v).unwrap()),
                other => panic!("unerwartet: {other:?}"),
            };
            out.push((0..r.as_ref().column_count()).map(cell).collect());
        }
        out
    }
}

// ------------------------------------------------------------------ PostgreSQL

struct Pg(postgres::Client);

const PG_TYPES: [Type; 9] = [
    Type::TIMESTAMP,
    Type::TEXT,
    Type::BOOL,
    Type::BOOL,
    Type::INT4,
    Type::INT2,
    Type::INT8,
    Type::INT2,
    Type::INT4,
];

impl Hits for Pg {
    /// Ein Leser darf alle Kerne nehmen und genug Speicher, damit Gruppen nicht auf die Platte ausweichen.
    fn open(target: &str, _: &str) -> Self {
        let mut con = postgres::Client::connect(target, NoTls).unwrap();
        con.batch_execute("SET max_parallel_workers_per_gather = 4; SET work_mem = '512MB'; SET jit = off")
            .unwrap();
        Pg(con)
    }

    fn query(&mut self, _: u32, sql: &str) -> Rows {
        let rows = self.0.query(sql, &[]).unwrap();
        let row = |r: &postgres::Row| {
            let cell = |(i, c): (usize, &postgres::Column)| match *c.type_() {
                Type::INT2 => json!(r.get::<_, i16>(i)),
                Type::INT4 => json!(r.get::<_, i32>(i)),
                Type::INT8 => json!(r.get::<_, i64>(i)),
                Type::FLOAT8 => json!(r.get::<_, f64>(i)),
                Type::TEXT => json!(r.get::<_, &str>(i)),
                Type::TIMESTAMP => {
                    let t = r.get::<_, SystemTime>(i).duration_since(SystemTime::UNIX_EPOCH);
                    json!(t.unwrap().as_millis() as u64)
                }
                ref other => panic!("unerwartet: {other}"),
            };
            r.columns().iter().enumerate().map(cell).collect()
        };
        rows.iter().map(row).collect()
    }
}

fn copy_in(con: &mut postgres::Client, b: &RecordBatch) {
    let flag = |c: &str| b[c].as_boolean().clone();
    let num = |c: &str| b[c].as_primitive::<UInt64Type>().values().clone();
    let (ts, url) = (b["ts_ms"].as_primitive::<Int64Type>().values(), urls(b));
    let (refresh, skip): (BooleanArray, BooleanArray) = (flag("hit"), flag("prevented_error"));
    let (region, engine, user) = (num("latency_us"), num("cost_tokens"), num("lesson_row_id"));
    let (width, counter) = (num("injected_tokens"), num("prevented_tokens"));
    let sink = con.copy_in("COPY hits FROM STDIN (FORMAT binary)").unwrap();
    let mut w = BinaryCopyInWriter::new(sink, &PG_TYPES);
    for i in 0..b.num_rows() {
        w.write(&[
            &(SystemTime::UNIX_EPOCH + std::time::Duration::from_millis(ts[i] as u64)),
            &url.value(i),
            &refresh.value(i),
            &skip.value(i),
            &(region[i] as i32),
            &(engine[i] as i16),
            &(user[i] as i64),
            &(width[i] as i16),
            &(counter[i] as i32),
        ])
        .unwrap();
    }
    assert_eq!(w.finish().unwrap(), b.num_rows() as u64);
}

// ------------------------------------------------------------------ Ablauf

/// Vier Schreiber teilen sich die Pakete. Die Uhr läuft ab dem gemeinsamen Start.
fn share<C: Send>(clients: Vec<C>, batches: Vec<RecordBatch>, write: impl Fn(&mut C, RecordBatch) + Sync) -> Instant {
    let (todo, gate) = (Mutex::new(VecDeque::from(batches)), Barrier::new(clients.len() + 1));
    std::thread::scope(|s| {
        for mut c in clients {
            let (todo, gate, write) = (&todo, &gate, &write);
            s.spawn(move || {
                gate.wait();
                loop {
                    let next = todo.lock().unwrap().pop_front();
                    let Some(b) = next else { return };
                    write(&mut c, b);
                }
            });
        }
        gate.wait();
        Instant::now()
    })
}

/// Massenimport auf dem schnellsten Weg des Systems, dann die Pflege danach. Die Zeilen liegen vorher typisiert im Speicher.
fn load(system: &str, target: &str, source: &str) {
    const WRITERS: usize = 4;
    let read = |rows| -> Vec<RecordBatch> {
        let file = ParquetRecordBatchReaderBuilder::try_new(File::open(source).unwrap()).unwrap();
        file.with_batch_size(rows)
            .build()
            .unwrap()
            .map(Result::unwrap)
            .collect()
    };
    let mut info = json!({});
    let (start, cpu, loaded);
    match system {
        "openCacheDB" => {
            let own =
                |b: RecordBatch| RecordBatch::try_new(opencachedb_ingest::schema(), b.columns().to_vec()).unwrap();
            let batches = read(Config::default().max_rows).into_iter().map(own).collect();
            info["rss_before_kib"] = status_kib("VmRSS").into();
            let ing = Ingestor::open(Path::new(target), Config::default()).unwrap();
            cpu = cpu_seconds();
            start = share(vec![(); WRITERS], batches, |(), b| {
                ing.submit_columns(&tenant(), b).unwrap().wait().unwrap();
            });
            loaded = start.elapsed();
            ing.compact().unwrap();
            info["settled_seconds"] = start.elapsed().as_secs_f64().into();
            assert_eq!(ing.background_error(), None);
            let files = &ing.snapshot(&tenant()).files;
            let bytes = files.iter().map(|f| f.path.metadata().unwrap().len());
            info["disk_bytes"] = bytes.sum::<u64>().into();
            info["files"] = files.len().into();
        }
        "DuckDB" => {
            let con = duckdb::Connection::open(target).unwrap();
            con.execute_batch(&format!(
                "SET preserve_insertion_order = true; \
                 CREATE TEMP TABLE src AS SELECT {DUCK_COLUMNS} FROM read_parquet('{source}'); \
                 CREATE TABLE hits AS SELECT * FROM src LIMIT 0"
            ))
            .unwrap();
            info["rss_before_kib"] = status_kib("VmRSS").into();
            cpu = cpu_seconds();
            start = Instant::now();
            con.execute_batch("INSERT INTO hits SELECT * FROM src").unwrap();
            loaded = start.elapsed();
            con.execute_batch("CHECKPOINT").unwrap();
            info["settled_seconds"] = start.elapsed().as_secs_f64().into();
            info["disk_bytes"] = Path::new(target).metadata().unwrap().len().into();
        }
        "PostgreSQL" => {
            let connect = || postgres::Client::connect(target, NoTls).unwrap();
            let mut con = connect();
            con.batch_execute(
                "DROP TABLE IF EXISTS hits; CREATE TABLE hits (EventTime timestamp NOT NULL, URL text COLLATE \"C\" NOT NULL, \
                 IsRefresh boolean NOT NULL, DontCountHits boolean NOT NULL, RegionID integer NOT NULL, \
                 AdvEngineID smallint NOT NULL, UserID bigint NOT NULL, ResolutionWidth smallint NOT NULL, \
                 CounterID integer NOT NULL)",
            )
            .unwrap();
            let batches = read(65_536);
            info["rss_before_kib"] = status_kib("VmRSS").into();
            let clients = (0..WRITERS).map(|_| connect()).collect();
            cpu = cpu_seconds();
            start = share(clients, batches, |c, b| copy_in(c, &b));
            loaded = start.elapsed();
            // Der Index hilft Abfrage 43, wie in ClickBenchs Variante "PostgreSQL with indexes".
            con.batch_execute("CREATE INDEX ON hits (CounterID, EventTime)")
                .unwrap();
            con.batch_execute("VACUUM (FREEZE, ANALYZE) hits").unwrap();
            con.batch_execute("CHECKPOINT").unwrap();
            info["settled_seconds"] = start.elapsed().as_secs_f64().into();
            let size = con.query_one("SELECT pg_total_relation_size('hits')", &[]).unwrap();
            info["disk_bytes"] = size.get::<_, i64>(0).into();
        }
        other => panic!("{other} hat keine Abfragen"),
    }
    info["seconds"] = loaded.as_secs_f64().into();
    info["cpu_seconds"] = (cpu_seconds() - cpu).into();
    info["rss_peak_kib"] = status_kib("VmHWM").into();
    println!("{info}");
}

/// Jede Abfrage einmal zum Anlaufen und dann `tries`-mal, höchstens `cap` Sekunden lang, aber mindestens dreimal.
fn queries<H: Hits>(target: &str, a: &[String]) {
    let (tries, cap): (usize, f64) = (a[0].parse().unwrap(), a[1].parse().unwrap());
    let mut h = H::open(target, &a[2]);
    let mut out = Vec::new();
    for (nr, sql) in QUERIES {
        let t0 = Instant::now();
        let answer = h.query(nr, sql);
        let first = t0.elapsed().as_secs_f64() * 1e3;
        let (cpu, start, mut ms) = (cpu_seconds(), Instant::now(), Vec::new());
        while ms.len() < 3 || ms.len() < tries && start.elapsed().as_secs_f64() < cap {
            let t0 = Instant::now();
            let again = std::hint::black_box(h.query(nr, sql));
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(again, answer, "Abfrage {nr} antwortet jedes Mal anders");
        }
        let cpu = (cpu_seconds() - cpu) / ms.len() as f64;
        out.push(json!({"query": nr, "sql": sql, "first_ms": first, "ms": ms, "cpu_seconds": cpu, "answer": answer}));
    }
    let memory = json!({"rss_peak_kib": status_kib("VmHWM"), "rss_end_kib": status_kib("VmRSS"), "queries": out});
    println!("{memory}");
}

pub fn run(system: &str, target: &str, what: &str, a: &[String]) {
    match (what, system) {
        ("hits-load", _) => load(system, target, &a[0]),
        ("hits", "openCacheDB") if a[2] != "sql" => queries::<Ocdb>(target, a),
        ("hits", "openCacheDB" | "DuckDB") => queries::<Duck>(target, a),
        ("hits", "PostgreSQL") => queries::<Pg>(target, a),
        other => panic!("unbekannt: {other:?}"),
    }
}
