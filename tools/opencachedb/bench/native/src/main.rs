//! Ein Lastgeber für alle Systeme in `bench/point.py`. Gibt die Messwerte als JSON aus.
//!
//! ```text
//! ocdb-native <system> <ziel> <fest|locker> load       <quelle.parquet> <zeilen je paket> <schreiber>
//! ocdb-native <system> <ziel> <fest|locker> settle
//! ocdb-native <system> <ziel> <fest|locker> agree      <zeilen>
//! ocdb-native <system> <ziel> <fest|locker> read|readmany|update|updatemany  <zeilen> <clients> <sekunden>
//! ocdb-native <system> <ziel> <fest|locker> visible    <pakete>
//! ocdb-native <system> <ziel> <fest|locker> sql        <abfragen>
//! ocdb-native <system> <ziel> <fest|locker> ycsb-a|ycsb-c  <zeilen> <clients> <sekunden>
//! ocdb-native <system> <ziel> fest          crash-write <runde>
//! ocdb-native <system> <ziel> fest          crash-check <runde>:<stand>,<stand>,... ...
//! ocdb-native <system> <ziel> fest          hits-load  <quelle.parquet>
//! ocdb-native <system> <ziel> fest          hits       <wiederholungen> <sekunden> <variante>
//! ```
//!
//! **Gleiche Regeln für alle.** Jedes System bekommt dieselben typisierten Zeilen und liefert sie typisiert zurück; seine
//! eigene Kodierung zählt mit. Schreiben kehrt erst nach dem fsync zurück, außer bei `locker`. Jeder Client hat seine
//! eigene Verbindung und wartet auf seine Antwort. Welcher Weg je System der schnellste ist, steht in seiner Datei.
//!
//! Zeile `i` der Quelle hat den Schlüssel `r%08d` und gehört `tenant-{i / paket % 10}`; daraus würfeln die Clients ihre
//! Schlüssel, ohne sie zu speichern.

#[allow(dead_code)]
#[path = "../../../../../cortex-rs/crates/opencachedb-hot/src/codec.rs"]
mod codec;
mod crash;
mod duck;
mod hits;
mod ocdb;
mod pg;
mod resp;
mod rocks;
mod ycsb;

use std::collections::VecDeque;
use std::fs::File;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Barrier, Mutex};
use std::time::{Duration, Instant};

use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, UInt64Type};
use arrow_array::{Array, RecordBatch};
use opencachedb_hot::{EventKind, Record, TenantId, UsageEvent};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{json, Value};

const TENANTS: u64 = 10;
const BATCH: u64 = 1000;
/// Schlüssel je Anfrage bei `readmany` und `updatemany`.
const MANY: usize = 100;

/// `query_hash`, Zeilen, Summe von `cost_tokens`.
type TopCost = Vec<(String, i64, i64)>;

trait System: Sync + Sized {
    type Client<'a>: Client
    where
        Self: 'a;
    /// `strict`: jede Bestätigung wartet auf fsync. Sonst die übliche schwächere Einstellung des Systems.
    fn open(target: &str, strict: bool) -> Self;
    fn client(&self) -> Self::Client<'_>;
    /// Eingebettete Speicher: danach steht nichts mehr nur im WAL. `false`, wo es das nicht gibt.
    fn flush(&self) -> bool {
        false
    }
    /// Pflege nach dem Laden, die das System schneller oder kleiner macht. Zählt nicht zur Schreibzeit.
    fn settle(&self) {}
    /// Alles einmal lesen, damit kein Client auf kalte Puffer trifft.
    fn warm(&self) {}
    fn info(&self) -> Value {
        json!({})
    }
}

trait Client {
    /// Ein Paket neuer Schlüssel.
    fn insert(&mut self, tenant: &TenantId, rows: &[Record]);
    /// Einfügen oder ersetzen, ganz oder gar nicht.
    fn put_many(&mut self, tenant: &TenantId, rows: &[Record]);
    fn put(&mut self, tenant: &TenantId, id: &str, event: &UsageEvent);
    fn get(&mut self, tenant: &TenantId, id: &str) -> Option<UsageEvent>;
    /// Die gefundenen Zeilen in beliebiger Reihenfolge. `ids` sind verschieden.
    fn get_many(&mut self, tenant: &TenantId, ids: &[String]) -> Vec<UsageEvent>;
    fn delete(&mut self, tenant: &TenantId, id: &str);
    fn top_cost(&mut self, _tenant: &TenantId) -> Option<TopCost> {
        None
    }
}

const TOP_COST: &str = "SELECT query_hash, count(*)::BIGINT, sum(cost_tokens)::BIGINT AS cost FROM records \
    WHERE tenant_id = $1 AND event = 'query' GROUP BY query_hash ORDER BY cost DESC, query_hash LIMIT 20";
const COLUMNS: [&str; 12] = [
    "tenant_id",
    "record_id",
    "ts_ms",
    "event",
    "query_hash",
    "hit",
    "latency_us",
    "cost_tokens",
    "lesson_row_id",
    "injected_tokens",
    "prevented_tokens",
    "prevented_error",
];

/// `ON CONFLICT ... DO UPDATE` über alle Spalten, für DuckDB und PostgreSQL gleich.
fn on_conflict() -> String {
    let set: Vec<_> = COLUMNS[2..].iter().map(|c| format!("{c} = excluded.{c}")).collect();
    format!("ON CONFLICT (tenant_id, record_id) DO UPDATE SET {}", set.join(", "))
}

fn kind(text: &str) -> EventKind {
    match text {
        "query" => EventKind::Query,
        "recall" => EventKind::Recall,
        "credit" => EventKind::Credit,
        other => panic!("unbekanntes Ereignis {other}"),
    }
}

fn records(b: &RecordBatch) -> (TenantId, Vec<Record>) {
    let text = |c: &str| b[c].as_string::<i32>().clone();
    let num = |c: &str| b[c].as_primitive::<UInt64Type>().clone();
    let (tenants, ids, kinds, hashes) = (text("tenant_id"), text("record_id"), text("event"), text("query_hash"));
    assert!(
        tenants.iter().all(|t| t == Some(tenants.value(0))),
        "Paket mischt Mandanten"
    );
    let ts = b["ts_ms"].as_primitive::<Int64Type>();
    let (hit, error) = (b["hit"].as_boolean(), b["prevented_error"].as_boolean());
    let (latency, cost, lesson) = (num("latency_us"), num("cost_tokens"), num("lesson_row_id"));
    let (injected, prevented) = (num("injected_tokens"), num("prevented_tokens"));
    let opt = |a: &arrow_array::UInt64Array, i| a.is_valid(i).then(|| a.value(i));
    let bit = |a: &arrow_array::BooleanArray, i| a.is_valid(i).then(|| a.value(i));
    let rows = (0..b.num_rows()).map(|i| Record {
        id: ids.value(i).to_owned(),
        event: UsageEvent {
            ts_ms: ts.value(i),
            event: kind(kinds.value(i)),
            query_hash: hashes.is_valid(i).then(|| hashes.value(i).to_owned()),
            hit: bit(hit, i),
            latency_us: opt(&latency, i),
            cost_tokens: opt(&cost, i),
            lesson_row_id: opt(&lesson, i),
            injected_tokens: opt(&injected, i),
            prevented_tokens: opt(&prevented, i),
            prevented_error: bit(error, i),
        },
    });
    (TenantId::new(tenants.value(0)).unwrap(), rows.collect())
}

/// Wert in KiB aus `/proc/self/status`; 0, wo es das nicht gibt.
fn status_kib(field: &str) -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = s.lines().find_map(|l| l.strip_prefix(field)?.strip_prefix(':'));
    line.and_then(|l| l.split_whitespace().next()?.parse().ok())
        .unwrap_or(0)
}

/// Verbrauchte CPU-Sekunden dieses Prozesses und des Servers `OCDB_SERVER_PID` samt dessen Kindern, auf 10 ms genau.
fn cpu_seconds() -> f64 {
    let ticks = |pid: &str, with_ended: bool| {
        let s = std::fs::read_to_string(format!("/proc/{pid}/stat")).unwrap_or_default();
        let fields = s.rsplit(')').next().unwrap_or_default().split_whitespace();
        let n = if with_ended { 4 } else { 2 }; // utime, stime, dann dasselbe für beendete Kinder
        fields
            .skip(11)
            .take(n)
            .filter_map(|v| v.parse::<u64>().ok())
            .sum::<u64>()
    };
    let mut sum = ticks("self", false);
    if let Ok(pid) = std::env::var("OCDB_SERVER_PID") {
        let children = std::fs::read_to_string(format!("/proc/{pid}/task/{pid}/children")).unwrap_or_default();
        sum += ticks(&pid, true) + children.split_whitespace().map(|c| ticks(c, false)).sum::<u64>();
    }
    sum as f64 / 100.0 // USER_HZ ist unter Linux immer 100.
}

/// SplitMix64: für jeden Thread eine eigene, wiederholbare Folge.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % n
    }
    /// Ein vorhandener Schlüssel des Mandanten.
    fn id(&mut self, rows: u64, tenant: u64) -> String {
        let block = self.below(rows / (BATCH * TENANTS)) * TENANTS + tenant;
        format!("r{:08}", block * BATCH + self.below(BATCH))
    }
    fn ids(&mut self, rows: u64, tenant: u64) -> Vec<String> {
        let mut v = std::collections::BTreeSet::new();
        while v.len() < MANY {
            v.insert(self.id(rows, tenant));
        }
        v.into_iter().collect()
    }
}

/// Latenzen in Nanosekunden, auf 1/64 genau. Feste Größe: Rohdaten wären bei Millionen Anfragen größer als die Datenbank
/// und stünden im gemessenen Speicher.
struct Histogram(Vec<u64>);

impl Histogram {
    fn new() -> Self {
        Histogram(vec![0; 64 * 64])
    }
    fn add(&mut self, took: Duration) {
        let ns = took.as_nanos() as u64;
        let shift = (64 - ns.leading_zeros()).saturating_sub(7);
        self.0[(shift as usize) * 64 + (ns >> shift) as usize] += 1;
    }
    fn merge(&mut self, other: &Histogram) {
        self.0.iter_mut().zip(&other.0).for_each(|(a, b)| *a += b);
    }
    fn count(&self) -> u64 {
        self.0.iter().sum()
    }
    /// Millisekunden. Kleinster Wert, unter dem mindestens `p` Prozent liegen.
    fn quantile(&self, p: u64) -> f64 {
        let (goal, mut seen) = ((self.count() * p).div_ceil(100).max(1), 0);
        for (i, n) in self.0.iter().enumerate() {
            seen += n;
            if seen >= goal {
                // Ab dem zweiten Bereich belegt nur dessen obere Hälfte Fächer: `i % 64` allein genügt nicht.
                let shift = (i / 64).saturating_sub(1);
                return ((i - shift * 64) as f64 + 0.5 * f64::from(shift > 0)) * (1u64 << shift) as f64 / 1e6;
            }
        }
        0.0
    }
}

/// `n` Clients starten gemeinsam und laufen `seconds` lang. `make` liefert je Client eine Funktion, die eine Anfrage
/// vorbereitet, ausführt und nur das Ausführen misst. Der dritte Wert trennt bei `ycsb-a`
/// Schreiben von Lesen.
fn measure<F>(n: usize, seconds: f64, make: impl Fn(usize) -> F + Sync) -> Measured
where
    F: FnMut(&mut Rng) -> (Instant, Instant, bool),
{
    let cpu = std::sync::OnceLock::new();
    let gate = Barrier::new(n);
    let results: Vec<_> = std::thread::scope(|s| {
        let threads: Vec<_> = (0..n)
            .map(|w| {
                let (gate, make, cpu) = (&gate, &make, &cpu);
                s.spawn(move || {
                    let (mut run, mut rng, mut h) = (make(w), Rng(w as u64 + 1), [Histogram::new(), Histogram::new()]);
                    let warm = Instant::now();
                    while warm.elapsed().as_secs_f64() < seconds / 5.0 {
                        run(&mut rng);
                    }
                    if gate.wait().is_leader() {
                        cpu.set(cpu_seconds()).unwrap();
                    }
                    let start = Instant::now();
                    loop {
                        let (t0, t1, write) = run(&mut rng);
                        h[usize::from(write)].add(t1 - t0);
                        if (t1 - start).as_secs_f64() > seconds {
                            return (start, t1, h);
                        }
                    }
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let cpu = cpu_seconds() - cpu.get().unwrap();
    let start = results.iter().map(|r| r.0).min().unwrap();
    let end = results.iter().map(|r| r.1).max().unwrap();
    let (mut reads, mut writes) = (Histogram::new(), Histogram::new());
    for (_, _, [r, w]) in &results {
        reads.merge(r);
        writes.merge(w);
    }
    Measured {
        seconds: (end - start).as_secs_f64(),
        cpu,
        reads,
        writes,
    }
}

struct Measured {
    seconds: f64,
    cpu: f64,
    reads: Histogram,
    writes: Histogram,
}

fn report(seconds: f64, h: &Histogram, mut extra: Value) {
    for (k, v) in [
        ("seconds", json!(seconds)),
        ("ops", json!(h.count())),
        ("p50", json!(h.quantile(50))),
        ("p95", json!(h.quantile(95))),
        ("p99", json!(h.quantile(99))),
        ("rss_peak_kib", json!(status_kib("VmHWM"))),
        ("rss_end_kib", json!(status_kib("VmRSS"))),
    ] {
        extra[k] = v;
    }
    println!("{extra}");
}

fn load<S: System>(open: impl Fn() -> S, a: &[String]) {
    let (rows, writers): (usize, usize) = (a[1].parse().unwrap(), a[2].parse().unwrap());
    let source = ParquetRecordBatchReaderBuilder::try_new(File::open(&a[0]).unwrap()).unwrap();
    let batches: VecDeque<_> = source
        .with_batch_size(rows)
        .build()
        .unwrap()
        .map(|b| records(&b.unwrap()))
        .collect();
    let before = status_kib("VmRSS");
    let sys = open();
    let (todo, gate) = (Mutex::new(batches), Barrier::new(writers + 1));
    let (start, h) = std::thread::scope(|s| {
        let work = || {
            let (mut c, mut h) = (sys.client(), Histogram::new());
            gate.wait();
            loop {
                let Some((tenant, rows)) = todo.lock().unwrap().pop_front() else {
                    return h;
                };
                let t0 = Instant::now();
                c.insert(&tenant, &rows);
                h.add(t0.elapsed());
            }
        };
        let threads: Vec<_> = (0..writers).map(|_| s.spawn(work)).collect();
        gate.wait();
        let (start, mut all) = (Instant::now(), Histogram::new());
        threads.into_iter().for_each(|t| all.merge(&t.join().unwrap()));
        (start, all)
    });
    let seconds = start.elapsed().as_secs_f64();
    let mut info = json!({"rss_before_kib": before});
    if sys.flush() {
        info["flushed_seconds"] = start.elapsed().as_secs_f64().into();
    }
    report(seconds, &h, info);
}

fn tenants() -> Vec<TenantId> {
    (0..TENANTS)
        .map(|i| TenantId::new(&format!("tenant-{i}")).unwrap())
        .collect()
}

/// Eine ganze Zeile, damit jedes System ersetzen kann, statt vorher zu lesen.
fn sample(nr: u64) -> UsageEvent {
    UsageEvent {
        ts_ms: 1_760_000_000_000 + nr as i64,
        event: EventKind::Query,
        query_hash: Some(format!("{:08x}", nr % 500)),
        hit: Some(false),
        latency_us: Some(900),
        cost_tokens: Some(nr % 1000),
        lesson_row_id: None,
        injected_tokens: None,
        prevented_tokens: None,
        prevented_error: None,
    }
}

fn timed<S: System>(open: impl Fn() -> S, what: &str, a: &[String]) {
    let t0 = Instant::now();
    let sys = open();
    let opened = t0.elapsed().as_secs_f64();
    sys.warm();
    let tenants = tenants();
    let (rows, n, seconds): (u64, usize, f64) = (a[0].parse().unwrap(), a[1].parse().unwrap(), a[2].parse().unwrap());
    let zipf = ycsb::Zipf::new();
    let mut m = measure(n, seconds, |w| {
        let (mut c, tenants, mut nr) = (sys.client(), &tenants, 0u64);
        // Lesen: irgendein Mandant. Schreiben: jeder Client seinen eigenen, damit sich niemand an derselben Zeile staut.
        let own = w as u64 % TENANTS;
        move |rng: &mut Rng| {
            nr += 1;
            let t = if what.starts_with("read") {
                rng.below(TENANTS)
            } else {
                own
            };
            let tenant = &tenants[t as usize];
            let (t0, t1) = match what {
                // Alle Clients teilen sich alle Schlüssel. Geschrieben wird die ganze Zeile.
                "ycsb-a" | "ycsb-c" => {
                    let row = zipf.next(rng, rows);
                    let (tenant, id) = (&tenants[(row / BATCH % TENANTS) as usize], format!("r{row:08}"));
                    if what == "ycsb-a" && rng.below(2) == 0 {
                        let e = sample(nr);
                        let t0 = Instant::now();
                        c.put(tenant, &id, &e);
                        return (t0, Instant::now(), true);
                    }
                    let t0 = Instant::now();
                    let e = c.get(tenant, &id);
                    let t1 = Instant::now();
                    assert!(std::hint::black_box(e).is_some());
                    (t0, t1)
                }
                "read" => {
                    let id = rng.id(rows, t);
                    let t0 = Instant::now();
                    let e = c.get(tenant, &id);
                    let t1 = Instant::now();
                    assert!(std::hint::black_box(e).is_some());
                    (t0, t1)
                }
                "readmany" => {
                    let ids = rng.ids(rows, t);
                    let t0 = Instant::now();
                    let e = c.get_many(tenant, &ids);
                    let t1 = Instant::now();
                    assert_eq!(std::hint::black_box(e).len(), MANY);
                    (t0, t1)
                }
                "update" => {
                    let (id, e) = (rng.id(rows, t), sample(nr));
                    let t0 = Instant::now();
                    c.put(tenant, &id, &e);
                    (t0, Instant::now())
                }
                "updatemany" => {
                    let ids = rng.ids(rows, t).into_iter();
                    let r: Vec<_> = ids.map(|id| Record { id, event: sample(nr) }).collect();
                    let t0 = Instant::now();
                    c.put_many(tenant, &r);
                    (t0, Instant::now())
                }
                other => panic!("unbekannt: {other}"),
            };
            (t0, t1, false)
        }
    });
    let mut info = sys.info();
    info["open_seconds"] = opened.into();
    info["cpu_seconds"] = m.cpu.into();
    if what == "ycsb-a" {
        for (name, h) in [("read", &m.reads), ("update", &m.writes)] {
            info[format!("{name}_ops")] = h.count().into();
            for p in [50, 95, 99] {
                info[format!("{name}_p{p}")] = h.quantile(p).into();
            }
        }
    }
    m.reads.merge(&m.writes);
    report(m.seconds, &m.reads, info);
}

/// Ein zweiter Client fragt nach der letzten Zeile des nächsten Pakets, mit 20 µs Abstand, damit er den Schreiber nicht
/// ausbremst. Gemessen ab dem Absenden und ab der Bestätigung.
fn visible<S: System>(open: impl Fn() -> S, a: &[String]) {
    use std::sync::mpsc::channel;
    let sys = open();
    let tenant = TenantId::new("tenant-0").unwrap();
    let ((ask, asked), (seen, saw)) = (channel::<String>(), channel::<Instant>());
    let (mut sent, mut acked) = (Histogram::new(), Histogram::new());
    std::thread::scope(|s| {
        let (sys, tenant) = (&sys, &tenant);
        s.spawn(move || {
            let mut c = sys.client();
            for id in asked {
                while c.get(tenant, &id).is_none() {
                    let t = Instant::now();
                    while t.elapsed() < Duration::from_micros(20) {
                        std::hint::spin_loop();
                    }
                }
                seen.send(Instant::now()).unwrap();
            }
        });
        let mut c = sys.client();
        for p in 0..a[0].parse::<u64>().unwrap() {
            let rows: Vec<_> = (0..BATCH)
                .map(|i| Record {
                    id: format!("v{p:04}-{i:04}"),
                    event: sample(i),
                })
                .collect();
            let last = &rows[rows.len() - 1].id;
            ask.send(last.clone()).unwrap();
            std::thread::sleep(Duration::from_millis(3));
            let t0 = Instant::now();
            c.insert(tenant, &rows);
            let t1 = Instant::now();
            assert!(c.get(tenant, last).is_some());
            acked.add(t1.elapsed());
            sent.add(saw.recv().unwrap() - t0);
        }
        drop(ask);
    });
    report(
        0.0,
        &sent,
        json!({"ack_p50": acked.quantile(50), "ack_p99": acked.quantile(99)}),
    );
}

/// Überall dieselben Änderungen, dann ein Fingerabdruck der Einzelzugriffe und die Antwort in SQL.
fn agree<S: System>(open: impl Fn() -> S, a: &[String]) {
    let rows: u64 = a[0].parse().unwrap();
    let sys = open();
    let (mut c, mut h, mut sql) = (sys.client(), DefaultHasher::new(), Vec::new());
    for (t, tenant) in tenants().iter().enumerate() {
        let mut rng = Rng(t as u64);
        let ids = rng.ids(rows, t as u64);
        for (n, id) in ids.iter().enumerate() {
            match n % 3 {
                0 => {
                    c.put(tenant, id, &sample(n as u64));
                    c.put(tenant, id, &sample(n as u64 + 5000));
                }
                1 => c.delete(tenant, id),
                _ => {}
            }
        }
        let many = rng.ids(rows, t as u64);
        let batch: Vec<_> = many[..50]
            .iter()
            .map(|id| Record {
                id: id.clone(),
                event: sample(7),
            })
            .collect();
        c.put_many(tenant, &batch);
        for id in ids
            .iter()
            .chain(&many)
            .cloned()
            .chain((0..100).map(|_| rng.id(rows, t as u64)))
        {
            format!("{:?}", c.get(tenant, &id)).hash(&mut h);
        }
        let mut found: Vec<_> = c.get_many(tenant, &ids).iter().map(|e| format!("{e:?}")).collect();
        found.sort();
        found.hash(&mut h);
        // Für die gemessenen Phasen gibt es wieder jeden Schlüssel.
        for id in ids.iter().skip(1).step_by(3) {
            c.put(tenant, id, &sample(0));
        }
        // Erst jetzt: openCacheDB beantwortet SQL aus Python und sieht nur diesen Stand.
        sql.extend(c.top_cost(tenant));
    }
    println!("{}", json!({"points": format!("{:016x}", h.finish()), "sql": sql}));
}

fn sql<S: System>(open: impl Fn() -> S, a: &[String]) {
    let samples: usize = a[0].parse().unwrap();
    let sys = open();
    let (mut c, mut h) = (sys.client(), Histogram::new());
    for tenant in &tenants()[..8] {
        c.top_cost(tenant).unwrap();
        for _ in 0..samples / 8 {
            let t0 = Instant::now();
            let rows = c.top_cost(tenant).unwrap();
            h.add(t0.elapsed());
            assert_eq!(rows.len(), 20);
        }
    }
    report(0.0, &h, json!({}));
}

fn run<S: System>(target: &str, strict: bool, what: &str, a: &[String]) {
    let open = || S::open(target, strict);
    match what {
        "load" => load(open, a),
        "settle" => open().settle(),
        "agree" => agree(open, a),
        "visible" => visible(open, a),
        "sql" => sql(open, a),
        "crash-write" => crash::write(open, a),
        "crash-check" => crash::check(open, a),
        _ => timed(open, what, a),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (target, strict, what, rest) = (&a[1], a[2] == "fest", &a[3], &a[4..]);
    if what.starts_with("hits") {
        return hits::run(&a[0], target, what, rest);
    }
    match a[0].as_str() {
        "openCacheDB" => run::<ocdb::Ocdb>(target, strict, what, rest),
        "RocksDB" => run::<rocks::Rocks>(target, strict, what, rest),
        "Valkey" | "Redis" => run::<resp::Resp>(target, strict, what, rest),
        "DuckDB" => run::<duck::Duck>(target, strict, what, rest),
        "PostgreSQL" => run::<pg::Pg>(target, strict, what, rest),
        other => panic!("unbekannt: {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_are_within_two_percent() {
        for scale in [1u64, 37, 1_000, 123_456, 9_876_543] {
            let mut h = Histogram::new();
            (1..=1000).for_each(|i| h.add(Duration::from_nanos(i * scale)));
            for p in [50, 95, 99] {
                let (got, want) = (h.quantile(p) * 1e6, (p * 10 * scale) as f64);
                assert!((got / want - 1.0).abs() < 0.02, "{got} statt {want}");
            }
        }
    }
}
