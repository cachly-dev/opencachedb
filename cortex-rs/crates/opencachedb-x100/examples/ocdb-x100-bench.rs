//! Kopf-an-Kopf-Messung gegen den Bestand (`opencachedb-hot`, `opencachedb-ingest`).
//!
//! ```text
//! ocdb-x100-bench probe
//! ocdb-x100-bench ycsb <hot|mesh|local> <uring|sqpoll|direct> <dir> <a|c|w|b|k> <kerne> <offen> <sekunden> [depth]
//! ocdb-x100-bench scan <dir> <zeilen>
//! ```
//!
//! Beim Bestand (`hot`) steht an der zweiten Stelle `max_wal_bytes` in MiB oder `-` für die Vorgabe (4).
//!
//! `offen` ist die Zahl der Anfragen, die zugleich auf Antwort warten. Der Bestand braucht dafür je einen Thread, denn
//! `put` und `get` warten; das Mesh hält sie ohne eigene Threads. Verglichen wird deshalb bei gleicher Zahl.
//!
//! a = 50 % Ändern, c = nur Lesen, w = nur Ändern, b und k = Ändern in Paketen zu 100 und 1.000 Zeilen (nur `hot`; ein
//! Paket gilt dort ganz oder gar nicht, im Mesh gilt jede Zeile für sich). Schlüsselwahl wie YCSB, mit demselben
//! Generator wie `tools/opencachedb/bench`.

#[cfg(target_os = "linux")]
#[path = "../../../../tools/opencachedb/bench/native/src/ycsb.rs"]
mod ycsb;

/// SplitMix64, wie in `tools/opencachedb/bench/native`.
pub struct Rng(pub u64);

impl Rng {
    pub fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % n
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("nur unter Linux");
}

#[cfg(target_os = "linux")]
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("probe") => {
            let p = opencachedb_x100::probe();
            println!("io_uring: {:?}\nio_uring+sqpoll: {:?}", p.uring, p.sqpoll);
        }
        Some("ycsb") => bench::ycsb(&a[1..]),
        Some("scan") => bench::scan(&a[1..]),
        _ => panic!("siehe Kopf der Datei"),
    }
}

#[cfg(target_os = "linux")]
mod bench {
    use arrow_array::{cast::AsArray, types::UInt64Type, Array};
    use opencachedb_ingest::{Filter, Ingestor, Metric};
    use std::hint::black_box;
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    use std::sync::Barrier;
    use std::time::{Duration, Instant};

    use opencachedb_hot::{Config as HotConfig, EventKind, HotStore, Record, TenantId, UsageEvent};
    use opencachedb_x100::packed::{from_signed, scan_at, Level, Total};
    use opencachedb_x100::{decode_event, encode_event, Backend, Config, Engine, Error, Events, Key, Mesh, Reply};

    use crate::{ycsb::Zipf, Rng};

    const ROWS: u64 = 1_000_000;
    const TENANTS: u64 = 10;
    /// Vorab gezogene Anfragen je Thread: gemessen wird die Datenbank, nicht der Zufall.
    const PLAN: usize = 1 << 17;
    /// Jede wievielte Anfrage gestoppt wird.
    const SAMPLE: usize = 8;

    /// Eine Zeile wie in `tools/opencachedb/bench/native`.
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

    fn tenant_of(row: u64) -> usize {
        (row / 1000 % TENANTS) as usize
    }

    #[derive(Clone, Copy)]
    struct Op {
        id: [u8; 9],
        tenant: u8,
        write: bool,
    }

    impl Op {
        fn id(&self) -> &str {
            std::str::from_utf8(&self.id).unwrap()
        }
    }

    fn id(row: u64) -> [u8; 9] {
        format!("r{row:08}").into_bytes().try_into().unwrap()
    }

    fn plan(seed: u64, what: &str, keep: impl Fn(&Op) -> bool) -> Vec<Op> {
        let (z, mut rng, mut v) = (Zipf::new(), Rng(seed + 1), Vec::with_capacity(PLAN));
        while v.len() < PLAN {
            let row = z.next(&mut rng, ROWS);
            let write = match what {
                "a" => rng.below(2) == 0,
                "c" => false,
                _ => true,
            };
            let op = Op {
                id: id(row),
                tenant: tenant_of(row) as u8,
                write,
            };
            if keep(&op) {
                v.push(op);
            }
        }
        v
    }

    /// Prozessorzeit in Sekunden: dieser Prozess, die ganze Maschine. Kern-Threads, die für die Platte arbeiten,
    /// stehen nur in der zweiten.
    fn cpu() -> (f64, f64) {
        let ticks = |s: &str, skip: usize| -> Vec<f64> {
            let n = s.split_whitespace().skip(skip);
            n.map_while(|x| x.parse::<f64>().ok()).map(|x| x / 100.0).collect()
        };
        let own = std::fs::read_to_string("/proc/self/stat").unwrap();
        let own = ticks(own.rsplit(')').next().unwrap(), 11);
        let all = ticks(
            std::fs::read_to_string("/proc/stat").unwrap().lines().next().unwrap(),
            1,
        );
        // Ohne Leerlauf (3), Warten auf die Platte (4) und gestohlene Zeit (7).
        (own[0] + own[1], all[0] + all[1] + all[2] + all[5] + all[6])
    }

    /// Eine Sekunde warmlaufen, dann `seconds` lang zählen.
    struct Clock {
        go: AtomicBool,
        stop: AtomicBool,
        start: Barrier,
    }

    /// Was ein Thread gezählt hat.
    #[derive(Default)]
    struct Count {
        ops: u64,
        nanos: Vec<u32>,
        counting: bool,
    }

    impl Count {
        /// Zählt `n` fertige Anfragen, sobald das Warmlaufen vorbei ist. Gibt zurück, ob es weitergeht.
        fn add(&mut self, clock: &Clock, n: u64, since: Option<Instant>) -> bool {
            if self.counting {
                self.ops += n;
                if let Some(t) = since {
                    self.nanos.push(t.elapsed().as_nanos().min(u128::from(u32::MAX)) as u32);
                }
            } else {
                self.counting = clock.go.load(Relaxed);
            }
            !clock.stop.load(Relaxed)
        }
    }

    impl Clock {
        fn new(threads: usize) -> Clock {
            Clock {
                go: AtomicBool::new(false),
                stop: AtomicBool::new(false),
                start: Barrier::new(threads + 1),
            }
        }
        /// Läuft neben den Messthreads: verstrichene Zeit, eigene und gesamte Prozessorzeit.
        fn run(&self, seconds: f64) -> [f64; 3] {
            self.start.wait();
            std::thread::sleep(Duration::from_secs(1));
            let (before, t) = (cpu(), Instant::now());
            self.go.store(true, Relaxed);
            std::thread::sleep(Duration::from_secs_f64(seconds));
            self.stop.store(true, Relaxed);
            let after = cpu();
            [t.elapsed().as_secs_f64(), after.0 - before.0, after.1 - before.1]
        }
    }

    fn report(name: &str, time: [f64; 3], counts: Vec<Count>, extra: &str) {
        let ops: u64 = counts.iter().map(|c| c.ops).sum();
        let mut n: Vec<u32> = counts.into_iter().flat_map(|c| c.nanos).collect();
        n.sort_unstable();
        let q = |p: f64| {
            n.get(((n.len() as f64 * p) as usize).min(n.len().saturating_sub(1)))
                .map_or(0.0, |x| f64::from(*x) / 1e3)
        };
        println!(
            "{{\"run\":\"{name}\",\"ops_s\":{:.0},\"p50_us\":{:.1},\"p99_us\":{:.1},\"p999_us\":{:.1},\"max_us\":{:.0},\
             \"cpu_us_op\":{:.3},\"machine_cpu_us_op\":{:.3}{extra}}}",
            ops as f64 / time[0],
            q(0.5),
            q(0.99),
            q(0.999),
            q(1.0),
            time[1] * 1e6 / ops as f64,
            time[2] * 1e6 / ops as f64,
        );
    }

    fn tenants() -> Vec<TenantId> {
        (0..TENANTS)
            .map(|i| TenantId::new(&format!("tenant-{i}")).unwrap())
            .collect()
    }

    pub fn ycsb(a: &[String]) {
        let (engine, backend, dir, what) = (&*a[0], &*a[1], Path::new(&a[2]), &*a[3]);
        let (cores, open): (usize, usize) = (a[4].parse().unwrap(), a[5].parse().unwrap());
        let seconds: f64 = a[6].parse().unwrap();
        let depth = a.get(7).map_or(Config::default().depth, |d| d.parse().unwrap());
        let name = a.join(" ");
        if engine == "hot" {
            return hot(&name, dir, what, backend, open, seconds);
        }
        let backend = match backend {
            "uring" => Backend::Uring { sqpoll: false },
            "sqpoll" => Backend::Uring { sqpoll: true },
            _ => Backend::Direct,
        };
        let cfg = Config {
            shards: cores,
            backend,
            depth,
            max_index_bytes: 1 << 30,
            ..Config::default()
        };
        let mut e = Engine::open(dir, cfg).unwrap();
        load(&mut e);
        if engine == "local" {
            local(&name, &mut e, seconds);
        } else {
            mesh(&name, &mut e, what, open, seconds);
        }
    }

    fn load(e: &mut Engine) {
        let t = tenants();
        for row in 0..ROWS {
            let (id, value) = (id(row), encode_event(&sample(row)).unwrap());
            let key = Key::new(t[tenant_of(row)].as_str(), std::str::from_utf8(&id).unwrap()).unwrap();
            let s = e.shard_mut(key);
            while let Err(err) = s.put(key, Some(&value)) {
                assert!(matches!(err, Error::Busy), "{err}");
                s.poll().unwrap();
            }
        }
        for s in e.shards_mut() {
            s.commit().unwrap();
        }
    }

    /// Der Bestand: je offener Anfrage ein Thread, bei `b` je Paket einer.
    fn hot(name: &str, dir: &Path, what: &str, wal_mb: &str, open: usize, seconds: f64) {
        let mut cfg = HotConfig::default();
        if let Ok(mb) = wal_mb.parse::<u64>() {
            cfg.max_wal_bytes = mb << 20;
        }
        let s = HotStore::open(dir, cfg).unwrap();
        let t = tenants();
        for first in (0..ROWS).step_by(1000) {
            let rows: Vec<_> = (first..first + 1000)
                .map(|r| Record {
                    id: String::from_utf8(id(r).to_vec()).unwrap(),
                    event: sample(r),
                })
                .collect();
            s.put_batch(&t[tenant_of(first)], &rows).unwrap();
        }
        s.flush().unwrap();
        for t in &t {
            s.compact(t).unwrap();
        }
        let pack = match what {
            "b" => 100,
            "k" => 1000,
            _ => 1,
        };
        let threads = open.div_ceil(pack);
        let clock = Clock::new(threads);
        let (time, counts) = std::thread::scope(|scope| {
            let work: Vec<_> = (0..threads)
                .map(|w| {
                    let (s, t, clock) = (&s, &t, &clock);
                    scope.spawn(move || {
                        let plan = plan(w as u64, what, |_| true);
                        let mut c = Count::default();
                        clock.start.wait();
                        if pack > 1 {
                            // Ein Paket gehört einem Mandanten.
                            let own: Vec<_> = plan.iter().filter(|o| usize::from(o.tenant) == w % t.len()).collect();
                            for (n, ops) in own.chunks_exact(pack).cycle().enumerate() {
                                let rows: Vec<_> = ops
                                    .iter()
                                    .map(|o| Record {
                                        id: o.id().to_owned(),
                                        event: sample(n as u64),
                                    })
                                    .collect();
                                let since = Instant::now();
                                s.put_batch(&t[w % t.len()], &rows).unwrap();
                                if !c.add(clock, pack as u64, Some(since)) {
                                    break;
                                }
                            }
                            return c;
                        }
                        for (n, o) in plan.iter().cycle().enumerate() {
                            let since = (n % SAMPLE == 0).then(Instant::now);
                            if o.write {
                                s.put(&t[usize::from(o.tenant)], o.id(), &sample(n as u64)).unwrap();
                            } else {
                                assert!(black_box(s.get(&t[usize::from(o.tenant)], o.id())).is_some());
                            }
                            if !c.add(clock, 1, since) {
                                break;
                            }
                        }
                        c
                    })
                })
                .collect();
            let time = clock.run(seconds);
            (time, work.into_iter().map(|w| w.join().unwrap()).collect())
        });
        report(name, time, counts, "");
    }

    /// Jeder Kern führt `open / kerne` Clients, die je auf ihre Antwort warten. Schlüssel aus dem ganzen Bestand.
    fn mesh(name: &str, e: &mut Engine, what: &str, open: usize, seconds: f64) {
        let cores = e.shards().len();
        let (clock, t, before) = (Clock::new(cores), tenants(), total(e));
        let clients = open.div_ceil(cores);
        let (time, counts) = std::thread::scope(|scope| {
            let timer = scope.spawn(|| clock.run(seconds));
            let counts = Mesh::run(e, |core| {
                let plan = plan(core.id() as u64, what, |_| true);
                let mut c = Count::default();
                let mut since: Vec<Option<Instant>> = vec![None; clients];
                let mut next = 0;
                let mut ask = |out: &mut opencachedb_x100::Outbox, client: usize, since: &mut [Option<Instant>]| {
                    let o = &plan[next % PLAN];
                    since[client] = (next % SAMPLE == 0).then(Instant::now);
                    next += 1;
                    let key = Key::new(t[usize::from(o.tenant)].as_str(), o.id()).unwrap();
                    if o.write {
                        out.put(client as u32, key, Some(&encode_event(&sample(next as u64)).unwrap()));
                    } else {
                        out.get(client as u32, key);
                    }
                };
                clock.start.wait();
                for client in 0..clients {
                    ask(core.out(), client, &mut since);
                }
                while core.out().waiting() > 0 {
                    core.poll(|out, token, reply| {
                        match reply {
                            Reply::Value(v) => {
                                black_box(decode_event(v.expect("Zeile fehlt")).expect("Zeile"));
                            }
                            Reply::Durable => {}
                            Reply::Error(e) => panic!("{e}"),
                        }
                        if c.add(&clock, 1, since[token as usize]) {
                            ask(out, token as usize, &mut since);
                        }
                    });
                }
                c
            });
            (timer.join().unwrap(), counts)
        });
        let after = total(e);
        let extra = format!(
            ",\"backend\":\"{}\",\"frames\":{},\"wal_mb\":{},\"checkpoints\":{},\"segment_waits\":{},\"index_mb\":{}",
            e.shards()[0].backend(),
            after[0] - before[0],
            (after[1] - before[1]) >> 20,
            after[2] - before[2],
            after[3] - before[3],
            after[4] >> 20,
        );
        report(name, time, counts, &extra);
    }

    fn total(e: &Engine) -> [u64; 5] {
        e.shards().iter().map(|s| s.stats()).fold([0; 5], |a, s| {
            let b = [
                s.frames,
                s.wal_bytes,
                s.checkpoints,
                s.segment_waits,
                s.index_bytes as u64,
            ];
            std::array::from_fn(|i| a[i] + b[i])
        })
    }

    /// Nur Lesen, und jeder Kern fragt nur nach eigenen Schlüsseln: die Obergrenze, wenn der Client die Aufteilung
    /// kennt. Kein Wert für beliebige Clients.
    fn local(name: &str, e: &mut Engine, seconds: f64) {
        let (cores, t) = (e.shards().len(), tenants());
        let plans: Vec<_> = (0..cores)
            .map(|c| {
                let mine = |o: &Op| e.owner(Key::new(t[usize::from(o.tenant)].as_str(), o.id()).unwrap()) == c;
                plan(c as u64, "c", mine)
            })
            .collect();
        let clock = Clock::new(cores);
        let (time, counts) = std::thread::scope(|scope| {
            let work: Vec<_> = e
                .shards_mut()
                .iter_mut()
                .zip(&plans)
                .map(|(s, plan)| {
                    let (t, clock) = (&t, &clock);
                    scope.spawn(move || {
                        let mut c = Count::default();
                        clock.start.wait();
                        for (n, o) in plan.iter().cycle().enumerate() {
                            let since = (n % SAMPLE == 0).then(Instant::now);
                            let key = Key::new(t[usize::from(o.tenant)].as_str(), o.id()).unwrap();
                            black_box(decode_event(s.get(key).expect("Zeile fehlt")).expect("Zeile"));
                            if !c.add(clock, 1, since) {
                                break;
                            }
                        }
                        c
                    })
                })
                .collect();
            let time = clock.run(seconds);
            (time, work.into_iter().map(|w| w.join().unwrap()).collect())
        });
        report(name, time, counts, "");
    }

    /// Dieselben Zeilen eines Mandanten, dieselben Fragen: `Ingestor::scan` mit Summe über die gelieferten Zeilen gegen
    /// [`Events`]. Beide warm, alles im Speicher.
    ///
    /// Das ist nicht dieselbe Arbeit: `scan` liefert ganze Zeilen mit allen Spalten, `Events` nur die Summe. Genau das
    /// ist der Unterschied, den eine Auswertung im Kern ausmacht. `skalar` ist derselbe Rechenkern ohne SIMD.
    pub fn scan(a: &[String]) {
        let (dir, rows): (&Path, u64) = (Path::new(&a[0]), a[1].parse().unwrap());
        let start = 1_760_000_000_000i64;
        let row = |i: u64| {
            let mut rng = Rng(i);
            UsageEvent {
                ts_ms: start + i as i64,
                latency_us: Some(200 + rng.below(20_000)),
                cost_tokens: (rng.below(10) > 0).then(|| rng.below(1000)),
                ..sample(i)
            }
        };
        let t = TenantId::new("tenant-0").unwrap();
        let cfg = opencachedb_ingest::Config {
            block_cache_bytes: 2 << 30,
            ..Default::default()
        };
        let old = Ingestor::open(&dir.join("ingest"), cfg).unwrap();
        for first in (0..rows).step_by(50_000) {
            let events = (first..(first + 50_000).min(rows)).map(row).collect();
            old.submit(&t, events).unwrap().wait().unwrap();
        }
        old.flush().unwrap();
        old.compact().unwrap();

        let cfg = Config {
            shards: 4,
            max_index_bytes: 4 << 30,
            ..Config::default()
        };
        let mut e = Engine::open(&dir.join("x100"), cfg).unwrap();
        for i in 0..rows {
            let (id, value) = (format!("r{i:09}"), encode_event(&row(i)).unwrap());
            let key = Key::new(t.as_str(), &id).unwrap();
            let s = e.shard_mut(key);
            while let Err(err) = s.put(key, Some(&value)) {
                assert!(matches!(err, Error::Busy), "{err}");
                s.poll().unwrap();
            }
        }
        for s in e.shards_mut() {
            s.commit().unwrap();
        }
        let (t0, name) = (Instant::now(), t.as_str());
        let new: Vec<Events> = std::thread::scope(|s| {
            let work: Vec<_> = e
                .shards_mut()
                .iter_mut()
                .map(|x| s.spawn(move || Events::new(x, name)))
                .collect();
            work.into_iter().map(|w| w.join().unwrap()).collect()
        });
        println!(
            "{{\"run\":\"build\",\"rows\":{rows},\"ms\":{:.0},\"bytes_per_row\":{:.2},\"level\":\"{:?}\"}}",
            t0.elapsed().as_secs_f64() * 1e3,
            new.iter().map(Events::bytes).sum::<usize>() as f64 / rows as f64,
            Level::best()
        );

        let n = rows as i64;
        let everything = (start, start + n);
        for (name, (from, to), cost) in [
            ("sum, no filter", everything, None),
            ("time 10 %", (start + n / 2, start + n / 2 + n / 10), None),
            ("cost >= 900, 9 % of rows", everything, Some(900)),
            (
                "time 50 % and cost >= 500",
                (start + n / 4, start + n / 4 * 3),
                Some(500),
            ),
        ] {
            let filter = Filter {
                ts_ms: from..to,
                at_least: cost.map(|c| (Metric::CostTokens, c)),
            };
            let ingest = || {
                let mut sum = (0u64, 0u128);
                for b in old.scan(&t, &filter).unwrap().batches {
                    let v = b.column(Metric::LatencyUs as usize).as_primitive::<UInt64Type>();
                    sum.0 += b.num_rows() as u64;
                    sum.1 += if v.null_count() == 0 {
                        u128::from(v.values().iter().sum::<u64>())
                    } else {
                        v.iter().flatten().map(u128::from).sum()
                    };
                }
                sum
            };
            let one = |level: Level| {
                let total = new.iter().fold(Total::default(), |sum, e| {
                    let time = (&e.ts_ms, from_signed(from)..=from_signed(to - 1));
                    let part = match cost {
                        Some(c) => scan_at(level, &[time, (&e.cost_tokens, c..=u64::MAX)], &e.latency_us),
                        None => scan_at(level, &[time], &e.latency_us),
                    };
                    sum.merge(part)
                });
                (total.rows, total.sum)
            };
            let want = ingest();
            let time = |f: &dyn Fn() -> (u64, u128)| {
                let mut v: Vec<f64> = (0..21)
                    .map(|_| {
                        let t = Instant::now();
                        assert_eq!(black_box(f()), want, "verschiedene Antworten");
                        t.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            println!(
                "{{\"run\":\"{name}\",\"rows_hit\":{},\"ingest_ms\":{:.3},\"scalar_ms\":{:.3},\"avx2_ms\":{:.3},\"best_ms\":{:.3}}}",
                want.0,
                time(&ingest),
                time(&|| one(Level::Scalar)),
                time(&|| one(Level::Avx2)),
                time(&|| one(Level::Avx512)),
            );
        }
    }
}
