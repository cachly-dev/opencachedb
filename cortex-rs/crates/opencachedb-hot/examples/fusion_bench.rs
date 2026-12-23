//! Verschmolzen gegen entkoppelt, siehe `bench/experimental-fusion-100x/REPORT.md`.
//!
//! ```bash
//! cargo run --release -p opencachedb-hot --features experimental-storage-native-rerank --example fusion_bench -- \
//!     <corpus.txt> <zeilen> <runden> <queries.tsv>...
//! ```
//!
//! Ohne `ONLY` laufen alle drei je Frage nacheinander und verdrängen sich gegenseitig die Caches; `ONLY=fusion`,
//! `ONLY=library` oder `ONLY=ipc` misst eines allein. Güte und Übereinstimmung gibt es nur ohne `ONLY`.
//!
//! * `fusion`  `HotStore::search`: alles im Speicher selbst.
//! * `library` dieselben Schritte aus den vorhandenen Bibliotheken, im selben Prozess: BM25+ mit Block-Max WAND
//!   (`cortex-index`), `cortex_ltr::Corpus` und Ben v1, dann `get_many`. Der stärkste entkoppelte Gegner.
//! * `ipc` wie `library`, aber Ben ist ein eigener Dienst: Texte der Kandidaten als JSON über einen Unix-Socket,
//!   dort zerlegt und geordnet, Punkte als JSON zurück, dann `get_many`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashSet;
use std::hint::black_box;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use cortex_index::bm25::{Bm25Builder, Bm25Index, Bm25Params, Bm25Searcher, Hit};
use cortex_ltr::stored::{Lexicon, Words};
use cortex_ltr::{ben, Candidate, Corpus, FusionScratch, Scratch, UnitMeta, N_FEATURES, N_FUSION};
use opencachedb_hot::fusion::{Outcome, RerankScratch, POOL};
use opencachedb_hot::{Config, EventKind, HotStore, Record, TenantId, UsageEvent};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static ALLOCS: AtomicU64 = AtomicU64::new(0);

// SAFETY: reicht jeden Aufruf unverändert an `System` weiter und zählt nur mit.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        LIVE.fetch_add(l.size(), Ordering::Relaxed);
        // SAFETY: Vertrag des Aufrufers, unverändert weitergereicht.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Ordering::Relaxed);
        // SAFETY: wie oben.
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static A: Counting = Counting;

const K: usize = 20;

struct Question {
    text: String,
    relevant: Vec<usize>,
}

fn event(i: usize) -> UsageEvent {
    UsageEvent {
        ts_ms: i as i64,
        event: EventKind::Recall,
        query_hash: Some(format!("{i:016x}")),
        hit: Some(true),
        latency_us: Some(i as u64 % 900),
        cost_tokens: None,
        lesson_row_id: Some(i as u64),
        injected_tokens: None,
        prevented_tokens: None,
        prevented_error: None,
    }
}

/// Der heutige Bau aus Einzelteilen.
struct Library {
    corpus: Corpus,
    /// Nur für die Wortnummern der Frage; `Corpus` gibt seine nicht heraus.
    bm25: Bm25Index,
    searcher: Bm25Searcher,
    keys: Vec<String>,
    scratch: (Scratch, FusionScratch),
    hits: Vec<Hit>,
}

fn rank(corpus: &Corpus, q: &str, cands: &[Candidate], s: &mut (Scratch, FusionScratch)) -> Vec<f32> {
    let (mut base, mut rows, mut out) = (Vec::new(), Vec::new(), Vec::new());
    corpus.features(q, cands, &mut s.0, &mut base);
    let more = corpus.fusion(q, cands, &mut s.1).unwrap();
    for (a, b) in base.chunks(N_FEATURES).zip(more.chunks(N_FUSION)) {
        rows.extend_from_slice(a);
        rows.extend_from_slice(b);
    }
    ben().score(&rows, &mut out);
    out
}

fn unit(i: usize) -> UnitMeta<'static> {
    UnitMeta {
        session: i as u32,
        ..UnitMeta::default()
    }
}

impl Library {
    fn retrieve(&mut self, terms: &[u32]) -> Vec<Candidate> {
        self.hits.clear();
        self.searcher.search(&self.bm25, terms, POOL, &mut self.hits);
        self.hits
            .iter()
            .map(|h| Candidate {
                unit: h.doc,
                base: h.score,
            })
            .collect()
    }
    /// Beste zuerst.
    fn top(cands: &[Candidate], score: &[f32]) -> Vec<u32> {
        let mut by: Vec<usize> = (0..cands.len()).collect();
        by.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
        by.iter().take(K).map(|&i| cands[i].unit).collect()
    }
    fn fetch(&self, store: &HotStore, t: &TenantId, top: &[u32]) {
        let keys: Vec<&str> = top.iter().map(|&u| self.keys[u as usize].as_str()).collect();
        black_box(store.get_many(t, &keys));
    }
}

/// Ben als Dienst: eine Zeile JSON hinein (Frage, Abrufpunkte, Texte), eine Zeile Punkte zurück.
fn serve(stream: UnixStream) {
    let (mut r, mut w) = (BufReader::new(stream.try_clone().unwrap()), stream);
    let (mut line, mut s) = (String::new(), Default::default());
    while r.read_line(&mut line).unwrap() > 0 {
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        let mut c = Corpus::new();
        let mut cands = Vec::new();
        for (i, d) in v["docs"].as_array().unwrap().iter().enumerate() {
            c.push(d["text"].as_str().unwrap(), unit(i));
            cands.push(Candidate {
                unit: i as u32,
                base: d["base"].as_f64().unwrap() as f32,
            });
        }
        let score = rank(&c, v["query"].as_str().unwrap(), &cands, &mut s);
        writeln!(w, "{}", serde_json::to_string(&score).unwrap()).unwrap();
        line.clear();
    }
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() as f64 * p).ceil() as usize).clamp(1, v.len()) - 1]
}

fn ndcg10(top: &[usize], relevant: &[usize]) -> f64 {
    let gain = |r: usize| 1.0 / (r as f64 + 2.0).log2();
    let got: f64 = top
        .iter()
        .take(10)
        .enumerate()
        .filter(|(_, d)| relevant.contains(d))
        .map(|(r, _)| gain(r))
        .sum();
    got / (0..relevant.len().min(10)).map(gain).sum::<f64>()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (rows, rounds): (usize, usize) = (args[1].parse().unwrap(), args[2].parse().unwrap());
    let real: Vec<String> = std::fs::read_to_string(&args[0])
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    // Über den echten Bestand hinaus: vordere Hälfte eines Textes, hintere eines anderen.
    let half = |s: &str, back: bool| {
        let w: Vec<&str> = s.split(' ').collect();
        if back {
            w[w.len() / 2..].join(" ")
        } else {
            w[..w.len() / 2].join(" ")
        }
    };
    let texts: Vec<String> = (0..rows)
        .map(|i| match real.get(i) {
            Some(t) => t.clone(),
            None => format!(
                "{} {}",
                half(&real[i * 7919 % real.len()], false),
                half(&real[i * 104_729 % real.len()], true)
            ),
        })
        .collect();
    let mut questions = Vec::new();
    for f in &args[3..] {
        for l in std::fs::read_to_string(f).unwrap().lines() {
            let (q, rel) = l.split_once('\t').unwrap();
            let relevant: Vec<usize> = rel
                .split(',')
                .map(|d| d.parse().unwrap())
                .filter(|d| *d < rows)
                .collect();
            questions.push(Question {
                text: q.into(),
                relevant,
            });
        }
    }

    let dir = std::env::temp_dir().join(format!("ocdb-fusion-{}", std::process::id()));
    let store = HotStore::open(&dir, Config::default()).unwrap();
    let t = TenantId::new("bench").unwrap();
    let keys: Vec<String> = (0..rows).map(|i| format!("doc-{i:07}")).collect();
    for (c, chunk) in keys.chunks(10_000).enumerate() {
        let batch: Vec<Record> = chunk
            .iter()
            .enumerate()
            .map(|(i, k)| Record {
                id: k.clone(),
                event: event(c * 10_000 + i),
            })
            .collect();
        store.put_batch(&t, &batch).unwrap();
    }
    let before = LIVE.load(Ordering::Relaxed);
    let t0 = Instant::now();
    for (k, text) in keys.iter().zip(&texts) {
        assert!(store.attach_text(&t, k, text).unwrap());
    }
    let build = t0.elapsed().as_secs_f64();
    let slab = LIVE.load(Ordering::Relaxed) - before;

    let before = LIVE.load(Ordering::Relaxed);
    let t0 = Instant::now();
    let (mut corpus, mut lex, mut b) = (Corpus::new(), Lexicon::default(), Bm25Builder::new());
    let (mut seq, mut set) = (Vec::new(), Vec::new());
    for (i, x) in texts.iter().enumerate() {
        corpus.push(x, unit(i));
        lex.add(&Words::of(x).unwrap(), &mut seq, &mut set);
        b.add_doc(&seq);
    }
    let mut lib = Library {
        corpus,
        bm25: b.build(Bm25Params::default()),
        searcher: Bm25Searcher::new(),
        keys: keys.clone(),
        scratch: Default::default(),
        hits: Vec::new(),
    };
    let lib_build = t0.elapsed().as_secs_f64();
    let lib_bytes = LIVE.load(Ordering::Relaxed) - before - lex.bytes();
    println!(
        "rows={rows} questions={} words/doc={:.0} pool={POOL} k={K}",
        questions.len(),
        lex.mean_words()
    );
    let mib = |b: usize| b as f64 / 1048576.0;
    println!(
        "ram_mib slab={:.1} (geschätzt {:.1}) library={:.1} events_index={:.1}",
        mib(slab),
        mib(store.text_stats(&t).1),
        mib(lib_bytes),
        mib(store.stats().index_bytes - store.text_stats(&t).1)
    );
    for n in [1, 100, 1_000] {
        let small = TenantId::new(&format!("small-{n}")).unwrap();
        let batch: Vec<Record> = (0..n)
            .map(|i| Record {
                id: keys[i].clone(),
                event: event(i),
            })
            .collect();
        store.put_batch(&small, &batch).unwrap();
        for i in 0..n {
            store.attach_text(&small, &keys[i], &texts[i]).unwrap();
        }
        print!("tenant of {n}: {:.0} KiB  ", store.text_stats(&small).1 as f64 / 1024.0);
    }
    println!();
    println!("build_s slab={build:.2} library={lib_build:.2}");

    let (client, server) = UnixStream::pair().unwrap();
    std::thread::spawn(move || serve(server));
    let mut from_ben = BufReader::new(client.try_clone().unwrap());
    let mut to_ben = client;

    let mut s = RerankScratch::default();
    let mut seen: Vec<Outcome> = Vec::new();
    let mut finder = cortex_ltr::stored::BenScratch::new();
    let mut time = [const { Vec::<f64>::new() }; 3];
    let mut allocs = [0u64; 3];
    let (mut same, mut asked, mut good, mut judged) = (0usize, 0usize, [0f64; 3], 0usize);
    let only = std::env::var("ONLY").ok();
    let runs = |name: &str| only.as_deref().is_none_or(|o| o == name);
    for round in 0..=rounds {
        if round == 1 {
            seen.clear();
        }
        for q in &questions {
            let mut measure = |i: usize, f: &mut dyn FnMut()| {
                let (a0, t0) = (ALLOCS.load(Ordering::Relaxed), Instant::now());
                f();
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                if round > 0 {
                    time[i].push(ms);
                    allocs[i] += ALLOCS.load(Ordering::Relaxed) - a0;
                }
            };
            let (mut a, mut n) = ([0usize; K], 0);
            let (mut near, mut far) = (Vec::new(), Vec::new());
            if runs("fusion") {
                let mut outcome = Outcome::default();
                measure(0, &mut || {
                    outcome = store.search(&t, black_box(&q.text), K, &mut s, |h| {
                        // `put_batch` vergibt `seq` ab 1 in der Reihenfolge der Zeilen.
                        a[n] = h.seq as usize - 1;
                        black_box(h.key);
                        n += 1;
                    });
                });
                seen.push(outcome);
            }
            if runs("library") {
                measure(1, &mut || {
                    finder.question(&lex, &q.text);
                    let terms: Vec<u32> = finder.terms(&lex).map(|t| t.id).collect();
                    let cands = lib.retrieve(&terms);
                    let score = rank(&lib.corpus, &q.text, &cands, &mut lib.scratch);
                    near = Library::top(&cands, &score);
                    lib.fetch(&store, &t, &near);
                });
            }
            if runs("ipc") {
                measure(2, &mut || {
                    finder.question(&lex, &q.text);
                    let terms: Vec<u32> = finder.terms(&lex).map(|t| t.id).collect();
                    let cands = lib.retrieve(&terms);
                    let docs: Vec<_> = cands
                        .iter()
                        .map(|c| serde_json::json!({"text": texts[c.unit as usize], "base": c.base}))
                        .collect();
                    writeln!(to_ben, "{}", serde_json::json!({"query": q.text, "docs": docs})).unwrap();
                    let mut line = String::new();
                    from_ben.read_line(&mut line).unwrap();
                    let remote: Vec<f32> = serde_json::from_str(&line).unwrap();
                    far = Library::top(&cands, &remote);
                    lib.fetch(&store, &t, &far);
                });
            }
            if round != 1 || only.is_some() {
                continue;
            }
            let wide = |v: &[u32]| v.iter().map(|&u| u as usize).collect::<Vec<_>>();
            let set: HashSet<usize> = wide(&near).into_iter().collect();
            same += a[..n].iter().filter(|d| set.contains(d)).count();
            asked += set.len();
            if !q.relevant.is_empty() {
                judged += 1;
                for (g, top) in good.iter_mut().zip([a[..n].to_vec(), wide(&near), wide(&far)]) {
                    *g += ndcg10(&top, &q.relevant);
                }
            }
        }
    }
    for (i, name) in ["fusion", "library", "ipc"].iter().enumerate() {
        let v = &mut time[i];
        if v.is_empty() {
            continue;
        }
        let n = v.len();
        let (a, b, c) = (percentile(v, 0.5), percentile(v, 0.95), percentile(v, 0.99));
        println!(
            "{name:8} n={n} p50={a:.3} p95={b:.3} p99={c:.3} max={:.3} ms  allocs/query={:.1}  ndcg@10={:.4}",
            v[n - 1],
            allocs[i] as f64 / n as f64,
            good[i] / judged.max(1) as f64
        );
    }
    if seen.is_empty() {
        std::fs::remove_dir_all(dir).unwrap();
        return;
    }
    let asked_all = seen.len() as f64;
    let stage = |i: usize| seen.iter().map(|o| o.stages[i].as_secs_f64()).sum::<f64>() * 1e3 / asked_all;
    println!(
        "fusion stages, mean ms: signatures={:.3} bm25={:.3} ben={:.3}",
        stage(0),
        stage(1),
        stage(2)
    );
    let scored = seen.iter().map(|o| o.scored).sum::<usize>() as f64 / asked_all;
    let exact = 100.0 * seen.iter().filter(|o| o.exact).count() as f64 / asked_all;
    println!("rows scored exactly, mean: {scored:.0}; pool proven exact: {exact:.2} %");
    println!(
        "top-20 shared with library: {:.2} %",
        100.0 * same as f64 / asked.max(1) as f64
    );
    drop(store);
    std::fs::remove_dir_all(dir).unwrap();
}
