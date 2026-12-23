//! Hostile text, many documents, 16 threads and repeated runs. All randomness has a fixed seed.

use opencachedb_nano::ben::{FEATURES, MAX_CANDIDATES};
use opencachedb_nano::db::Op;
use opencachedb_nano::{Ben, Candidate, Db, DbMem, Pool, RamLog, Sketch};

struct Rng(u32);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as usize % n
    }
}

const PIECES: [&str; 22] = [
    "grey",
    "cat",
    "Berlin",
    "2023",
    "u\u{308}ber",
    "über",
    "كِتَابٌ",
    "كتاب",
    "שלום",
    "\u{202b}",
    "\u{200f}",
    "\u{301}\u{301}",
    "東京",
    "हिन्दी",
    "ที่นี่",
    "İ",
    "👩\u{200d}👧",
    "\0",
    "\u{10ffff}",
    "?",
    "؟",
    ".",
];

fn text(r: &mut Rng, most: usize) -> String {
    let mut s = String::new();
    for _ in 0..r.below(most + 1) {
        s.push_str(PIECES[r.below(PIECES.len())]);
        if r.below(4) > 0 {
            s.push(' ');
        }
    }
    s
}

fn cand(text: &str, base: f32) -> Candidate<'_> {
    Candidate {
        text,
        base,
        recency: 0.5,
        sketch: Sketch::new(text),
    }
}

fn feature(p: &Pool, i: usize, name: &str) -> f32 {
    p.features(i)[FEATURES.iter().position(|f| f.0 == name).unwrap()]
}

/// Everything one tenant sees over a random session, bit by bit.
fn session(seed: u32, rounds: usize) -> Vec<u32> {
    let (mut r, mut b, mut p) = (Rng(seed), Box::new(Ben::new()), Box::new(Pool::new()));
    let mut log = Vec::new();
    for _ in 0..rounds {
        let texts: Vec<String> = (0..2 + r.below(MAX_CANDIDATES - 1)).map(|_| text(&mut r, 90)).collect();
        texts.iter().for_each(|t| b.observe(t));
        let odd = [0.0, 1e-45, f32::MAX, 1.0, 7.5];
        let c: Vec<_> = texts.iter().map(|t| cand(t, odd[r.below(odd.len())])).collect();
        let q = text(&mut r, 60);
        let order = b.rerank(&q, &c, &mut p).unwrap().to_vec();
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert!(sorted.iter().enumerate().all(|(i, o)| i == *o as usize));
        for (i, t) in texts.iter().enumerate() {
            assert!(p.features(i).iter().all(|v| v.is_finite()), "{q:?} {t:?}");
        }
        assert!(p.scores().iter().all(|v| v.is_finite()));
        log.extend(order.iter().map(|o| u32::from(*o)));
        log.extend(p.scores().iter().map(|v| v.to_bits()));
        let shown: Vec<usize> = (0..c.len()).collect();
        let u = b.update(&p, &[r.below(c.len())], &shown).unwrap();
        assert!(
            (0.0..=1.0001).contains(&u.confidence) && (0.0..=1.0).contains(&u.trust),
            "{u:?}"
        );
        log.push(u.confidence.to_bits());
    }
    log
}

#[test]
fn sixteen_threads_get_what_one_thread_gets_in_every_run() {
    let alone: Vec<_> = (0..16).map(|s| session(s, 60)).collect();
    let together: Vec<_> = std::thread::scope(|sc| {
        let h: Vec<_> = (0..16).map(|s| sc.spawn(move || session(s, 60))).collect();
        h.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(alone == together);
}

#[test]
fn equal_looking_words_match_in_every_script() {
    let (b, mut p) = (Box::new(Ben::new()), Box::new(Pool::new()));
    for (x, y) in [
        ("über", "u\u{308}ber"),
        ("Café", "CAFE\u{301}"),
        ("Việt", "Vie\u{323}\u{302}t"),
        ("istanbul", "İSTANBUL"),
        ("ΟΔΟΣ", "οδος"),
        ("كتاب", "كِتَابٌ"),
        ("كتاب", "\u{202b}كتـــاب\u{202c}"),
        ("שלום", "שָׁלוֹם"),
        ("Donaudampf", "Donau\u{ad}dampf"),
        ("がく", "か\u{3099}く"),
    ] {
        for (q, t) in [(x, y), (y, x)] {
            b.rerank(q, &[cand(t, 1.0)], &mut p).unwrap();
            assert_eq!(feature(&p, 0, "run_frac"), 1.0, "{q:?} and {t:?}");
            assert_eq!(feature(&p, 0, "cov_idf"), 1.0, "{q:?} and {t:?}");
            assert!(feature(&p, 0, "rabitq_cos") > 0.9, "{q:?} and {t:?}");
        }
    }
    for (w, words) in [("हिन्दी", 1), ("ที่นี่", 1), ("\u{301}\u{200f}", 0)] {
        b.rerank("x", &[cand(w, 1.0)], &mut p).unwrap();
        let want = (1.0 + words as f32).ln() / 5.0;
        assert!((feature(&p, 0, "doc_len_log") - want).abs() < 1e-6, "{w:?}");
    }
    for t in ["أين القطة؟", "猫はどこ？", "where?\u{200f} "] {
        b.rerank("x", &[cand(t, 1.0)], &mut p).unwrap();
        assert_eq!(feature(&p, 0, "doc_is_question"), 1.0, "{t}");
    }
}

/// A word that stands in every text must not start to look rare once its counter is full.
#[test]
fn a_word_in_every_text_stays_common_after_many_texts() {
    let (mut b, mut p) = (Box::new(Ben::new()), Box::new(Pool::new()));
    b.observe("seldom");
    for i in 0..300_000 {
        b.observe(if i % 100 == 0 { "the medium" } else { "the" });
    }
    let c = [cand("the", 1.0), cand("medium", 1.0), cand("seldom", 1.0)];
    b.rerank("the medium seldom", &c, &mut p).unwrap();
    let cov: Vec<f32> = (0..3).map(|i| feature(&p, i, "cov_idf")).collect();
    assert!(cov[0] < 0.01 && cov[0] < cov[1] && cov[1] < cov[2], "{cov:?}");
    assert_eq!(
        feature(&p, 2, "cov_plain"),
        1.0 / 3.0,
        "all three words are still known"
    );
}

/// The same keys under every tenant, changed and deleted in turn: nobody ever sees the row of somebody else.
#[test]
fn tenants_stay_apart_under_churn_and_after_reopening() {
    let (mut mem, mut log) = (Box::new(DbMem::new()), vec![0xffu8; 256 * 1024]);
    let mut model = std::collections::HashMap::new();
    let mut r = Rng(5);
    for _ in 0..3 {
        let mut db = Db::open(&mut mem, RamLog(&mut log), 9).unwrap();
        for _ in 0..6000 {
            let (t, k) = ([0, 1, 256, 257, u16::MAX][r.below(5)], [r.below(40) as u8]);
            if r.below(4) == 0 {
                db.delete(t, &k).unwrap();
                model.remove(&(t, k));
            } else {
                let v = [&t.to_le_bytes()[..], &vec![k[0]; r.below(60)]].concat();
                let other = Op {
                    tenant: t ^ 1,
                    key: &[200],
                    value: None,
                };
                let own = Op {
                    tenant: t,
                    key: &k,
                    value: Some(&v),
                };
                db.commit(&[own, other]).unwrap();
                model.insert((t, k), v);
            }
        }
        for t in [0, 1, 256, 257, u16::MAX] {
            for k in 0..40u8 {
                assert_eq!(db.get(t, &[k]), model.get(&(t, [k])).map(|v| &v[..]), "{t} {k}");
            }
        }
    }
}
