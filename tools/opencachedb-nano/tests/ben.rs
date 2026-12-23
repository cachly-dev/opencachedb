use opencachedb_nano::ben::{BenError, FEATURES, MAX_CANDIDATES};
use opencachedb_nano::{Ben, Candidate, Pool, Sketch};

const TEXTS: [&str; 6] = [
    "The invoice for the server arrived on Monday.",
    "How do I read the invoice?",
    "Server costs rose to 420 euros in March.",
    "Anna plans the invoice run for the server team.",
    "The kubelet evicts pods when the disk is full.",
    "Lunch is at noon.",
];

fn cands(texts: &[&'static str]) -> Vec<Candidate<'static>> {
    let one = |(i, text): (usize, &&'static str)| Candidate {
        text,
        base: 5.0 - i as f32 * 0.2,
        recency: 0.5,
        sketch: Sketch::new(text),
    };
    texts.iter().enumerate().map(one).collect()
}

fn ben() -> (Box<Ben>, Box<Pool>) {
    let mut b = Box::new(Ben::new());
    TEXTS.iter().for_each(|t| b.observe(t));
    (b, Box::new(Pool::new()))
}

fn feature(p: &Pool, i: usize, name: &str) -> f32 {
    p.features(i)[FEATURES.iter().position(|f| f.0 == name).unwrap()]
}

#[test]
fn the_fixed_weights_prefer_matching_texts() {
    let (b, mut p) = ben();
    let mut c = cands(&TEXTS);
    // The best text comes last from the retrieval.
    c.reverse();
    c.iter_mut()
        .enumerate()
        .for_each(|(i, c)| c.base = 5.0 - i as f32 * 0.2);
    let order = b.rerank("server costs in March", &c, &mut p).unwrap().to_vec();
    assert_eq!(order[0], 3);
    assert_eq!(feature(&p, 3, "cov_plain"), 1.0);
    assert_eq!(feature(&p, 3, "proper_cov"), 1.0);
    assert_eq!(feature(&p, 4, "doc_is_question"), 1.0);
    // "server costs" is one of three pairs of neighbours, "in March" another.
    assert!((feature(&p, 3, "bigram_frac") - 2.0 / 3.0).abs() < 1e-6);
    assert_eq!(feature(&p, 3, "run_frac"), 0.5);
}

/// The words of the query do not occur in the right text. Feedback must connect them, also for another query with the
/// same term, and without damage elsewhere.
#[test]
fn learns_from_feedback() {
    let (mut b, mut p) = ben();
    let c = cands(&TEXTS);
    let target = 4;
    let other = b.rerank("what did the server cost in March", &c, &mut p).unwrap()[0];
    assert_ne!(b.rerank("node pressure on the server", &c, &mut p).unwrap()[0], target);
    let all: Vec<usize> = (0..c.len()).collect();
    let mut sure = Vec::new();
    for _ in 0..12 {
        let u = b.update(&p, &[target as usize], &all).unwrap();
        assert!(!u.rolled_back);
        sure.push(u.confidence);
        b.rerank("node pressure on the server", &c, &mut p).unwrap();
    }
    assert_eq!(p.order()[0], target);
    assert!(sure[11] > sure[0] + 0.2, "{sure:?}");
    assert_eq!(b.rerank("why is there node pressure", &c, &mut p).unwrap()[0], target);
    assert_eq!(
        b.rerank("what did the server cost in March", &c, &mut p).unwrap()[0],
        other
    );
    b.clear();
    assert_eq!((b.updates(), b.trust()), (0, 0.0));
}

/// Random feedback must not destroy the order: the shift of every score stays within the reach, and what the fixed
/// weights separate clearly stays separate.
#[test]
fn poisoned_feedback_is_contained() {
    let (mut b, mut p) = ben();
    let c = cands(&TEXTS);
    let (queries, mut r) = (["server costs in March", "read the invoice", "lunch at noon"], 1u32);
    let fixed: Vec<Vec<f32>> = queries
        .iter()
        .map(|q| {
            b.rerank(q, &c, &mut p).unwrap();
            p.scores().to_vec()
        })
        .collect();
    let all: Vec<usize> = (0..c.len()).collect();
    for n in 0..3000 {
        r = r.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let q = n % 3;
        b.rerank(queries[q], &c, &mut p).unwrap();
        for (s, f) in p.scores().iter().zip(&fixed[q]) {
            assert!(s.is_finite() && (s - f).abs() <= b.reach() + 1e-3);
        }
        let u = b.update(&p, &[(r >> 16) as usize % c.len()], &all).unwrap();
        assert!(u.confidence.is_finite() && (0.0..=1.0).contains(&u.trust));
    }
    assert!(b.rollbacks() > 0);
    assert_eq!(b.updates(), 3000);
}

/// Many consistent feedbacks: `f32` covariance stays usable and the order stays right.
#[test]
fn stays_stable_over_many_updates() {
    let (mut b, mut p) = ben();
    let c = cands(&TEXTS);
    let truth = [
        ("server costs in March", 2),
        ("how to read the invoice", 1),
        ("lunch at noon", 5),
    ];
    for n in 0..6000 {
        let (q, t) = truth[n % 3];
        b.rerank(q, &c, &mut p).unwrap();
        let shown = [0, 1, 2, 3, 4, 5];
        assert!(!b.update(&p, &[t], &shown).unwrap().rolled_back);
    }
    for (q, t) in truth {
        assert_eq!(b.rerank(q, &c, &mut p).unwrap()[0] as usize, t);
        assert!(p.scores().iter().all(|s| s.is_finite()));
    }
}

#[test]
fn hostile_input_is_refused_or_harmless() {
    let (mut b, mut p) = ben();
    let long: &'static str = Box::leak("wort Wörter 7 ".repeat(500).into_boxed_str());
    let c = cands(&["", "?!", long, "東京", TEXTS[0]]);
    for q in ["", "?", long, "東京 2024", "\u{0}\u{ffff}"] {
        assert_eq!(b.rerank(q, &c, &mut p).unwrap().len(), 5);
        assert!(p.scores().iter().all(|s| s.is_finite()), "{q}");
        b.update(&p, &[4], &[0, 1, 2, 3]).unwrap();
    }
    for (helped, shown) in [
        (&[][..], &[0][..]),
        (&[0], &[]),
        (&[0], &[0]),
        (&[5], &[0]),
        (&[0], &[usize::MAX]),
    ] {
        assert_eq!(b.update(&p, helped, shown), Err(BenError::Feedback));
    }
    assert!(b.rerank("x", &[], &mut p).unwrap().is_empty());
    assert_eq!(b.update(&p, &[0], &[1]), Err(BenError::Feedback));
    let mut bad = cands(&TEXTS);
    bad[0].base = f32::NAN;
    assert_eq!(b.rerank("x", &bad, &mut p), Err(BenError::Invalid));
    let many = vec![bad[1]; MAX_CANDIDATES + 1];
    assert_eq!(b.rerank("x", &many, &mut p), Err(BenError::Invalid));
}
