//! Das mitgelieferte Grundmodell und der Rueckfall darauf.
use cortex_ltr::*;
use std::sync::Arc;

const WORDS: usize = N_FEATURES + N_FUSION;
const TEXT: &str = include_str!("../modell/ben-v1.txt");

struct Case {
    x: Vec<f32>,
    words: Associations,
}

fn case(scale: f32) -> Case {
    let mut c = Corpus::new();
    for (i, t) in [
        "Forms render widgets through BoundField",
        "queryset delete ignores ordering, see deletion module",
        "ordering of admin columns",
    ]
    .iter()
    .enumerate()
    {
        let m = UnitMeta {
            session: i as u32,
            ..Default::default()
        };
        c.push(t, m);
    }
    let q = "why does delete on a queryset ignore ordering";
    let cand = |unit, base: f32| Candidate {
        unit,
        base: base * scale,
    };
    let cands = [cand(2, 0.9), cand(1, 0.8), cand(0, 0.1)];
    let (mut one, mut words) = (vec![], Associations::default());
    c.features(q, &cands, &mut Scratch::default(), &mut one);
    let two = c.fusion(q, &cands, &mut FusionScratch::default()).unwrap();
    c.associations(q, &cands, &mut words);
    let x = one
        .chunks_exact(N_FEATURES)
        .zip(two.chunks_exact(N_FUSION))
        .flat_map(|(a, b)| a.iter().chain(b).copied())
        .collect();
    Case { x, words }
}

fn score(m: &Bilinear, x: &[f32]) -> Vec<f32> {
    let mut s = vec![];
    m.score(x, &mut s);
    s
}

#[test]
fn shipped_file_is_small_lossless_and_has_the_word_layout() {
    let m = ben();
    assert!(TEXT.len() < 50_000);
    assert_eq!((m.n_features(), m.rank()), (WORDS, 4));
    assert_eq!(m.to_text(), TEXT);
}

#[test]
fn ranks_the_covering_unit_first_whatever_the_unit_of_the_retrieval_score() {
    let a = score(&ben(), &case(1.0).x);
    assert!(a[1] > a[0] && a[1] > a[2], "{a:?}");
    for (x, y) in a.iter().zip(score(&ben(), &case(40.0).x)) {
        assert!((x - y).abs() < 1e-3, "{x} {y}");
    }
}

#[test]
fn missing_weights_fall_back_but_broken_ones_do_not() {
    let dir = std::env::temp_dir().join(format!("cortex-ltr-standard-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let own = dir.join("brain.txt");
    for l in [load_or_ben(None), load_or_ben(Some(&own))] {
        let l = l.unwrap();
        assert!(l.builtin && *l.model == *ben());
    }
    std::fs::write(&own, "cortex-ltr-bilinear 1 1 0\n0\n3f800000\n3f800000\n").unwrap();
    let l = load_or_ben(Some(&own)).unwrap();
    assert!(!l.builtin && l.model.n_features() == 1);
    std::fs::write(&own, "kaputt\n").unwrap();
    assert!(load_or_ben(Some(&own)).is_err());
    assert!(
        load_or_ben(Some(&dir)).is_err(),
        "a directory is not \"no weights yet\""
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_new_brain_answers_with_ben_and_then_learns_on_top() {
    let mut b = Brains::with_ben(OnlineParams::default()).unwrap();
    let c = case(1.0);
    let pool = Pool {
        x: &c.x,
        words: &c.words,
    };
    let mut s = vec![];
    b.score("neu", &pool, &mut s).unwrap();
    let cold = score(&ben(), &c.x);
    assert_eq!(s, cold);
    let fb = Feedback {
        helped: &[2],
        shown: &[0, 1, 2],
    };
    b.update("neu", &pool, &fb).unwrap();
    b.score("neu", &pool, &mut s).unwrap();
    assert!(s[2] - s[1] > cold[2] - cold[1]);
    b.score("anderes", &pool, &mut s).unwrap();
    assert_eq!(s, cold, "other brains keep the default");
    assert!(Arc::ptr_eq(&ben(), &ben()));
}
