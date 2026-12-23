//! Die Signale aus cortex-ben muessen als Merkmale messen, was sie dort messen.

use cortex_ltr::fusion::{dense, Dense, FusionScratch, FUSION, N_DENSE, N_FUSION};
use cortex_ltr::*;

fn at(n: &str) -> usize {
    FUSION.iter().position(|f| *f == n).unwrap()
}

fn rows(texts: &[(&str, u32)], q: &str, base: &[f32]) -> Vec<Vec<f32>> {
    let mut c = Corpus::new();
    for (t, session) in texts {
        let meta = UnitMeta {
            session: *session,
            ..Default::default()
        };
        c.push(t, meta);
    }
    let cands: Vec<Candidate> = base
        .iter()
        .enumerate()
        .map(|(i, &base)| Candidate { unit: i as u32, base })
        .collect();
    let v = c.fusion(q, &cands, &mut FusionScratch::default()).unwrap();
    assert!(v.iter().all(|x| x.is_finite()));
    v.chunks(N_FUSION).map(<[f32]>::to_vec).collect()
}

#[test]
fn levy_sees_swapped_roles_with_the_same_words() {
    let r = rows(
        &[("alpha blocks beta", 0), ("beta blocks alpha", 1)],
        "alpha blocks beta",
        &[1.0, 1.0],
    );
    let k = at("levy_word");
    assert!(r[0][k] > 0.9 && r[1][k] < 0.0, "{r:?}");
}

/// Eine Kopie aus derselben Sitzung bringt nichts, der ergaenzende Text wird vor ihr gewaehlt.
#[test]
fn pursuit_prefers_new_evidence_over_a_copy() {
    let r = rows(
        &[("redis timeout", 0), ("redis timeout", 0), ("nginx proxy", 1)],
        "redis timeout behind nginx proxy",
        &[1.0, 0.0, 0.0],
    );
    let k = at("pursuit_word_rr");
    assert_eq!((r[0][k], r[2][k]), (1.0, 0.5));
    assert!(r[1][k] < 0.5 && r[1][at("pursuit_word_gain")] < 1e-6);
}

/// Ein Text ohne Fragewort ist ueber einen starken Treffer erreichbar, ein fremder nicht.
#[test]
fn path_reaches_what_the_question_does_not_name() {
    let r = rows(
        &[
            ("outage caused by certificate renewal", 0),
            ("certificate renewal runs via cronjob", 1),
            ("holiday calendar", 2),
        ],
        "why the outage",
        &[2.0, 0.0, 0.0],
    );
    let k = at("path_word");
    assert!(r[1][k] > 0.1 && r[2][k] == 0.0, "{r:?}");
}

#[test]
fn hostile_queries_and_vectors() {
    for q in [
        "",
        "?!",
        "unbekannt",
        &"w ".repeat(5000),
        &(0..200).map(|i| format!("w{i} ")).collect::<String>(),
    ] {
        rows(&[("w1 w2 w3", 0), ("", 0)], q, &[0.0, 0.0]);
    }
    let c = [Candidate { unit: 0, base: 0.0 }; 2];
    let s = &mut FusionScratch::default();
    let (cls, tokens) = ([1.0, 0.0], [127i8, 0, 0, 127]);
    let ok = Dense {
        cls: &cls,
        tokens: &tokens,
    };
    let empty = Dense { cls: &cls, tokens: &[] };
    let v = dense(ok, &[ok, empty], &c, 2, s).unwrap();
    assert!(v.len() == 2 * N_DENSE && v.iter().all(|x| x.is_finite()));
    let short = Dense {
        cls: &cls[..1],
        tokens: &tokens,
    };
    let odd = Dense {
        cls: &cls,
        tokens: &tokens[..3],
    };
    for (q, d) in [(empty, ok), (ok, short), (ok, odd)] {
        assert!(dense(q, &[d, ok], &c, 2, s).is_err());
    }
    assert!(dense(ok, &[ok], &c, 2, s).is_err());
}
