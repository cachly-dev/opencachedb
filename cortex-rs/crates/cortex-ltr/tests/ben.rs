//! Der Betriebsweg von Ben v2.0 liefert genau die Merkmale der einzelnen Bausteine, auch mit benutzten Puffern.
use cortex_ltr::*;

const TEXTS: [&str; 5] = [
    "the payment gateway drops requests after the nightly deploy",
    "restart the payment gateway with the drain flag",
    "database migration runs before the pods roll",
    "gateways and payments are billed monthly",
    "holiday calendar for the office",
];

fn unit(v: [f32; 4]) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / n).collect()
}

fn world(times: usize) -> (Corpus, Vec<Candidate>, Vec<Vec<f32>>) {
    let mut c = Corpus::new();
    for i in 0..times * TEXTS.len() {
        let meta = UnitMeta {
            session: (i / 2) as u32,
            ..Default::default()
        };
        c.push(TEXTS[i % TEXTS.len()], meta);
    }
    let cands = (0..5).map(|i| Candidate {
        unit: i,
        base: 5.0 - i as f32,
    });
    let vecs = (0..5).map(|i| unit([1.0, i as f32, 0.5, (i * i) as f32 - 3.0]));
    (c, cands.collect(), vecs.collect())
}

fn ben(c: &Corpus, q: &str, cands: &[Candidate], vecs: &[Vec<f32>], s: &mut BenScratch) -> Vec<f32> {
    let docs: Vec<&[f32]> = vecs.iter().map(Vec::as_slice).collect();
    let mut out = vec![];
    c.ben(q, &unit([1.0, 1.0, 0.0, 0.0]), &docs, cands, s, &mut out)
        .unwrap();
    out
}

#[test]
fn the_serving_path_equals_its_parts() {
    let (c, cands, vecs) = world(1);
    let query = "why does the payment gateway drop requests";
    let got = ben(&c, query, &cands, &vecs, &mut BenScratch::default());
    assert_eq!(got.len(), 5 * N_BEN);

    let q = unit([1.0, 1.0, 0.0, 0.0]);
    let mut lex = vec![];
    c.features(query, &cands, &mut Scratch::default(), &mut lex);
    let words = c.fusion(query, &cands, &mut FusionScratch::default()).unwrap();
    let docs: Vec<Dense> = vecs
        .iter()
        .map(|v| Dense {
            cls: v,
            tokens: &[127, 0],
        })
        .collect();
    let ask = Dense {
        cls: &q,
        tokens: &[127, 0],
    };
    let near = dense(ask, &docs, &cands, 2, &mut FusionScratch::default()).unwrap();
    for (i, row) in got.chunks(N_BEN).enumerate() {
        assert_eq!(row[..N_FEATURES], lex[i * N_FEATURES..(i + 1) * N_FEATURES]);
        assert_eq!(row[N_FEATURES..][..N_FUSION], words[i * N_FUSION..(i + 1) * N_FUSION]);
        // cos, cos_rel, cos_rr, path_ctx, cos_bm25
        let want = [0, 1, 2, 8, 9].map(|k| near[i * N_DENSE + k]);
        assert_eq!(row[N_FEATURES + N_FUSION..], want);
    }
}

/// Puffer aus einem anderen, groesseren Korpus und einer anderen Frage aendern kein Bit.
#[test]
fn a_used_scratch_changes_nothing() {
    let (c, cands, vecs) = world(1);
    let (big, ..) = world(40);
    let mut s = BenScratch::default();
    let clean = ben(&c, "payment gateway", &cands, &vecs, &mut BenScratch::default());
    for q in ["database migration pods", "", "office holiday payment"] {
        ben(&big, q, &cands, &vecs, &mut s);
        assert_eq!(ben(&c, "payment gateway", &cands, &vecs, &mut s), clean);
    }
}

#[test]
fn wrong_vectors_are_refused_and_an_empty_pool_is_empty() {
    let (c, cands, vecs) = world(1);
    let docs: Vec<&[f32]> = vecs.iter().map(Vec::as_slice).collect();
    let (mut s, mut out) = (BenScratch::default(), vec![1.0]);
    assert!(c.ben("q", &[1.0], &docs, &cands, &mut s, &mut out).is_err());
    assert!(c.ben("q", &[1.0; 4], &docs[1..], &cands, &mut s, &mut out).is_err());
    c.ben("q", &[1.0; 4], &[], &[], &mut s, &mut out).unwrap();
    assert!(out.is_empty());
}
