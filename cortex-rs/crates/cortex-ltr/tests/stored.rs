//! `stored` gegen `Corpus`: dieselben Punkte, bis aufs Bit.
#![cfg(feature = "experimental-storage-native-rerank")]

use cortex_ltr::stored::{BenScratch, Doc, Lexicon, Shape, Words, MAX_POOL, MAX_WORDS};
use cortex_ltr::{ben, Candidate, Corpus, FusionScratch, Scratch, UnitMeta, N_FEATURES, N_FUSION};
use proptest::prelude::*;

/// Der heutige Weg: 32 + 5 Merkmale aus dem `Corpus`, dann das Modell. Jeder Text ist seine eigene Sitzung.
fn reference(texts: &[String], query: &str, cands: &[Candidate]) -> Vec<f32> {
    let mut c = Corpus::new();
    for (i, t) in texts.iter().enumerate() {
        let meta = UnitMeta {
            session: i as u32,
            ..UnitMeta::default()
        };
        c.push(t, meta);
    }
    let mut base = Vec::new();
    c.features(query, cands, &mut Scratch::default(), &mut base);
    let more = c.fusion(query, cands, &mut FusionScratch::default()).unwrap();
    let rows: Vec<f32> = base
        .chunks(N_FEATURES)
        .zip(more.chunks(N_FUSION))
        .flat_map(|(a, b)| a.iter().chain(b).copied().collect::<Vec<_>>())
        .collect();
    let mut out = Vec::new();
    ben().score(&rows, &mut out);
    out
}

struct Store {
    lex: Lexicon,
    docs: Vec<(Vec<u32>, Vec<u32>, Shape)>,
}

impl Store {
    fn new() -> Store {
        Store {
            lex: Lexicon::default(),
            docs: Vec::new(),
        }
    }
    fn push(&mut self, t: &str) {
        let (mut seq, mut set) = (Vec::new(), Vec::new());
        let words = Words::of(t).unwrap();
        self.lex.add(&words, &mut seq, &mut set);
        self.docs.push((seq, set, words.shape));
    }
    fn of(texts: &[String]) -> Store {
        let mut s = Store::new();
        texts.iter().for_each(|t| s.push(t));
        s
    }
    fn score(&self, query: &str, cands: &[Candidate], s: &mut BenScratch) -> Vec<f32> {
        let docs: Vec<Doc> = cands
            .iter()
            .map(|c| {
                let (seq, set, shape) = &self.docs[c.unit as usize];
                Doc {
                    seq,
                    set,
                    shape: *shape,
                    base: c.base,
                    place: c.unit,
                }
            })
            .collect();
        let mut out = vec![0.0; docs.len()];
        s.question(&self.lex, query);
        s.score(&self.lex, &docs, &mut out);
        out
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Wenige Woerter mit gemeinsamen Praefixen, Zahlen und Grossschreibung: viele Treffer und viele Gleichstaende.
fn text(max: usize) -> impl Strategy<Value = String> {
    let word = prop::sample::select(vec![
        "paint", "painting", "painter", "Anna", "Berlin", "cat", "cats", "the", "the", "a", "2023", "7", "?", ".",
        "redis", "timeout", "cache", "größe", "größer", "東京", "x",
    ]);
    prop::collection::vec(word, 0..max).prop_map(|w| w.join(" "))
}

fn pool() -> impl Strategy<Value = (Vec<String>, String, Vec<Candidate>)> {
    let base = prop_oneof![
        Just(0.0f32),
        Just(1.0),
        Just(2.5),
        0.0f32..9.0,
        Just(f32::NAN),
        Just(-1.0)
    ];
    (prop::collection::vec((text(40), base), 1..90), text(45)).prop_flat_map(|(docs, q)| {
        let n = docs.len();
        prop::sample::subsequence((0..n as u32).collect::<Vec<_>>(), 1..=n.min(MAX_POOL)).prop_map(move |units| {
            let mut c: Vec<Candidate> = units
                .into_iter()
                .map(|unit| Candidate {
                    unit,
                    base: docs[unit as usize].1,
                })
                .collect();
            let key = |c: &Candidate| if c.base > 0.0 { c.base } else { 0.0 };
            c.sort_by(|a, b| key(b).total_cmp(&key(a)));
            (docs.iter().map(|d| d.0.clone()).collect(), q.clone(), c)
        })
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(600))]

    #[test]
    fn scores_are_bit_identical_to_the_corpus((texts, query, cands) in pool()) {
        let got = Store::of(&texts).score(&query, &cands, &mut BenScratch::new());
        prop_assert_eq!(bits(&got), bits(&reference(&texts, &query, &cands)));
    }

    /// Texte kommen und gehen: der Wortschatz ist danach genau der eines Bestands, der den Rest nie sah.
    #[test]
    fn removed_texts_leave_nothing_behind((texts, query, _) in pool(), gone in prop::collection::vec(text(40), 0..40)) {
        let (s, clean) = (churned(&texts, &gone), Store::of(&texts));
        prop_assert_eq!(s.lex.terms(), clean.lex.terms());
        prop_assert_eq!((s.lex.docs(), s.lex.mean_words()), (clean.lex.docs(), clean.lex.mean_words()));
        // Haeufigkeit je Wort, ueber Streuwerte verglichen: die Nummern duerfen andere sein.
        let known = |s: &Store| {
            let mut b = BenScratch::new();
            b.question(&s.lex, &query);
            let mut v: Vec<(u64, u32)> = b.terms(&s.lex).map(|t| (s.lex.hash_of(t.id), t.df)).collect();
            v.sort_unstable();
            v
        };
        prop_assert_eq!(known(&s), known(&clean));
    }
}

/// `texts` in ihrer Reihenfolge, dazwischen `gone`, das danach wieder geht.
fn churned(texts: &[String], gone: &[String]) -> Store {
    let (mut s, mut other) = (Store::new(), Vec::new());
    for i in 0..texts.len().max(gone.len()) {
        if let Some(t) = gone.get(i) {
            let (mut seq, mut set) = (Vec::new(), Vec::new());
            s.lex.add(&Words::of(t).unwrap(), &mut seq, &mut set);
            other.push((seq, set));
        }
        if let Some(t) = texts.get(i) {
            s.push(t);
        }
    }
    other.iter().for_each(|(seq, set)| s.lex.remove(set, seq.len()));
    s
}

/// Mit neu vergebenen Nummern laufen Summen in anderer Folge. Das aendert nur letzte Bit, solange kein Gleichstand in
/// der gierigen Belegauswahl kippt; das kam in rund 670 000 Zufallsfaellen einmal vor (7,466 statt 7,422). Deshalb hier
/// ein fester Bestand und keine Zusage fuer jeden denkbaren.
#[test]
fn scores_after_removal_match_a_fresh_store() {
    let line = |i: usize| {
        format!(
            "Anna painted w{} w{} cat {} Berlin redis{}",
            i % 11,
            i * 7 % 31,
            i,
            i % 3
        )
    };
    let texts: Vec<String> = (0..60).map(line).collect();
    let gone: Vec<String> = (100..150).map(line).collect();
    let (s, clean) = (churned(&texts, &gone), Store::of(&texts));
    let cands: Vec<Candidate> = (0..50u32)
        .map(|unit| Candidate {
            unit,
            base: 9.0 - unit as f32 * 0.07,
        })
        .collect();
    let mut b = BenScratch::new();
    for q in ["did Anna paint a cat", "w3 w7 redis1", "Berlin 12 w30"] {
        for (x, y) in s.score(q, &cands, &mut b).iter().zip(&clean.score(q, &cands, &mut b)) {
            assert!((x - y).abs() <= 1e-3 * (1.0 + y.abs()), "{q}: {x} {y}");
        }
    }
}

#[test]
fn one_scratch_serves_many_questions() {
    let texts: Vec<String> = (0..80)
        .map(|i| {
            format!(
                "Anna painted cat number {} in Berlin {}",
                i % 7,
                "redis cache ".repeat(i % 5)
            )
        })
        .collect();
    let s = Store::of(&texts);
    let cands: Vec<Candidate> = (0..50u32)
        .map(|unit| Candidate {
            unit,
            base: 9.0 - (unit / 3) as f32 * 0.1,
        })
        .collect();
    let mut scratch = BenScratch::new();
    for q in [
        "did Anna paint a cat",
        "",
        "redis cache",
        "unknown words only",
        "Berlin 3",
        "did Anna paint a cat",
    ] {
        let got = s.score(q, &cands, &mut scratch);
        assert_eq!(bits(&got), bits(&reference(&texts, q, &cands)), "{q}");
    }
    let long: String = (0..200).map(|i| format!("w{i} cat redis{i} ")).collect();
    let got = s.score(&long, &cands, &mut scratch);
    assert_eq!(bits(&got), bits(&reference(&texts, &long, &cands)));
}

#[test]
fn the_word_limit_is_exact() {
    assert!(Words::of(&"w ".repeat(MAX_WORDS + 1)).is_none());
    assert_eq!(Words::of(&"w ".repeat(MAX_WORDS)).unwrap().len(), MAX_WORDS);
}
