//! Suchen und Ordnen im Speicher gegen dieselben Schritte aus `cortex-index` und `cortex-ltr`.
#![cfg(feature = "experimental-storage-native-rerank")]

mod common;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

use common::*;
use cortex_index::bm25::{Bm25Builder, Bm25Params};
use cortex_ltr::stored::{BenScratch, Lexicon, Words};
use cortex_ltr::{ben, Candidate, Corpus, FusionScratch, Scratch, UnitMeta, N_FEATURES, N_FUSION};
use opencachedb_hot::fusion::{Outcome, RerankScratch, POOL};
use opencachedb_hot::*;
use proptest::prelude::*;

type Hit = (String, u32, u32);

/// Schlüssel und die Bitmuster von Ben und BM25+, beste zuerst.
fn search(s: &HotStore, tenant: &TenantId, q: &str) -> (Outcome, Vec<Hit>) {
    let mut v = Vec::new();
    let o = s.search(tenant, q, POOL, &mut RerankScratch::default(), |h| {
        v.push((h.key.to_owned(), h.score.to_bits(), h.base.to_bits()));
    });
    assert_eq!(o.hits, v.len());
    (o, v)
}

/// Dasselbe ohne den Speicher: erschöpfendes BM25+, dann `Corpus` und Ben v1.
fn reference(texts: &[(String, String)], q: &str) -> Vec<Hit> {
    let (mut lex, mut b, mut c) = (Lexicon::default(), Bm25Builder::new(), Corpus::new());
    let (mut seq, mut set) = (Vec::new(), Vec::new());
    for (i, (_, t)) in texts.iter().enumerate() {
        lex.add(&Words::of(t).unwrap(), &mut seq, &mut set);
        b.add_doc(&seq);
        let meta = UnitMeta {
            session: i as u32,
            ..UnitMeta::default()
        };
        c.push(t, meta);
    }
    let mut words = BenScratch::new();
    words.question(&lex, q);
    let terms: Vec<u32> = words.terms(&lex).map(|t| t.id).collect();
    let mut hits = Vec::new();
    b.build(Bm25Params::default()).exhaustive(&terms, POOL, &mut hits);
    let cands: Vec<Candidate> = hits
        .iter()
        .map(|h| Candidate {
            unit: h.doc,
            base: h.score,
        })
        .collect();
    let mut base = Vec::new();
    c.features(q, &cands, &mut Scratch::default(), &mut base);
    let more = c.fusion(q, &cands, &mut FusionScratch::default()).unwrap();
    let rows: Vec<f32> = (base.chunks(N_FEATURES).zip(more.chunks(N_FUSION)))
        .flat_map(|(a, b)| [a, b].concat())
        .collect();
    let mut score = Vec::new();
    if !cands.is_empty() {
        ben().score(&rows, &mut score);
    }
    let mut by: Vec<usize> = (0..cands.len()).collect();
    by.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
    by.iter()
        .map(|&i| {
            let key = texts[cands[i].unit as usize].0.clone();
            (key, score[i].to_bits(), cands[i].base.to_bits())
        })
        .collect()
}

fn fill(s: &HotStore, tenant: &TenantId, texts: &[(String, String)]) {
    let rows: Vec<Record> = texts
        .iter()
        .map(|(k, _)| Record {
            id: k.clone(),
            event: event(1),
        })
        .collect();
    for part in rows.chunks(5_000) {
        s.put_batch(tenant, part).unwrap();
    }
    for (k, t) in texts {
        assert!(s.attach_text(tenant, k, t).unwrap());
    }
}

/// Zipf-artig: wenige Wörter fast überall, viele nur einmal.
fn word(rng: &mut impl FnMut(u64) -> u64) -> String {
    let top = [20, 400, 20_000][rng(3) as usize];
    format!("w{}", rng(top))
}

fn corpus(n: usize, seed: u64) -> Vec<(String, String)> {
    let mut rng = random(seed);
    (0..n)
        .map(|i| {
            let len = 3 + rng(150) * rng(100) / 100;
            let words: Vec<String> = (0..len).map(|_| word(&mut rng)).collect();
            (format!("k{i}"), words.join(" "))
        })
        .collect()
}

fn random(mut z: u64) -> impl FnMut(u64) -> u64 {
    z |= 1;
    move |n| {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        z % n
    }
}

#[test]
fn a_large_store_ranks_bit_for_bit_like_the_libraries() {
    let dir = TempDir::new();
    let s = dir.open();
    let texts = corpus(12_000, 7);
    fill(&s, &t("a"), &texts);
    let mut rng = random(99);
    let mut proven = 0;
    for i in 0..12 {
        let q: Vec<String> = (0..1 + rng(12)).map(|_| word(&mut rng)).collect();
        let q = q.join(" ");
        let (o, got) = search(&s, &t("a"), &q);
        if o.exact {
            proven += 1;
            assert_eq!(got, reference(&texts, &q), "Frage {i}: {q}");
        }
    }
    assert!(
        proven >= 8,
        "nur {proven} von 12 bewiesen: der Vergleich prüft fast nichts"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn small_stores_rank_bit_for_bit_like_the_libraries(
        texts in prop::collection::vec("([a-c]{1,2}|Anna|paint(ing)?|7|\\?)( ([a-c]{1,2}|Anna|paint(er)?|7|\\?)){0,30}", 1..150),
        q in "([a-d]{1,2}|Anna|painted|7)( ([a-d]{1,2}|Anna|painted|7)){0,12}",
    ) {
        let texts: Vec<(String, String)> = texts.into_iter().enumerate().map(|(i, t)| (format!("k{i}"), t)).collect();
        let dir = TempDir::new();
        let s = dir.open();
        fill(&s, &t("a"), &texts);
        let (o, got) = search(&s, &t("a"), &q);
        prop_assert!(o.exact, "unter 512 Texten wird jeder nachgerechnet");
        prop_assert_eq!(got, reference(&texts, &q));
    }

    /// Schreiben, Ersetzen und Löschen in beliebiger Folge: gefunden wird genau, was jetzt einen Text hat, mit den
    /// BM25+-Punkten eines frischen Bestands.
    #[test]
    fn any_history_leaves_only_the_present(ops in prop::collection::vec((0u8..6, 0u8..25, "[a-e]( [a-e]){0,12}"), 1..80)) {
        let dir = TempDir::new();
        let s = dir.open();
        let (a, mut model) = (t("a"), BTreeMap::<String, String>::new());
        let mut rows = std::collections::BTreeSet::new();
        for (op, key, text) in ops {
            let k = format!("k{key}");
            match op {
                0 => {
                    s.put(&a, &k, &event(1)).unwrap();
                    rows.insert(k.clone());
                    model.remove(&k);
                }
                1 => {
                    prop_assert_eq!(s.delete(&a, &k).unwrap(), rows.remove(&k));
                    model.remove(&k);
                }
                2 => {
                    let two = [k.clone(), format!("k{}", key + 1)];
                    s.put_batch(&a, &two.clone().map(|id| Record { id, event: event(2) })).unwrap();
                    two.into_iter().for_each(|k| {
                        model.remove(&k);
                        rows.insert(k);
                    });
                }
                3 => {
                    let there = rows.contains(&k);
                    prop_assert_eq!(s.attach_text(&a, &k, &text).unwrap(), there);
                    if there {
                        model.insert(k, text);
                    }
                }
                _ => {
                    s.put_document(&a, &k, &event(3), &text).unwrap();
                    rows.insert(k.clone());
                    model.insert(k, text);
                }
            }
        }
        prop_assert_eq!(s.text_stats(&a).0, model.len());
        let fresh: Vec<(String, String)> = model.into_iter().collect();
        for q in ["a", "b c", "a e d d", "z"] {
            let sorted = |v: Vec<Hit>| {
                let mut v: Vec<_> = v.into_iter().map(|(k, _, base)| (k, base)).collect();
                v.sort();
                v
            };
            prop_assert_eq!(sorted(search(&s, &a, q).1), sorted(reference(&fresh, q)));
        }
    }
}

/// Weder Treffer noch Häufigkeiten eines Nachbarn: mit und ohne ihn kommt bitgleich dasselbe heraus.
#[test]
fn a_neighbour_changes_nothing() {
    let (alone, shared) = (TempDir::new(), TempDir::new());
    let (x, y) = (alone.open(), shared.open());
    let texts = corpus(300, 3);
    fill(&x, &t("a"), &texts);
    fill(&y, &t("a"), &texts);
    let theirs: Vec<(String, String)> = (0..400)
        .map(|i| (format!("k{i}"), format!("w1 w2 geheim{i} w7")))
        .collect();
    fill(&y, &t("b"), &theirs);
    for q in ["w1 w2 w7", "geheim3", "w19 w250"] {
        assert_eq!(search(&x, &t("a"), q).1, search(&y, &t("a"), q).1, "{q}");
    }
    assert!(search(&y, &t("a"), "geheim3").1.is_empty());
    assert_eq!(search(&y, &t("c"), "w1").1, []);
}

#[test]
fn texts_follow_their_row_and_do_not_survive_a_restart() {
    let dir = TempDir::new();
    let a = t("a");
    let s = dir.open();
    s.put_document(&a, "r", &event(1), "redis timeout").unwrap();
    assert_eq!(search(&s, &a, "redis").1.len(), 1);
    s.put_document(&a, "r", &event(2), "stripe webhook").unwrap();
    assert_eq!(
        (search(&s, &a, "redis").1.len(), search(&s, &a, "stripe").1.len()),
        (0, 1)
    );
    s.compact(&a).unwrap();
    assert_eq!(search(&s, &a, "stripe").1.len(), 1);
    drop(s);
    let s = dir.open();
    assert_eq!(s.get(&a, "r"), Some(event(2)));
    assert_eq!(search(&s, &a, "stripe").1, [], "Texte sind nicht dauerhaft");
    assert!(s.attach_text(&a, "r", "stripe webhook").unwrap());
    assert!(!s.attach_text(&a, "nie", "stripe").unwrap());
    assert_eq!(search(&s, &a, "stripe").1.len(), 1);
    assert!(s.delete(&a, "r").unwrap());
    assert_eq!((search(&s, &a, "stripe").1.len(), s.text_stats(&a)), (0, (0, 0)));
}

#[test]
fn the_budget_counts_texts_and_refuses_before_writing() {
    let dir = TempDir::new();
    let cfg = Config {
        max_index_bytes: 600_000,
        ..Config::default()
    };
    let s = HotStore::open(&dir.0, cfg).unwrap();
    let a = t("a");
    let text = |i: u32| (0..40).map(|w| format!("w{} ", w * i)).collect::<String>();
    let full = (0..100_000).find(|&i| match s.put_document(&a, &format!("k{i}"), &event(1), &text(i)) {
        Ok(()) => false,
        Err(HotError::IndexFull) => true,
        Err(e) => panic!("{e}"),
    });
    let full = full.expect("das Budget greift nie");
    assert!(full > 50, "schon nach {full} Texten voll");
    assert_eq!(
        s.get(&a, &format!("k{full}")),
        None,
        "abgelehnt heißt: nichts geschrieben"
    );
    assert!(s.stats().index_bytes <= cfg.max_index_bytes);
    for i in 0..full {
        assert!(s.delete(&a, &format!("k{i}")).unwrap());
    }
    s.compact(&a).unwrap();
    assert_eq!((s.stats().index_bytes, s.stats().entries), (0, 0));
}

#[test]
fn hostile_questions_and_texts() {
    let dir = TempDir::new();
    let s = dir.open();
    let a = t("a");
    s.put_document(&a, "leer", &event(1), "").unwrap();
    assert_eq!(search(&s, &a, "").1, []);
    s.put_document(&a, "lang", &event(1), &"wort ".repeat(16_384)).unwrap();
    let too_long = s.put_document(&a, "zu", &event(1), &"wort ".repeat(16_385));
    assert!(matches!(too_long, Err(HotError::TooLarge)));
    assert_eq!(s.get(&a, "zu"), None);
    s.put_document(&a, "ü", &event(1), "Größe 東京 \u{0}\u{202e} 7")
        .unwrap();
    for q in [
        "",
        "?!",
        "\u{0}",
        &"wort ".repeat(50_000),
        &(0..500).map(|i| format!("x{i} wort ")).collect::<String>(),
    ] {
        for (_, score, base) in search(&s, &a, q).1 {
            assert!(f32::from_bits(score).is_finite() && f32::from_bits(base).is_finite());
        }
    }
    assert_eq!(search(&s, &a, "größe 京").1[0].0, "ü");
    let mut n = 0;
    s.search(&a, "wort", 0, &mut RerankScratch::default(), |_| n += 1);
    assert_eq!(n, 0);
}

/// Schreiber mit und ohne Text gegen dieselben Schlüssel, dazu Leser. Am Ende hat genau die Zeile einen Text, deren
/// letzte Fassung einen mitbrachte, und kein Leser sieht je einen Text, der nicht zu seinem Schlüssel gehört.
#[test]
fn races_never_leave_a_stale_text() {
    let dir = TempDir::new();
    let s = dir.open();
    let (a, stop) = (t("a"), AtomicBool::new(false));
    std::thread::scope(|scope| {
        let writers: Vec<_> = (0..3u64)
            .map(|w| {
                let (s, a) = (&s, &a);
                scope.spawn(move || {
                    let mut rng = random(w * 77 + 5);
                    for _ in 0..250 {
                        let k = rng(6);
                        // Der Zeitstempel verrät, ob die Fassung einen Text hatte.
                        match rng(3) {
                            0 => s.put(a, &format!("k{k}"), &event(0)).unwrap(),
                            1 => drop(s.delete(a, &format!("k{k}")).unwrap()),
                            _ => s
                                .put_document(a, &format!("k{k}"), &event(1), &format!("alle nur{k}"))
                                .unwrap(),
                        }
                    }
                })
            })
            .collect();
        scope.spawn(|| {
            let mut scratch = RerankScratch::default();
            while !stop.load(Ordering::Relaxed) {
                s.search(&a, "nur3", 50, &mut scratch, |h| assert_eq!(h.key, "k3"));
            }
        });
        writers.into_iter().for_each(|w| w.join().unwrap());
        stop.store(true, Ordering::Relaxed);
    });
    let mut found: Vec<String> = search(&s, &a, "alle").1.into_iter().map(|h| h.0).collect();
    found.sort();
    let want: Vec<String> = (0..6)
        .map(|k| format!("k{k}"))
        .filter(|k| s.get(&a, k).is_some_and(|e| e.ts_ms == 1))
        .collect();
    assert_eq!(found, want);
}
