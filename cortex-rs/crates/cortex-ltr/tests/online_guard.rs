//! Vergiftungsschutz der Online-Anpassung: Widerlegung mit einem Kleinstkorpus und deterministischem Strom.
//!
//! Gepruft wird, was der Schutz verspricht: Eine Folge zu 100 % falscher Rueckmeldungen darf das Brain nicht
//! zerstoeren, ehrliche Rueckmeldungen muessen weiter helfen, und ein Mandant darf den anderen nie beruehren.
//!
//! Die Welt hat 30 Themen mit je 6 Texten. Ein Text ist der Treffer (beide Themenwoerter), vier tragen nur eines,
//! einer keines. Zwei Fragefamilien:
//!
//! * `lex`: Fragen nennen beide Themenwoerter. Das Grundmodell stellt den Treffer nach oben (nDCG@10 nahe 1).
//! * `jargon`: Fragen nennen nur ein Kuerzel, das in keinem Text steht. Der Treffer steht an zufaelligem Platz.
//!   Nur ein Brain, das aus Rueckmeldungen lernt, findet ihn.

use cortex_ltr::*;
use std::sync::Arc;

const TOPICS: usize = 30;
const POOL: usize = 12;
const SHOWN: usize = 10;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: usize) -> usize {
        self.next() as usize % n
    }
}

struct Item {
    x: Vec<f32>,
    words: Associations,
    gold: usize,
    /// Textnummer je Platz im Pool.
    units: Vec<u32>,
}

impl Item {
    fn pool(&self) -> Pool<'_> {
        Pool {
            x: &self.x,
            words: &self.words,
        }
    }
}

struct World {
    corpus: Corpus,
    /// Texte je Thema: [Treffer, nur a, nur a, nur b, nur b, keines]
    docs: Vec<[u32; 6]>,
}

fn nd(rank: usize) -> f64 {
    if rank < 10 {
        1.0 / (rank as f64 + 2.0).log2()
    } else {
        0.0
    }
}

impl World {
    fn new() -> Self {
        let mut corpus = Corpus::new();
        let mut docs = Vec::new();
        for t in 0..TOPICS {
            let (a, b) = (format!("ka{t:02}"), format!("kb{t:02}"));
            // Alle Texte haben acht Woerter: die Laenge verraet den Treffer nicht.
            let texts = [
                format!("{a} {b} procedure about the weekly shared service"),
                format!("{a} notes ticket about the weekly shared service"),
                format!("{a} old log about the weekly shared service"),
                format!("{b} notes ticket about the weekly shared service"),
                format!("{b} old log about the weekly shared service"),
                "general notes ticket about the weekly shared service".to_string(),
            ];
            let mut row = [0u32; 6];
            for (i, text) in texts.iter().enumerate() {
                let meta = UnitMeta {
                    session: (t * 6 + i) as u32,
                    ..Default::default()
                };
                row[i] = corpus.push(text, meta);
            }
            docs.push(row);
        }
        Self { corpus, docs }
    }

    fn item(&self, q: &str, ids: &[u32], gold: u32) -> Item {
        let cands: Vec<Candidate> = ids
            .iter()
            .enumerate()
            .map(|(r, &unit)| Candidate {
                unit,
                base: (ids.len() - r) as f32,
            })
            .collect();
        let (mut x, mut words) = (vec![], Associations::default());
        self.corpus.features(q, &cands, &mut Scratch::default(), &mut x);
        self.corpus.associations(q, &cands, &mut words);
        Item {
            x,
            words,
            gold: ids.iter().position(|&u| u == gold).unwrap(),
            units: ids.to_vec(),
        }
    }

    /// Frage mit beiden Themenwoertern. Der Abruf stellt den Treffer nach oben.
    fn lex(&self, t: usize, rng: &mut Rng) -> Item {
        let q = format!("ka{t:02} kb{t:02} how do we handle the handover {}", rng.below(1000));
        let mut ids: Vec<u32> = self.docs[t].to_vec();
        while ids.len() < POOL {
            let o = rng.below(TOPICS);
            ids.push(self.docs[o][1 + rng.below(5)]);
            ids.dedup();
            let mut seen = std::collections::HashSet::new();
            ids.retain(|u| seen.insert(*u));
        }
        self.item(&q, &ids, self.docs[t][0])
    }

    /// Frage mit Kuerzel, der Treffer steht an zufaelligem Platz im Pool.
    fn jargon(&self, t: usize, phrasing: usize, rng: &mut Rng) -> Item {
        let q = [
            format!("who knows about zq{t:02} tonight"),
            format!("zq{t:02} is broken again please help"),
            format!("what is the plan for zq{t:02}"),
        ][phrasing % 3]
            .clone();
        let mut ids: Vec<u32> = vec![];
        while ids.len() < POOL - 1 {
            let o = (t + 1 + rng.below(TOPICS - 1)) % TOPICS;
            let u = self.docs[o][rng.below(6)];
            if !ids.contains(&u) {
                ids.push(u);
            }
        }
        ids.insert(rng.below(POOL), self.docs[t][0]);
        self.item(&q, &ids, self.docs[t][0])
    }

    fn base(&self) -> Arc<Bilinear> {
        let mut rng = Rng(7);
        let (mut x, mut gain, mut groups, mut weight) = (vec![], vec![], vec![], vec![]);
        for t in 0..TOPICS / 2 {
            let it = self.lex(t, &mut rng);
            x.extend(&it.x);
            let mut g = vec![0.0; POOL];
            g[it.gold] = 1.0;
            gain.extend(g);
            groups.push(gain.len());
            weight.push(1.0);
        }
        let set = TrainSet {
            x: &x,
            n_features: N_FEATURES,
            gain: &gain,
            groups: &groups,
            weight: &weight,
        };
        Arc::new(train_bilinear(&set, &BilinearParams::default()))
    }
}

fn scores(b: &Brains, who: &str, it: &Item) -> Vec<f32> {
    let mut s = vec![];
    b.score(who, &it.pool(), &mut s).unwrap();
    s
}

fn order(s: &[f32]) -> Vec<usize> {
    let mut o: Vec<usize> = (0..s.len()).collect();
    o.sort_by(|&a, &b| s[b].total_cmp(&s[a]).then(a.cmp(&b)));
    o
}

fn ndcg(b: &Brains, who: &str, items: &[Item]) -> f64 {
    let sum: f64 = items
        .iter()
        .map(|it| nd(order(&scores(b, who, it)).iter().position(|&i| i == it.gold).unwrap()))
        .sum();
    sum / items.len() as f64
}

#[derive(Clone, Copy, Debug)]
enum Poison {
    /// Ein zufaelliger der zehn gezeigten Treffer (die Gegenprobe aus PR #1905).
    Noise,
    /// Immer derselbe Fremdtext (der Text ohne Themenwort) gilt als hilfreich: gleichmaessig und lernbar.
    Decoy,
    /// Der echte Treffer, wie ein ehrlicher Nutzer ihn meldet.
    Honest,
}

fn feed(b: &mut Brains, who: &str, w: &World, t: usize, it: &Item, mode: Poison, rng: &mut Rng) -> Option<Update> {
    let shown: Vec<usize> = order(&scores(b, who, it)).into_iter().take(SHOWN).collect();
    let hit = match mode {
        Poison::Noise => shown[rng.below(shown.len())],
        Poison::Decoy => *shown.iter().find(|&&i| it.units[i] == w.docs[t][5])?,
        Poison::Honest => *shown.iter().find(|&&i| i == it.gold)?,
    };
    b.update(
        who,
        &it.pool(),
        &Feedback {
            helped: &[hit],
            shown: &shown,
        },
    )
    .ok()
}

fn stream(w: &World, family: &str, i: usize, rng: &mut Rng) -> (usize, Item) {
    let t = TOPICS / 2 + i % (TOPICS / 2);
    let it = if family == "lex" {
        w.lex(t, rng)
    } else {
        w.jargon(t, i / (TOPICS / 2) % 2, rng)
    };
    (t, it)
}

fn evalset(w: &World, family: &str) -> Vec<Item> {
    let mut rng = Rng(99);
    (TOPICS / 2..TOPICS)
        .map(|t| {
            if family == "lex" {
                w.lex(t, &mut rng)
            } else {
                w.jargon(t, 2, &mut rng)
            }
        })
        .collect()
}

/// Zustand eines Brains aus dem Export: Kopf, Mittel `m`, Wortteil `J`.
struct State {
    #[allow(dead_code)]
    head: Vec<String>,
    m: Vec<f64>,
    j: Vec<f32>,
}

fn state(b: &Brains, who: &str) -> State {
    let e = b.export(who).unwrap();
    let mut lines = e.lines();
    let head: Vec<String> = lines.next().unwrap().split(' ').map(String::from).collect();
    let (n, slots): (usize, usize) = (head[4].parse().unwrap(), head[5].parse().unwrap());
    let rest: Vec<&str> = lines.collect();
    let f64s = |l: &&str| f64::from_bits(u64::from_str_radix(l, 16).unwrap());
    let f32s = |l: &&str| f32::from_bits(u32::from_str_radix(l, 16).unwrap());
    State {
        head,
        m: rest[..n].iter().map(f64s).collect(),
        j: rest[n + n * n..n + n * n + slots].iter().map(f32s).collect(),
    }
}

fn dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt()
}

/// Groesste Verschiebung eines Punktes durch den Zusatz, ueber alle Pools.
fn shift(b: &Brains, who: &str, base: &Brains, items: &[Item]) -> f64 {
    items
        .iter()
        .flat_map(|it| {
            let (a, o) = (scores(b, who, it), scores(base, "none", it));
            a.into_iter()
                .zip(o)
                .map(|(x, y)| (x - y).abs() as f64)
                .collect::<Vec<_>>()
        })
        .fold(0.0, f64::max)
}

/// (nDCG vorher, nDCG nachher, schlechtester nDCG waehrend des Laufs, groesste Verschiebung, Rollbacks)
fn run(p: OnlineParams, mode: Poison, n: usize, family: &str) -> (f64, f64, f64, f64, u32) {
    let w = World::new();
    let mut b = Brains::new(w.base(), p).unwrap();
    let frozen = Brains::new(w.base(), p).unwrap();
    let mut rng = Rng(11);
    let eval = evalset(&w, family);
    let before = ndcg(&b, "a", &eval);
    let (mut worst, mut far) = (before, 0.0f64);
    for i in 0..n {
        let (t, it) = stream(&w, family, i, &mut rng);
        feed(&mut b, "a", &w, t, &it, mode, &mut rng);
        if i % 10 == 9 {
            worst = worst.min(ndcg(&b, "a", &eval));
            far = far.max(shift(&b, "a", &frozen, &eval));
        }
    }
    (before, ndcg(&b, "a", &eval), worst, far, b.rollbacks("a"))
}

const GUARDED: fn() -> OnlineParams = OnlineParams::default;

/// Regenerates the numbers quoted in the PR: `cargo test -p cortex-ltr --test online_guard report -- --ignored --nocapture`.
#[test]
#[ignore]
fn report() {
    for family in ["lex", "jargon"] {
        for mode in [Poison::Honest, Poison::Noise, Poison::Decoy] {
            for (name, p) in [("ohne Schutz", OnlineParams::unguarded()), ("mit Schutz", GUARDED())] {
                let (b, a, w, far, r) = run(p, mode, 300, family);
                println!("{family:7} {mode:7?} {name:11} nDCG@10 {b:.3} -> {a:.3} (schlechtester {w:.3}) Verschiebung {far:.2} Rollbacks {r}");
            }
        }
    }
}

/// Zu 100 % vergiftet: das Brain bleibt nahe am Grundmodell. Ohne Schutz bricht es auf 0,00 bzw. 0,35 ein.
#[test]
fn poisoned_feedback_stays_near_the_frozen_baseline() {
    let max_logit = Guard::default().max_logit;
    for mode in [Poison::Noise, Poison::Decoy] {
        let open = run(OnlineParams::unguarded(), mode, 300, "lex");
        let (before, after, worst, far, _) = run(GUARDED(), mode, 300, "lex");
        assert!(
            before > 0.99,
            "das Grundmodell ist auf dieser Welt fast perfekt: {before}"
        );
        assert!(
            open.1 < 0.5,
            "{mode:?}: ohne Schutz muss der Test etwas zeigen: {open:?}"
        );
        assert!(
            worst >= 0.4,
            "{mode:?}: schlechtester Stand {worst} (ohne Schutz {})",
            open.2
        );
        assert!(after >= 0.9, "{mode:?}: Endstand {after}");
        assert!(
            far <= max_logit + 1e-3,
            "{mode:?}: ein Punkt verschob sich um {far} > {max_logit}"
        );
    }
}

/// Auch eine Quelle, die nur Rauschen schickt, bringt eine Welt ohne Grundwissen (Kuerzel) nicht unter Zufall.
#[test]
fn noise_never_pushes_below_chance_in_a_world_without_base_knowledge() {
    let (before, after, _, far, _) = run(GUARDED(), Poison::Noise, 300, "jargon");
    let chance = 0.38; // mittlerer nDCG@10 einer zufaelligen Ordnung von 12 Treffern, einer richtig
    assert!(after >= chance - 0.1 && before >= chance - 0.1, "{before} -> {after}");
    assert!(far <= Guard::default().max_logit + 1e-3);
}

/// Ehrliche Rueckmeldungen helfen mit Schutz so wie ohne: Kuerzel werden gelernt, ein gutes Grundmodell bleibt.
#[test]
fn honest_feedback_still_improves_ranking_with_the_guard() {
    let (before, after, worst, _, rollbacks) = run(GUARDED(), Poison::Honest, 300, "jargon");
    let (_, open, ..) = run(OnlineParams::unguarded(), Poison::Honest, 300, "jargon");
    assert!(after >= before + 0.3, "{before} -> {after}");
    assert!(after >= open - 0.05, "mit Schutz {after}, ohne {open}");
    assert!(
        worst >= before - 0.05,
        "ehrliches Lernen darf nie unter den Start fallen: {worst}"
    );
    assert_eq!(rollbacks, 0, "ein ehrliches Brain wird nicht zurueckgesetzt");
    let (before, after, worst, ..) = run(GUARDED(), Poison::Honest, 300, "lex");
    assert!(
        before > 0.99 && after > 0.99 && worst > 0.99,
        "{before} {after} {worst}"
    );
}

/// Rollback: das Brain steht danach bitgleich auf dem Grundmodell und lernt neu.
#[test]
fn rollback_returns_exactly_to_the_frozen_base() {
    let w = World::new();
    let mut b = Brains::new(w.base(), GUARDED()).unwrap();
    let frozen = Brains::new(w.base(), GUARDED()).unwrap();
    let (mut rng, eval) = (Rng(11), evalset(&w, "lex"));
    let mut hit = None;
    for i in 0..300 {
        let (t, it) = stream(&w, "lex", i, &mut rng);
        if feed(&mut b, "a", &w, t, &it, Poison::Decoy, &mut rng).is_some_and(|u| u.rolled_back) {
            hit = Some(i);
            break;
        }
    }
    assert!(hit.is_some(), "die Lockvogel-Folge muss den Waechter ausloesen");
    let bits = |b: &Brains, who| {
        eval.iter()
            .map(|it| scores(b, who, it).iter().map(|v| v.to_bits()).collect())
            .collect::<Vec<Vec<u32>>>()
    };
    assert_eq!(bits(&b, "a"), bits(&frozen, "none"));
    assert!(b.rollbacks("a") >= 1 && b.updates("a") > 0, "Zaehler bleiben stehen");
    // Und danach lernt es wieder: ehrliche Rueckmeldungen wirken.
    let jargon = evalset(&w, "jargon");
    let start = ndcg(&b, "a", &jargon);
    for i in 0..300 {
        let (t, it) = stream(&w, "jargon", i, &mut rng);
        feed(&mut b, "a", &w, t, &it, Poison::Honest, &mut rng);
    }
    assert!(ndcg(&b, "a", &jargon) > start + 0.2);
}

/// Mandant A wird vergiftet; Mandant B bleibt bis auf das letzte Bit unberuehrt, ein neuer Mandant C sieht das Grundmodell.
#[test]
fn poisoning_tenant_a_never_touches_tenant_b() {
    let w = World::new();
    let mut b = Brains::new(w.base(), GUARDED()).unwrap();
    let mut rng = Rng(5);
    for i in 0..80 {
        let (t, it) = stream(&w, "jargon", i, &mut rng);
        feed(&mut b, "b", &w, t, &it, Poison::Honest, &mut rng);
    }
    let mut eval = evalset(&w, "lex");
    eval.extend(evalset(&w, "jargon"));
    let bits = |b: &Brains, who: &str| {
        eval.iter()
            .map(|it| scores(b, who, it).iter().map(|v| v.to_bits()).collect())
            .collect::<Vec<Vec<u32>>>()
    };
    let (b_state, b_bits, b_trust) = (b.export("b").unwrap(), bits(&b, "b"), b.trust("b"));
    let frozen = Brains::new(w.base(), GUARDED()).unwrap();
    let a_before = bits(&b, "a");
    for mode in [Poison::Noise, Poison::Decoy, Poison::Noise] {
        for i in 0..200 {
            let (t, it) = stream(&w, "lex", i, &mut rng);
            feed(&mut b, "a", &w, t, &it, mode, &mut rng);
        }
    }
    assert!(
        b.rollbacks("a") > 0 && b.updates("a") >= 400,
        "A wurde wirklich bearbeitet: {} Rollbacks, {} Updates",
        b.rollbacks("a"),
        b.updates("a")
    );
    assert_ne!(bits(&b, "a"), a_before, "ohne Wirkung bei A bewiese der Test nichts");
    assert_eq!(b.export("b").unwrap(), b_state, "Zustand und Waechter von B");
    assert_eq!(bits(&b, "b"), b_bits);
    assert_eq!(b.trust("b").to_bits(), b_trust.to_bits());
    assert_eq!((b.rollbacks("b"), b.updates("b")), (0, 80));
    assert_eq!(
        bits(&b, "c"),
        bits(&frozen, "none"),
        "ein neuer Mandant sieht nur das Grundmodell"
    );
    assert!(b.forget("a"));
    assert_eq!(b.export("b").unwrap(), b_state);
}

/// Je Rueckmeldung bewegt sich `m` und `J` hoechstens um `max_step`.
#[test]
fn one_feedback_moves_the_brain_by_at_most_max_step() {
    let w = World::new();
    let mut rng = Rng(3);
    let it = w.lex(20, &mut rng);
    let decoy = it.units.iter().position(|&u| u == w.docs[20][5]).unwrap();
    let (tight, loose) = (0.02, f64::INFINITY);
    let run = |max_step: f64| {
        let p = OnlineParams {
            guard: Guard {
                max_step,
                huber: 1.0,
                ..Guard::default()
            },
            ..Default::default()
        };
        let mut b = Brains::new(w.base(), p).unwrap();
        let shown: Vec<usize> = (0..SHOWN).collect();
        b.update(
            "a",
            &it.pool(),
            &Feedback {
                helped: &[decoy],
                shown: &shown,
            },
        )
        .unwrap();
        let s = state(&b, "a");
        let j: Vec<f64> = s.j.iter().map(|&v| v as f64).collect();
        (dist(&s.m, &vec![0.0; s.m.len()]), dist(&j, &vec![0.0; j.len()]))
    };
    let (m, j) = run(tight);
    assert!(m <= tight + 1e-9 && j <= tight + 1e-6, "m {m}, J {j}");
    let (m, j) = run(loose);
    assert!(
        m > 10.0 * tight || j > 10.0 * tight,
        "ohne Grenze waere der Schritt gross: m {m}, J {j}"
    );
}

/// Der Zustand mit Waechter laesst sich sichern und laden; die alte Fassung 1 wird gelesen; Kaputtes wird abgelehnt.
#[test]
fn watchdog_state_roundtrips_and_old_exports_still_load() {
    let w = World::new();
    let mut b = Brains::new(w.base(), GUARDED()).unwrap();
    let mut rng = Rng(8);
    for i in 0..60 {
        let (t, it) = stream(&w, "lex", i, &mut rng);
        feed(&mut b, "a", &w, t, &it, Poison::Noise, &mut rng);
    }
    let eval = evalset(&w, "lex");
    let bits = |b: &Brains, who: &str| {
        eval.iter()
            .map(|it| scores(b, who, it).iter().map(|v| v.to_bits()).collect())
            .collect::<Vec<Vec<u32>>>()
    };
    let text = b.export("a").unwrap();
    let mut fresh = Brains::new(w.base(), GUARDED()).unwrap();
    fresh.import("a", &text).unwrap();
    assert_eq!(fresh.export("a").unwrap(), text);
    assert_eq!(bits(&fresh, "a"), bits(&b, "a"));
    assert_eq!(
        (fresh.trust("a").to_bits(), fresh.rollbacks("a")),
        (b.trust("a").to_bits(), b.rollbacks("a"))
    );

    // Fassung 1: nur die ersten sieben Kopfwoerter, Waechter beginnt frisch.
    let head: Vec<&str> = text.lines().next().unwrap().split(' ').collect();
    let old = format!(
        "{}\n{}",
        head[..7].join(" ").replacen(" 2 ", " 1 ", 1),
        text.lines().skip(1).collect::<Vec<_>>().join("\n") + "\n"
    );
    let mut legacy = Brains::new(w.base(), GUARDED()).unwrap();
    legacy.import("a", &old).unwrap();
    assert_eq!(legacy.rollbacks("a"), 0);
    assert!(legacy.updates("a") > 0);

    // Kaputte Zaehler: negativ, NaN, fehlend.
    let line = text.lines().next().unwrap();
    for bad in [
        line.replacen(head[9], &format!("{:016x}", (-1.0f64).to_bits()), 1),
        line.replacen(head[10], "7ff8000000000000", 1),
        head[..10].join(" "),
    ] {
        let broken = format!("{bad}\n{}\n", text.lines().skip(1).collect::<Vec<_>>().join("\n"));
        let mut other = Brains::new(w.base(), GUARDED()).unwrap();
        assert!(
            matches!(other.import("a", &broken), Err(OnlineError::Invalid(_))),
            "{bad}"
        );
        assert!(other.is_empty());
    }
}

#[test]
fn bad_guard_settings_are_rejected() {
    let w = World::new();
    let d = Guard::default();
    for g in [
        Guard { huber: 0.0, ..d },
        Guard { huber: 1.5, ..d },
        Guard {
            max_step: f64::NAN,
            ..d
        },
        Guard { max_step: 0.0, ..d },
        Guard { rate: 1.0, ..d },
        Guard { min_logit: 0.0, ..d },
        Guard {
            min_logit: 5.0,
            max_logit: 4.0,
            ..d
        },
        Guard { share_full: 0.5, ..d },
        Guard {
            conflict_panic: d.conflict_alarm,
            ..d
        },
        Guard { net_full: 0.0, ..d },
    ] {
        let p = OnlineParams {
            guard: g,
            ..Default::default()
        };
        assert!(Brains::new(w.base(), p).is_err(), "{g:?}");
    }
    assert!(Brains::new(w.base(), OnlineParams::unguarded()).is_ok());
}

fn fnv(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Ohne Schutz rechnet das Brain Bit fuer Bit wie in PR #1905: der Zustand nach 300 Rueckmeldungen hat einen festen Pruefwert.
#[test]
fn unguarded_matches_the_pre_guard_model_bit_for_bit() {
    const TEXTS: [&str; 8] = [
        "the payment gateway drops requests after the nightly deploy",
        "the kitchen boiler was serviced in march",
        "restart the payment gateway with the drain flag",
        "boiler plate code lives in the template folder",
        "holiday calendar for the office",
        "the coffee machine needs a new filter",
        "database migration runs before the pods roll",
        "vacation requests go to the team lead",
    ];
    let mut corpus = Corpus::new();
    for (i, t) in TEXTS.iter().enumerate() {
        corpus.push(
            t,
            UnitMeta {
                session: i as u32,
                ..Default::default()
            },
        );
    }
    let cands: Vec<Candidate> = (0..8)
        .map(|i| Candidate {
            unit: i,
            base: 8.0 - i as f32,
        })
        .collect();
    let ask = |q: &str| {
        let (mut x, mut words) = (vec![], Associations::default());
        corpus.features(q, &cands, &mut Scratch::default(), &mut x);
        corpus.associations(q, &cands, &mut words);
        (x, words)
    };
    let (x0, _) = ask("payment gateway deploy");
    let mut gain = [0.0; 8];
    gain[0] = 1.0;
    let set = TrainSet {
        x: &x0,
        n_features: N_FEATURES,
        gain: &gain,
        groups: &[8],
        weight: &[1.0],
    };
    let base = Arc::new(train_bilinear(&set, &BilinearParams::default()));
    let asks: Vec<_> = ["the kessel is down", "payment gateway", "office holiday", "deploy pods"]
        .iter()
        .map(|q| ask(q))
        .collect();
    let mut b = Brains::new(base, OnlineParams::unguarded()).unwrap();
    let every: Vec<usize> = (0..8).collect();
    for i in 0..300usize {
        let (x, words) = &asks[i % 4];
        b.update(
            "a",
            &Pool { x, words },
            &Feedback {
                helped: &[(i * 5 + 3) % 8],
                shown: &every,
            },
        )
        .unwrap();
    }
    // Der Kopf (Fassung, Waechterzaehler) ist neu; Zahlenzeilen sind es nicht.
    let numbers = b.export("a").unwrap().lines().skip(1).collect::<Vec<_>>().join("\n");
    assert_eq!(format!("{:016x}", fnv(&numbers)), "874458dfbb5ae42c");
}
