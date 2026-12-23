//! Widerlegungstests der Online-Anpassung: Mandantentrennung, Vergessen, Grenzen, Fachjargon.

use cortex_ltr::*;
use std::sync::Arc;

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
const EVERY: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

/// Ohne Einstiegsschutz: jede Rueckmeldung wirkt sofort und ganz (der Waechter aus `Guard::default()` bleibt an).
fn at_once() -> OnlineParams {
    OnlineParams {
        min_updates: 0,
        anchor: 0.0,
        ..Default::default()
    }
}

/// Nur der Einstiegsschutz, ohne Waechter: der Zusatz bleibt linear, die Zahlen sind exakt nachzurechnen.
fn entry(min_updates: u64, anchor: f64) -> OnlineParams {
    OnlineParams {
        min_updates,
        anchor,
        guard: Guard::OFF,
        ..Default::default()
    }
}

struct World {
    corpus: Corpus,
    cands: Vec<Candidate>,
}

struct Case {
    x: Vec<f32>,
    words: Associations,
}

impl World {
    fn new() -> Self {
        let mut corpus = Corpus::new();
        for (i, t) in TEXTS.iter().enumerate() {
            let meta = UnitMeta {
                session: i as u32,
                ..Default::default()
            };
            corpus.push(t, meta);
        }
        let cands = (0..8)
            .map(|i| Candidate {
                unit: i,
                base: 8.0 - i as f32,
            })
            .collect();
        Self { corpus, cands }
    }

    fn ask(&self, q: &str) -> Case {
        let (mut x, mut words) = (vec![], Associations::default());
        self.corpus.features(q, &self.cands, &mut Scratch::default(), &mut x);
        self.corpus.associations(q, &self.cands, &mut words);
        Case { x, words }
    }

    /// Grundmodell, das auf EINER Frage gelernt hat, welcher Text oben steht.
    fn base(&self, best: usize) -> Arc<Bilinear> {
        let c = self.ask("payment gateway deploy");
        let mut gain = [0.0; 8];
        gain[best] = 1.0;
        let set = TrainSet {
            x: &c.x,
            n_features: N_FEATURES,
            gain: &gain,
            groups: &[8],
            weight: &[1.0],
        };
        Arc::new(train_bilinear(&set, &BilinearParams::default()))
    }

    fn brains(&self, p: OnlineParams) -> Brains {
        Brains::new(self.base(0), p).unwrap()
    }
}

impl Case {
    fn pool(&self) -> Pool<'_> {
        Pool {
            x: &self.x,
            words: &self.words,
        }
    }
}

fn helped(u: &[usize]) -> Feedback<'_> {
    Feedback {
        helped: u,
        shown: &EVERY,
    }
}

fn raw(b: &Brains, who: &str, c: &Case) -> Vec<f32> {
    let mut s = vec![];
    b.score(who, &c.pool(), &mut s).unwrap();
    s
}

fn bits(b: &Brains, who: &str, c: &Case) -> Vec<u32> {
    raw(b, who, c).iter().map(|v| v.to_bits()).collect()
}

fn rank(b: &Brains, who: &str, c: &Case, unit: usize) -> usize {
    let s = raw(b, who, c);
    s.iter().filter(|v| **v > s[unit]).count()
}

/// NEGATIVTEST: 1000 Rueckmeldungen von A aendern bei B kein einziges Bit, weder an Punkten noch am Zustand.
#[test]
fn updates_of_tenant_a_never_touch_tenant_b() {
    let w = World::new();
    let mut b = w.brains(at_once());
    let asks = ["the kessel is down", "payment gateway", "office holiday", "deploy pods"].map(|q| w.ask(q));
    let frozen = w.base(0);
    let of_base = asks.each_ref().map(|c| {
        let mut s = vec![];
        frozen.score(&c.x, &mut s);
        s.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    });
    // B hat eigenes Gelerntes, C hat nichts.
    b.update("b", &asks[2].pool(), &helped(&[4])).unwrap();
    let (before, state) = (asks.each_ref().map(|c| bits(&b, "b", c)), b.export("b").unwrap());
    let a_before = bits(&b, "a", &asks[0]);
    for i in 0..1000 {
        b.update("a", &asks[i % 4].pool(), &helped(&[7 - i % 8])).unwrap();
    }
    assert_ne!(
        bits(&b, "a", &asks[0]),
        a_before,
        "ohne Wirkung bei A bewiese der Test nichts"
    );
    assert_eq!(asks.each_ref().map(|c| bits(&b, "b", c)), before);
    assert_eq!(b.export("b").unwrap(), state);
    assert_eq!(
        asks.each_ref().map(|c| bits(&b, "c", c)),
        of_base,
        "ein neues Brain sieht nur das Grundmodell"
    );
    assert_eq!((b.updates("a"), b.updates("b"), b.updates("c")), (1000, 1, 0));
    // Loeschen von A laesst B stehen und setzt A auf das Grundmodell zurueck.
    assert!(b.forget("a"));
    assert_eq!(bits(&b, "a", &asks[0]), of_base[0]);
    assert_eq!(b.export("b").unwrap(), state);
}

/// Dieselben Rueckmeldungen ergeben denselben Zustand, egal was andere Brains dazwischen tun.
#[test]
fn interleaving_other_tenants_changes_nothing() {
    let w = World::new();
    let asks = ["the kessel is down", "office holiday"].map(|q| w.ask(q));
    let mut alone = w.brains(at_once());
    let mut mixed = w.brains(at_once());
    for i in 0..40 {
        let (c, u) = (&asks[i % 2], [[2], [5]][i % 2]);
        alone.update("a", &c.pool(), &helped(&u)).unwrap();
        mixed.update("x", &asks[0].pool(), &helped(&[5])).unwrap();
        mixed.update("a", &c.pool(), &helped(&u)).unwrap();
        mixed.update("y", &asks[1].pool(), &helped(&[2])).unwrap();
    }
    assert_eq!(alone.export("a"), mixed.export("a"));
}

/// Ein Zustand laesst sich nicht in ein fremdes Brain oder auf ein anderes Grundmodell laden.
#[test]
fn state_is_bound_to_tenant_and_base() {
    let w = World::new();
    let c = w.ask("the kessel is down");
    let mut b = w.brains(at_once());
    b.update("a", &c.pool(), &helped(&[2])).unwrap();
    let (state, want, clean) = (b.export("a").unwrap(), bits(&b, "a", &c), bits(&b, "b", &c));
    assert_eq!(b.import("b", &state), Err(OnlineError::Foreign));
    assert_eq!(bits(&b, "b", &c), clean);

    let mut fresh = w.brains(at_once());
    fresh.import("a", &state).unwrap();
    assert_eq!((bits(&fresh, "a", &c), fresh.updates("a")), (want.clone(), 1));
    let mut other = Brains::new(w.base(7), at_once()).unwrap();
    assert_eq!(other.import("a", &state), Err(OnlineError::Foreign));

    let short: String = state.lines().take(9).map(|l| format!("{l}\n")).collect();
    let nan = state.replacen(state.lines().nth(1).unwrap(), "7ff8000000000000", 1);
    for bad in ["", "cortex-ltr-online 1", &short, &nan, &format!("{state}00000000\n")] {
        assert!(matches!(fresh.import("a", bad), Err(OnlineError::Invalid(_))));
    }
    assert_eq!(
        bits(&fresh, "a", &c),
        want,
        "ein abgelehnter Zustand laesst den alten stehen"
    );
}

/// "Kessel" steht in keinem Text. Nach zwanzig Korrekturen profitiert auch eine anders gestellte Frage.
#[test]
fn learns_jargon_and_generalises_to_another_question() {
    let w = World::new();
    let (seen, new) = (w.ask("kessel is down"), w.ask("who can fix the kessel tonight"));
    let run = |word_rate| {
        let mut b = w.brains(OnlineParams {
            word_rate,
            tau: 1e-6, // nur der Wortteil lernt
            // Dieser Test misst, was der Wortteil roh lernen kann. Das Grundmodell liegt hier bei jeder
            // Rueckmeldung zu 100 % falsch; der Schutz (Reichweite, Widerspruch) ist in `online_guard.rs` geprueft.
            guard: Guard::OFF,
            ..at_once()
        });
        let before = rank(&b, "a", &new, 2);
        for _ in 0..20 {
            b.update("a", &seen.pool(), &helped(&[2])).unwrap();
        }
        (before, rank(&b, "a", &new, 2))
    };
    let (before, after) = run(3.0);
    assert!(before > 0 && after == 0, "{before} -> {after}");
    assert_eq!(run(0.0).1, before, "Gegenprobe: ohne Wortteil bleibt es dabei");
}

/// Fruehe Korrekturen ueberleben 200 spaetere zu anderen Fragen.
#[test]
fn early_corrections_survive_later_ones() {
    let w = World::new();
    let first = w.ask("kessel is down");
    let later = ["office holiday", "coffee filter", "vacation team lead"].map(|q| w.ask(q));
    let mut b = w.brains(at_once());
    for _ in 0..10 {
        b.update("a", &first.pool(), &helped(&[2])).unwrap();
    }
    assert_eq!(rank(&b, "a", &first, 2), 0);
    for i in 0..200 {
        let u = [[4], [5], [7]][i % 3];
        b.update("a", &later[i % 3].pool(), &helped(&u)).unwrap();
    }
    assert_eq!(rank(&b, "a", &first, 2), 0);
    assert!([4, 5, 7].iter().zip(&later).all(|(&u, c)| rank(&b, "a", c, u) == 0));
}

/// Speicher und Gewichte bleiben begrenzt, auch bei widerspruechlicher Dauerlast.
#[test]
fn hostile_feedback_stays_bounded() {
    let w = World::new();
    let c = w.ask("kessel is down");
    let mut b = w.brains(OnlineParams {
        max_shift: 2.0,
        max_brains: 2,
        slots: 64,
        drift: 0.05,
        ..at_once()
    });
    let size = b.bytes_per_brain();
    b.update("a", &c.pool(), &helped(&[1])).unwrap();
    let lines = b.export("a").unwrap().len();
    for i in 0..20_000 {
        b.update("a", &c.pool(), &helped(&[i % 8])).unwrap();
    }
    assert_eq!(b.bytes_per_brain(), size);
    assert!(
        b.export("a").unwrap().len() <= lines + 8,
        "der Zustand waechst nicht mit"
    );
    assert!(raw(&b, "a", &c).iter().all(|v| v.is_finite() && v.abs() < 200.0));
    b.update("b", &c.pool(), &helped(&[1])).unwrap();
    let third = b.update("c", &c.pool(), &helped(&[1]));
    assert_eq!(third, Err(OnlineError::Full), "kein Brain wird verdraengt");
    assert_eq!((b.updates("a"), b.updates("b"), b.len()), (20_001, 1, 2));
}

/// Bis zur 24. Rueckmeldung antwortet das Brain bitgleich mit dem Grundmodell, ab der 25. nicht mehr. Der Zaehler
/// ist je Brain: 1000 Rueckmeldungen von A schalten B nicht frei.
#[test]
fn few_updates_change_nothing_and_the_guard_is_per_tenant() {
    let w = World::new();
    let c = w.ask("the kessel is down");
    let p = entry(25, 25.0);
    assert_eq!(
        OnlineParams::default().min_updates,
        0,
        "Standard: Einstiegsschutz aus, der Waechter schuetzt"
    );
    let mut b = w.brains(p);
    let mut free = w.brains(entry(0, 0.0));
    let base = bits(&b, "neu", &c);
    for _ in 0..1000 {
        b.update("a", &c.pool(), &helped(&[5])).unwrap();
    }
    assert_ne!(bits(&b, "a", &c), base);
    for n in 1..=25 {
        b.update("b", &c.pool(), &helped(&[2])).unwrap();
        free.update("b", &c.pool(), &helped(&[2])).unwrap();
        assert_eq!(b.updates("b"), n);
        assert_eq!(bits(&b, "b", &c) == base, n < 25, "nach {n}");
        assert_eq!(b.entry_trust("b") > 0.0, n >= 25);
        assert_ne!(
            bits(&free, "b", &c),
            base,
            "Gegenprobe: ohne Schutz wirkt schon die erste"
        );
        // Gelernt wird von Anfang an, und zwar dasselbe.
        assert_eq!(b.export("b"), free.export("b"));
    }
}

/// Der Anker liefert genau `n / (n + anchor)` der gelernten Aenderung aus und laesst mit den Belegen nach.
#[test]
fn the_anchor_pulls_towards_the_base_model() {
    let w = World::new();
    let c = w.ask("the kessel is down");
    let mut free = w.brains(entry(0, 0.0));
    let mut held = w.brains(entry(0, 25.0));
    let base = raw(&free, "a", &c);
    let mut last = 0.0;
    for n in 1..=200 {
        free.update("a", &c.pool(), &helped(&[2])).unwrap();
        held.update("a", &c.pool(), &helped(&[2])).unwrap();
        let t = n as f64 / (n as f64 + 25.0);
        assert_eq!(held.entry_trust("a"), t);
        assert!(t > last);
        last = t;
        for ((h, f), b) in raw(&held, "a", &c).iter().zip(raw(&free, "a", &c)).zip(&base) {
            assert!(((h - b) as f64 - t * (f - b) as f64).abs() < 1e-4);
        }
    }
    assert_eq!(rank(&held, "a", &c, 2), 0);
}

#[test]
fn bad_calls_are_errors_and_change_nothing() {
    let w = World::new();
    let c = w.ask("kessel is down");
    let mut b = w.brains(OnlineParams::default());
    let short = Pool {
        x: &c.x[1..],
        words: &c.words,
    };
    for (pool, helped, shown) in [
        (c.pool(), &[8usize][..], &EVERY[..]),
        (c.pool(), &[], &EVERY),
        (c.pool(), &[3], &[3]),
        (short, &[1], &EVERY),
    ] {
        let r = b.update("a", &pool, &Feedback { helped, shown });
        assert!(matches!(r, Err(OnlineError::Invalid(_))));
    }
    assert!(b.is_empty());
    let d = OnlineParams::default();
    for p in [
        OnlineParams { tau: f64::NAN, ..d },
        OnlineParams { slots: 0, ..d },
        OnlineParams { drift: 1.0, ..d },
        OnlineParams { anchor: -1.0, ..d },
        OnlineParams { margin: -0.1, ..d },
        OnlineParams { margin: f64::NAN, ..d },
        OnlineParams {
            anchor: f64::INFINITY,
            ..d
        },
    ] {
        assert!(Brains::new(w.base(0), p).is_err());
    }
}

/// Die Online-Anpassung als Stufe 2 der Kaskade: dieselben Punkte wie ohne Kaskade, und nur fuer das eigene Brain.
/// Hoert Stufe 1 auf, wirkt keine Rueckmeldung.
#[test]
fn feedback_works_as_the_deep_stage_and_only_there() {
    let w = World::new();
    let mut b = w.brains(OnlineParams::default());
    let q = "the payment gateway";
    let case = w.ask(q);
    b.update("a", &case.pool(), &helped(&[5])).unwrap();
    let run = |who: &str, threshold: f32| {
        let quick = Bilinear::clone(&w.base(0));
        let (mut s, mut x, mut out) = (Scratch::default(), vec![], vec![]);
        let deep = |x: &[f32], out: &mut Vec<f32>| {
            let mut words = Associations::default();
            w.corpus.associations(q, &w.cands, &mut words);
            b.score(who, &Pool { x, words: &words }, out).unwrap();
        };
        let stage = Cascade { quick, threshold }.score(&w.corpus, q, &w.cands, (&mut s, &mut x), &mut out, deep);
        (stage, out)
    };
    for who in ["a", "b"] {
        assert_eq!(run(who, f32::INFINITY), (Stage::Deep, raw(&b, who, &case)));
    }
    assert_ne!(raw(&b, "a", &case), raw(&b, "b", &case));
    assert_eq!(run("a", 0.0).0, Stage::Quick);
    assert_eq!(run("a", 0.0), run("b", 0.0));
}

/// Der Rand lernt aus jedem Paar mehr: nach denselben fuenf Rueckmeldungen liegt der gemeldete Treffer weiter vor
/// dem besten anderen als ohne ihn, und ein anderer Mandant sieht davon nichts.
#[test]
fn a_margin_widens_the_lead_after_five_clicks() {
    let w = World::new();
    let case = w.ask("the kessel is down");
    let lead = |margin: f64| {
        let mut b = w.brains(OnlineParams {
            margin,
            ..entry(0, 0.0)
        });
        for _ in 0..5 {
            b.update("a", &case.pool(), &helped(&[1])).unwrap();
        }
        assert_eq!(bits(&b, "b", &case), bits(&w.brains(at_once()), "b", &case));
        let s = raw(&b, "a", &case);
        let next = (0..8).filter(|&i| i != 1).map(|i| s[i]).fold(f32::MIN, f32::max);
        s[1] - next
    };
    let (none, some) = (lead(0.0), lead(2.0));
    assert!(some > none, "{some} gegen {none}");
}
