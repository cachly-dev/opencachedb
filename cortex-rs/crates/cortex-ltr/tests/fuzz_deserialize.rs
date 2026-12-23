//! Property-Tests der vier Textformate: beliebige und verstuemmelte Eingaben duerfen nie in Panik enden. Was
//! angenommen wird, muss sich auch benutzen lassen (bewerten, lernen, wieder schreiben), ohne Panik.
//!
//! Mehr Faelle: `PROPTEST_CASES=100000 cargo test --release -p cortex-ltr --test fuzz_deserialize`.

use std::sync::{Arc, LazyLock};

use cortex_ltr::*;
use proptest::collection::vec;
use proptest::prelude::*;

const F: usize = 3;
const ROWS: [f32; 12] = [
    0.0,
    1.0,
    -1.0,
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::MAX,
    f32::MIN,
    f32::MIN_POSITIVE,
    0.5,
    -0.0,
    2.0,
];

fn set() -> (Vec<f32>, Vec<f32>, Vec<usize>, Vec<f32>) {
    let x = (0..240).map(|i| ((i * 37 % 101) as f32) / 50.0 - 1.0).collect();
    let gain = (0..80).map(|i| (i % 4 == 0) as u8 as f32).collect();
    (x, gain, (1..=10).map(|g| g * 8).collect(), vec![1.0; 10])
}

fn trainset<'a>(s: &'a (Vec<f32>, Vec<f32>, Vec<usize>, Vec<f32>)) -> TrainSet<'a> {
    TrainSet {
        x: &s.0,
        n_features: F,
        gain: &s.1,
        groups: &s.2,
        weight: &s.3,
    }
}

static MODEL: LazyLock<String> = LazyLock::new(|| {
    let p = TrainParams {
        trees: 4,
        leaves: 5,
        min_leaf: 2,
        ..Default::default()
    };
    train(&trainset(&set()), &p).to_text()
});
static BASE: LazyLock<Arc<Bilinear>> =
    LazyLock::new(|| Arc::new(train_bilinear(&trainset(&set()), &BilinearParams::default())));
static BILINEAR: LazyLock<String> = LazyLock::new(|| BASE.to_text());

fn calibrator(method: Method, input: Input) -> String {
    let (score, relevant): (Vec<f32>, Vec<bool>) = (0..80).map(|i| (((i * 13) % 17) as f32 / 4.0, i % 3 == 0)).unzip();
    let groups: Vec<usize> = (1..=10).map(|g| g * 8).collect();
    let set = CalSet {
        score: &score,
        relevant: &relevant,
        groups: &groups,
        weight: &[1.0; 10],
    };
    Calibrator::fit(&set, method, input).unwrap().to_text()
}
static PLATT: LazyLock<String> = LazyLock::new(|| calibrator(Method::Platt, Input::Pool));
static ISOTONIC: LazyLock<String> = LazyLock::new(|| calibrator(Method::Isotonic, Input::Raw));

fn brains() -> Brains {
    let p = OnlineParams {
        slots: 16,
        ..Default::default()
    };
    Brains::new(Arc::clone(&BASE), p).unwrap()
}

fn words(n: usize) -> Associations {
    let mut c = Corpus::new();
    let cands: Vec<Candidate> = (0..n)
        .map(|i| Candidate {
            unit: c.push(&format!("wort{i} haus baum"), UnitMeta::default()),
            base: 1.0,
        })
        .collect();
    let mut out = Associations::default();
    c.associations("haus wort1", &cands, &mut out);
    out
}

fn learn(b: &mut Brains) {
    let words = words(4);
    let pool = Pool {
        x: &ROWS,
        words: &words,
    };
    let mut out = Vec::new();
    b.score("a", &pool, &mut out).unwrap();
    assert_eq!(out.len(), 4);
    for (helped, shown) in [([0], &[0, 1, 2, 3][..]), ([2], &[2, 0])] {
        let fb = Feedback { helped: &helped, shown };
        let _ = b.update("a", &pool, &fb);
    }
    b.score("a", &pool, &mut out).unwrap();
    let _ = (b.trust("a"), b.entry_trust("a"), b.reach("a"));
}

static ONLINE: LazyLock<String> = LazyLock::new(|| {
    let mut b = brains();
    learn(&mut b);
    b.export("a").unwrap()
});

/// Eine Aenderung an einem gueltigen Text. Woerter und Zeilen, nicht nur Bytes: so kommen die Eingaben am
/// Kopf vorbei und bis zu den Zahlen.
#[derive(Debug, Clone)]
enum Edit {
    Byte(prop::sample::Index, u8),
    Cut(prop::sample::Index),
    Word(prop::sample::Index, String),
    DropLine(prop::sample::Index),
    DoubleLine(prop::sample::Index),
}

fn word() -> impl Strategy<Value = String> {
    prop_oneof![
        prop::sample::select(vec![
            "0",
            "1",
            "-1",
            "-0",
            "+1",
            "",
            "32767",
            "-32768",
            "65535",
            "65536",
            "4096",
            "4294967295",
            "18446744073709551615",
            "18446744073709551616",
            "7f800000",
            "7fc00000",
            "ff7fffff",
            "7f7fffff",
            "00000001",
            "7fefffffffffffff",
            "ffefffffffffffff",
            "7ff0000000000000",
            "fff8000000000000",
            "0000000000000001",
            "8000000000000000",
        ])
        .prop_map(String::from),
        any::<i16>().prop_map(|n| n.to_string()),
        any::<u64>().prop_map(|n| n.to_string()),
        any::<u32>().prop_map(|n| format!("{n:08x}")),
        any::<u64>().prop_map(|n| format!("{n:016x}")),
        "\\PC{0,6}",
    ]
}

fn edit() -> impl Strategy<Value = Edit> {
    let i = any::<prop::sample::Index>;
    prop_oneof![
        1 => (i(), any::<u8>()).prop_map(|(i, b)| Edit::Byte(i, b)),
        1 => i().prop_map(Edit::Cut),
        5 => (i(), word()).prop_map(|(i, w)| Edit::Word(i, w)),
        1 => i().prop_map(Edit::DropLine),
        1 => i().prop_map(Edit::DoubleLine),
    ]
}

fn apply(text: &str, edits: &[Edit]) -> String {
    let mut s = text.to_owned();
    for e in edits {
        if s.is_empty() {
            break;
        }
        match e {
            Edit::Byte(i, b) => {
                let mut v = s.into_bytes();
                let at = i.index(v.len());
                v[at] = *b;
                s = String::from_utf8_lossy(&v).into_owned();
            }
            Edit::Cut(i) => {
                let v = &s.as_bytes()[..i.index(s.len())];
                s = String::from_utf8_lossy(v).into_owned();
            }
            Edit::Word(i, w) => {
                let mut all: Vec<&str> = s.split_inclusive([' ', '\n']).collect();
                let at = i.index(all.len());
                let end = all[at].chars().last().filter(|c| [' ', '\n'].contains(c));
                let new = format!("{w}{}", end.map(String::from).unwrap_or_default());
                all[at] = &new;
                s = all.concat();
            }
            Edit::DropLine(i) | Edit::DoubleLine(i) => {
                let mut all: Vec<&str> = s.split_inclusive('\n').collect();
                let at = i.index(all.len());
                match e {
                    Edit::DropLine(_) => _ = all.remove(at),
                    _ => all.insert(at, all[at]),
                }
                s = all.concat();
            }
        }
    }
    s
}

fn mutated(text: &'static LazyLock<String>) -> impl Strategy<Value = String> {
    vec(edit(), 1..6).prop_map(move |e| apply(text, &e))
}

fn use_model(s: &str) {
    let Ok(m) = Model::from_text(s) else { return };
    let mut out = Vec::new();
    let x: Vec<f32> = ROWS.iter().copied().cycle().take(2 * m.n_features()).collect();
    m.score(&x, &mut out);
    assert_eq!(out.len(), 2);
    let _ = m.split_counts();
    assert_eq!(Model::from_text(&m.to_text()).unwrap(), m);
}

fn use_bilinear(s: &str) {
    let Ok(m) = Bilinear::from_text(s) else { return };
    let x: Vec<f32> = ROWS.iter().copied().cycle().take(2 * m.n_features()).collect();
    let mut out = Vec::new();
    m.score(&x, &mut out);
    assert_eq!(out.len(), 2);
    assert_eq!(Bilinear::from_text(&m.to_text()).unwrap(), m);
}

fn use_calibrator(s: &str) {
    let Ok(c) = Calibrator::from_text(s) else { return };
    let mut out = Vec::new();
    for pool in [&ROWS[..], &ROWS[..1], &[]] {
        c.calibrate(pool, &mut out);
        assert_eq!(out.len(), pool.len());
        // Die Zusage des Typs: Wahrscheinlichkeiten.
        assert!(out.iter().all(|p| (0.0..=1.0).contains(p)), "{out:?}");
    }
    assert_eq!(Calibrator::from_text(&c.to_text()).unwrap(), c);
}

fn use_online(s: &str) {
    let mut b = brains();
    if b.import("a", s).is_err() {
        assert!(b.is_empty(), "abgelehnt, aber etwas geladen");
        return;
    }
    assert!(b.import("b", s).is_err(), "Zustand eines anderen Brains angenommen");
    learn(&mut b);
}

fn use_all(s: &str) {
    use_model(s);
    use_bilinear(s);
    use_calibrator(s);
    use_online(s);
}

/// Sonst pruefte der Test vielleicht nur, dass alles abgelehnt wird.
#[test]
fn the_seeds_are_valid() {
    Model::from_text(&MODEL).unwrap();
    Bilinear::from_text(&BILINEAR).unwrap();
    Calibrator::from_text(&PLATT).unwrap();
    Calibrator::from_text(&ISOTONIC).unwrap();
    brains().import("a", &ONLINE).unwrap();
}

/// Gefunden vom Fuzzer: das Modell wurde angenommen, und `split_counts` brach den Prozess ab.
#[test]
fn an_absurd_number_of_features_is_refused() {
    for n in ["65537", "875180590387134408", "18446744073709551615"] {
        assert!(Model::from_text(&format!("cortex-ltr 1 {n} 0")).is_err(), "{n}");
    }
    assert!(Model::from_text("cortex-ltr 1 65536 0").is_ok());
}

/// Gefunden vom Fuzzer: `nn + 1` und die Zaehler liefen ueber (Panik mit Ueberlauf-Pruefung).
#[test]
fn counters_at_their_limit_do_not_overflow() {
    assert!(Model::from_text(&format!("cortex-ltr 1 3 1\n{} 0", usize::MAX)).is_err());
    let (head, body) = ONLINE.split_once('\n').unwrap();
    let mut h: Vec<&str> = head.split(' ').collect();
    (h[6], h[7], h[8]) = ("18446744073709551615", "18446744073709551615", "4294967295");
    // Viele verlorene Streitfaelle: die erste Rueckmeldung setzt zurueck und erhoeht auch `rollbacks`.
    h[10] = "412e848000000000";
    let mut b = brains();
    b.import("a", &format!("{}\n{body}", h.join(" "))).unwrap();
    learn(&mut b);
    assert_eq!((b.updates("a"), b.rollbacks("a")), (u64::MAX, u32::MAX));
}

proptest! {
    #![proptest_config(ProptestConfig { failure_persistence: None, ..ProptestConfig::with_cases(cases(2000)) })]

    #[test]
    fn arbitrary_bytes_never_panic(b in vec(any::<u8>(), 0..400)) {
        use_all(&String::from_utf8_lossy(&b));
    }

    #[test]
    fn a_valid_head_with_arbitrary_words_never_panics(
        head in prop::sample::select(vec![
            "cortex-ltr 1", "cortex-ltr-bilinear 1", "cortex-ltr-calibrator 1 platt raw",
            "cortex-ltr-calibrator 1 isotonic pool", "cortex-ltr-online 1", "cortex-ltr-online 2",
        ]),
        lines in vec(vec(word(), 0..8), 0..8),
    ) {
        let body: Vec<String> = lines.iter().map(|l| l.join(" ")).collect();
        use_all(&format!("{head} {}", body.join("\n")));
    }

    #[test]
    fn mutated_models_never_panic(s in mutated(&MODEL)) { use_model(&s); }

    #[test]
    fn mutated_bilinear_models_never_panic(s in mutated(&BILINEAR)) { use_bilinear(&s); }

    #[test]
    fn mutated_platt_calibrators_stay_in_range(s in mutated(&PLATT)) { use_calibrator(&s); }

    #[test]
    fn mutated_isotonic_calibrators_stay_in_range(s in mutated(&ISOTONIC)) { use_calibrator(&s); }

    #[test]
    fn mutated_online_states_never_panic(s in mutated(&ONLINE)) { use_online(&s); }
}

/// `with_cases` uebergeht `PROPTEST_CASES`; hier soll die Variable gewinnen.
fn cases(default: u32) -> u32 {
    std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}
