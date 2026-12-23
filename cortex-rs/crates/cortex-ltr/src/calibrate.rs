//! Aus Punkten werden Wahrscheinlichkeiten: P(relevant) in [0, 1].
//!
//! Die Modelle hier lernen eine Reihenfolge INNERHALB eines Pools. Ihre Punkte sind zwischen zwei Fragen nicht
//! vergleichbar, und eine feste Schwelle darauf bedeutet nichts. Ein [`Calibrator`] bildet sie auf
//! Wahrscheinlichkeiten ab, gelernt auf Fragen, die das Modell nicht gesehen hat.
//!
//! * [`Method::Platt`]: `1 / (1 + exp(-(a·v + b)))`. Zwei Zahlen, traegt auch bei wenigen Belegen.
//! * [`Method::Isotonic`]: stueckweise lineare, monotone Kurve (Pool Adjacent Violators). Ohne Annahme ueber die
//!   Form, braucht mehr Daten.
//!
//! `v` ist der Punkt selbst ([`Input::Raw`]) oder sein log-softmax im Pool ([`Input::Pool`]). Letzteres ist die
//! Groesse, auf die der listenweise Verlust von [`crate::bilinear`] lernt.
//!
//! **Die Reihenfolge bleibt.** Beide Abbildungen fallen nie; Gleichstaende koennen dazukommen (vor allem bei
//! isotonischer Kalibrierung und durch die Rundung nahe 0 und 1), darum weiter nach dem Punkt sortieren und nur
//! mit der Wahrscheinlichkeit schwellen. Gerechnet wird in f64; Ausgabe immer endlich und in [0, 1].

use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Platt,
    Isotonic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    Raw,
    Pool,
}

/// Punkte mit Urteil. `groups`: Ende jedes Pools, wie in [`crate::TrainSet`]; `weight`: Gewicht je Pool.
#[derive(Debug, Clone, Copy)]
pub struct CalSet<'a> {
    pub score: &'a [f32],
    pub relevant: &'a [bool],
    pub groups: &'a [usize],
    pub weight: &'a [f32],
}

#[derive(Debug, Clone, PartialEq)]
enum Map {
    Platt {
        a: f64,
        b: f64,
    },
    /// Stuetzstellen, `x` streng steigend, `y` nie fallend.
    Isotonic {
        x: Vec<f64>,
        y: Vec<f64>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Calibrator {
    input: Input,
    map: Map,
}

/// Ein nicht endlicher Punkt zaehlt als der schlechteste.
const WORST: f64 = -1e6;
/// Obergrenze der Stuetzstellen beim Laden; so viele entstehen beim Lernen nie.
const MAX_KNOTS: usize = 1 << 20;

fn finite(s: f32) -> f64 {
    if s.is_finite() {
        s as f64
    } else {
        WORST
    }
}

fn sigmoid(t: f64) -> f64 {
    1.0 / (1.0 + (-t).exp())
}

/// `ln Σ exp(s)`, ohne Ueberlauf.
fn log_sum_exp(pool: &[f32]) -> f64 {
    let top = pool.iter().fold(f64::NEG_INFINITY, |m, &s| m.max(finite(s)));
    top + pool.iter().map(|&s| (finite(s) - top).exp()).sum::<f64>().ln()
}

impl Input {
    /// Was von jedem Punkt des Pools abgezogen wird.
    fn shift(self, pool: &[f32]) -> f64 {
        match self {
            Input::Raw => 0.0,
            Input::Pool => log_sum_exp(pool),
        }
    }
}

/// Zwei-Parameter-Fit mit gedaempftem Newton-Verfahren auf dem gewichteten Log-Verlust. Die Ziele sind wie bei
/// Platt (1999) leicht von 0 und 1 weggezogen, damit trennbare Daten endliche Werte ergeben.
fn platt(d: &[(f64, bool, f64)]) -> (f64, f64) {
    let of = |hit: bool| d.iter().filter(|t| t.1 == hit).count() as f64;
    let (hi, lo) = ((of(true) + 1.0) / (of(true) + 2.0), 1.0 / (of(false) + 2.0));
    let total: f64 = d.iter().map(|t| t.2).sum();
    // Standardisiert ist die Hesse-Matrix gut gestellt, egal in welcher Groessenordnung die Punkte liegen.
    let mean = d.iter().map(|t| t.0 * t.2).sum::<f64>() / total;
    let std = (d.iter().map(|t| (t.0 - mean).powi(2) * t.2).sum::<f64>() / total)
        .sqrt()
        .max(1e-9);
    let y = |hit: bool| if hit { hi } else { lo };
    // ln(1 + e^t) - y·t, stabil fuer grosse |t|.
    let loss = |a: f64, b: f64| -> f64 {
        d.iter()
            .map(|&(v, hit, w)| {
                let t = a * (v - mean) / std + b;
                w * (t.max(0.0) + (-t.abs()).exp().ln_1p() - y(hit) * t)
            })
            .sum::<f64>()
    };
    let rate = d.iter().map(|&(_, hit, w)| w * y(hit)).sum::<f64>() / total;
    let (mut a, mut b) = (0.0, (rate / (1.0 - rate)).ln());
    let mut now = loss(a, b);
    for _ in 0..100 {
        let (mut ga, mut gb, mut haa, mut hab, mut hbb) = (0.0, 0.0, 1e-12 * total, 0.0, 1e-12 * total);
        for &(v, hit, w) in d {
            let x = (v - mean) / std;
            let p = sigmoid(a * x + b);
            let (g, h) = (w * (p - y(hit)), w * p * (1.0 - p));
            ga += g * x;
            gb += g;
            haa += h * x * x;
            hab += h * x;
            hbb += h;
        }
        let det = haa * hbb - hab * hab;
        let (da, db) = ((hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det);
        let mut step = 1.0;
        let next = loop {
            let l = loss(a - step * da, b - step * db);
            if l <= now || step < 1e-10 {
                break l;
            }
            step /= 2.0;
        };
        if !next.is_finite() || next > now {
            break;
        }
        (a, b) = (a - step * da, b - step * db);
        let gain = now - next;
        now = next;
        if gain <= 1e-12 * total {
            break;
        }
    }
    // Nie fallend: sind die Punkte wertlos oder verkehrt herum, bleibt die Grundrate statt einer Umkehr.
    if a <= 0.0 {
        return (0.0, (rate / (1.0 - rate)).ln());
    }
    (a / std, b - a * mean / std)
}

/// Zusammengelegte Vorbloecke: Gewicht, Summe der Treffer, Schwerpunkt des ersten und des letzten Vorblocks.
struct Level {
    weight: f64,
    hits: f64,
    from: f64,
    to: f64,
}

/// Pool Adjacent Violators auf Vorbloecken von mindestens `sqrt(n)` Beispielen. Ohne sie bestimmt am Rand ein
/// einzelnes Beispiel die Kurve, und aus einem Treffer wird "sicher". Jeder Vorblock liegt an seinem gewichteten
/// Schwerpunkt; zusammengelegte bilden eine Ebene vom ersten bis zum letzten. Zwischen zwei Ebenen wird linear
/// verbunden, damit es keine Spruenge gibt.
fn isotonic(d: &mut [(f64, bool, f64)]) -> (Vec<f64>, Vec<f64>) {
    d.sort_by(|a, b| a.0.total_cmp(&b.0));
    let least = (d.len() as f64).sqrt() as usize;
    let mut levels: Vec<Level> = Vec::new();
    let mut from = 0;
    while from < d.len() {
        let mut to = from + least;
        // Gleiche Punkte bleiben immer in einem Block.
        while to < d.len() && d[to].0 == d[to - 1].0 {
            to += 1;
        }
        // Der Rest am Ende reicht fuer keinen eigenen Block.
        if d.len() - to < least {
            to = d.len();
        }
        let block = &d[from..to];
        let weight = block.iter().map(|t| t.2).sum::<f64>();
        let x = block.iter().map(|t| t.0 * t.2).sum::<f64>() / weight;
        let hits = block.iter().filter(|t| t.1).map(|t| t.2).sum();
        let mut new = Level {
            weight,
            hits,
            from: x,
            to: x,
        };
        while let Some(l) = levels.pop_if(|l| l.hits / l.weight >= new.hits / new.weight) {
            new = Level {
                weight: l.weight + new.weight,
                hits: l.hits + new.hits,
                from: l.from,
                to: new.to,
            };
        }
        levels.push(new);
        from = to;
    }
    let (mut x, mut y): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    for l in levels {
        let p = (l.hits / l.weight)
            .clamp(0.0, 1.0)
            .max(y.last().copied().unwrap_or(0.0));
        for at in [l.from, l.to] {
            // Eine Ebene aus einem Vorblock hat nur eine Stuetzstelle; Rundung kann zwei zusammenfallen lassen.
            if x.last().is_none_or(|last| at > *last) {
                x.push(at);
                y.push(p);
            }
        }
    }
    (x, y)
}

impl Calibrator {
    /// Lernt die Abbildung. Die Punkte muessen von Fragen stammen, auf denen das Modell NICHT gelernt hat, sonst
    /// wird die Wahrscheinlichkeit zu hoch. Fehler, wenn die Laengen nicht passen oder eine Klasse fehlt.
    pub fn fit(set: &CalSet, method: Method, input: Input) -> Result<Self, &'static str> {
        let n = set.score.len();
        let rising = set.groups.windows(2).all(|w| w[0] <= w[1]);
        if set.relevant.len() != n || set.groups.last() != Some(&n) || !rising || set.weight.len() != set.groups.len() {
            return Err("Punkte, Urteile, Pools und Gewichte passen nicht zusammen");
        }
        if !set.weight.iter().all(|w| w.is_finite() && *w > 0.0) {
            return Err("Gewichte muessen endlich und groesser als 0 sein");
        }
        let hits = set.relevant.iter().filter(|r| **r).count();
        if hits == 0 || hits == n {
            return Err("braucht relevante und nicht relevante Beispiele");
        }
        let (mut d, mut from) = (Vec::with_capacity(n), 0);
        for (&to, &w) in set.groups.iter().zip(set.weight) {
            let pool = &set.score[from..to];
            let shift = input.shift(pool);
            d.extend(
                pool.iter()
                    .zip(&set.relevant[from..to])
                    .map(|(&s, &r)| (finite(s) - shift, r, w as f64)),
            );
            from = to;
        }
        let map = match method {
            Method::Platt => {
                let (a, b) = platt(&d);
                Map::Platt { a, b }
            }
            Method::Isotonic => {
                let (x, y) = isotonic(&mut d);
                Map::Isotonic { x, y }
            }
        };
        Ok(Self { input, map })
    }

    fn map(&self, v: f64) -> f32 {
        let p = match &self.map {
            Map::Platt { a, b } => sigmoid(a * v + b),
            Map::Isotonic { x, y } => {
                let i = x.partition_point(|k| *k <= v);
                match (i.checked_sub(1), x.get(i)) {
                    (None, _) => y[0],
                    (Some(l), None) => y[l],
                    (Some(l), Some(r)) => y[l] + (y[i] - y[l]) * ((v - x[l]) / (r - x[l])),
                }
            }
        };
        (p as f32).clamp(0.0, 1.0)
    }

    /// P(relevant) je Kandidat EINES Pools. Bei [`Input::Pool`] haengt der Wert vom ganzen Pool ab.
    pub fn calibrate(&self, pool: &[f32], out: &mut Vec<f32>) {
        let shift = self.input.shift(pool);
        out.clear();
        out.extend(pool.iter().map(|&s| self.map(finite(s) - shift)));
    }

    /// Zahl der gelernten Werte.
    pub fn n_params(&self) -> usize {
        match &self.map {
            Map::Platt { .. } => 2,
            Map::Isotonic { x, .. } => 2 * x.len(),
        }
    }

    /// Textform; Gleitkommazahlen als Bitmuster, also verlustfrei.
    pub fn to_text(&self) -> String {
        let input = match self.input {
            Input::Raw => "raw",
            Input::Pool => "pool",
        };
        let (kind, v): (_, Vec<f64>) = match &self.map {
            Map::Platt { a, b } => ("platt", vec![*a, *b]),
            Map::Isotonic { x, y } => ("isotonic", x.iter().chain(y).copied().collect()),
        };
        let mut s = format!("cortex-ltr-calibrator 1 {kind} {input} {}\n", v.len());
        v.iter().for_each(|v| {
            let _ = writeln!(s, "{:016x}", v.to_bits());
        });
        s
    }

    /// Liest [`Calibrator::to_text`]; lehnt alles ab, was nicht monoton waere oder [0, 1] verliesse.
    pub fn from_text(s: &str) -> Result<Self, String> {
        let mut lines = s.lines();
        let head: Vec<&str> = lines.next().unwrap_or("").split(' ').collect();
        let ["cortex-ltr-calibrator", "1", kind, input, n] = head[..] else {
            return Err("kein cortex-ltr-Kalibrator der Fassung 1".into());
        };
        let input = match input {
            "raw" => Input::Raw,
            "pool" => Input::Pool,
            _ => return Err("unbekannte Eingabe".into()),
        };
        let n: usize = n
            .parse()
            .ok()
            .filter(|n| *n <= 2 * MAX_KNOTS)
            .ok_or("Anzahl erwartet")?;
        let v: Vec<f64> = lines
            .map(|l| {
                u64::from_str_radix(l, 16)
                    .map(f64::from_bits)
                    .ok()
                    .filter(|v| v.is_finite())
            })
            .collect::<Option<_>>()
            .ok_or("Bitmuster einer endlichen Zahl erwartet")?;
        if v.len() != n {
            return Err("falsche Zahl von Werten".into());
        }
        let map = match (kind, &v[..]) {
            ("platt", &[a, b]) if a >= 0.0 => Map::Platt { a, b },
            ("isotonic", v) if !v.is_empty() && v.len().is_multiple_of(2) => {
                let (x, y) = v.split_at(v.len() / 2);
                let good = x.windows(2).all(|w| w[0] < w[1])
                    && y.windows(2).all(|w| w[0] <= w[1])
                    && y.iter().all(|p| (0.0..=1.0).contains(p));
                if !good {
                    return Err("Kurve faellt oder verlaesst [0, 1]".into());
                }
                Map::Isotonic {
                    x: x.to_vec(),
                    y: y.to_vec(),
                }
            }
            _ => return Err("Werte passen nicht zum Verfahren".into()),
        };
        Ok(Self { input, map })
    }
}

/// Mittlerer quadratischer Fehler der Wahrscheinlichkeiten. 0 ist perfekt; wer immer die Grundrate `r` sagt,
/// bekommt `r(1 - r)`.
pub fn brier(p: &[f32], relevant: &[bool]) -> f64 {
    assert_eq!(p.len(), relevant.len());
    let one = |(p, r): (&f32, &bool)| (*p as f64 - f64::from(u8::from(*r))).powi(2);
    p.iter().zip(relevant).map(one).sum::<f64>() / p.len().max(1) as f64
}

/// Erwarteter Kalibrierungsfehler ueber `bins` gleich BREITE Faecher: mittlerer Abstand zwischen genannter
/// Wahrscheinlichkeit und beobachteter Haeufigkeit, gewichtet nach Besetzung.
pub fn ece(p: &[f32], relevant: &[bool], bins: usize) -> f64 {
    assert!(p.len() == relevant.len() && bins > 0);
    let mut b = vec![(0.0f64, 0.0f64); bins];
    for (p, r) in p.iter().zip(relevant) {
        let e = &mut b[((*p as f64 * bins as f64) as usize).min(bins - 1)];
        *e = (e.0 + *p as f64, e.1 + f64::from(u8::from(*r)));
    }
    b.iter().map(|(p, r)| (p - r).abs()).sum::<f64>() / p.len().max(1) as f64
}

/// Wie [`ece`], aber mit gleich VOLLEN Faechern. Bei seltenen Belegen faellt mit gleich breiten fast alles in das
/// unterste Fach und verdeckt Fehler; hier nicht.
pub fn ece_equal_mass(p: &[f32], relevant: &[bool], bins: usize) -> f64 {
    assert!(p.len() == relevant.len() && bins > 0);
    let mut o: Vec<usize> = (0..p.len()).collect();
    o.sort_by(|&a, &b| p[a].total_cmp(&p[b]).then(a.cmp(&b)));
    let gap = |c: &[usize]| {
        let r = c.iter().filter(|&&i| relevant[i]).count() as f64;
        (c.iter().map(|&i| p[i] as f64).sum::<f64>() - r).abs()
    };
    o.chunks(p.len().div_ceil(bins).max(1)).map(gap).sum::<f64>() / p.len().max(1) as f64
}
