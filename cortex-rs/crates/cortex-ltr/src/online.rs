//! Online-Anpassung je Brain: ein eingefrorenes, geteiltes Grundmodell plus ein kleiner Zusatz je Mandant.
//!
//! ```text
//! s(q, d) = s0(z) + m·[z, s0(z)] + Σ_{t∈q, u∈d} J[h(t,u)]·e(t,u)
//!           fest     gelernt        gelernt
//! ```
//!
//! **Merkmalsteil `m`.** Bayessche logistische Regression auf Paaren (geholfen, nicht geholfen), Schritt
//! fuer Schritt mit voller Kovarianz `P` (Laplace-Naeherung, wie ein erweiterter Kalman-Filter). Der Prior
//! `N(0, tau²I)` sitzt auf dem Grundmodell. `P` merkt sich, welche Richtungen schon belegt sind: Spaetere
//! Rueckmeldungen verschieben sie kaum noch. Das ist der Schutz gegen das Vergessen frueherer Korrekturen,
//! ohne dass alte Fragen gespeichert werden muessen.
//!
//! **Wortteil `J`.** Duenne bilineare Form ueber Wortpaare, per Streuwert auf feste Plaetze gelegt. Sie lernt
//! Fachjargon: Frage sagt `t`, der richtige Text sagt `u`. `e(t,u)` ist das Produkt der IDF-Anteile, das ganze
//! `e` hat Laenge 1; der Zusatz ist damit `Σ` ueber fruehere Rueckmeldungen aus cos(Fragen)·cos(Texte).
//!
//! **Einstiegsschutz (waehlbar, Standard aus).** Wenige Rueckmeldungen sind eine schlechte Stichprobe. Bis
//! `min_updates` lernt das Brain mit, antwortet aber bitgleich mit dem Grundmodell. Danach haelt ein L2-Anker den Zusatz am Grundmodell:
//! ausgeliefert wird `n / (n + anchor)` des Gelernten. Das ist genau das Minimum von
//! `n·|d - gelernt|² + anchor·|d|²`, also ein Prior vom Gewicht `anchor` Rueckmeldungen auf "keine Aenderung", und
//! er gilt auch fuer den Wortteil, der sonst keinen Prior hat. Gelernt wird immer mit dem ungekuerzten Zustand.
//! Der Standardschutz ist der Waechter ([`Guard`], unten); beide lassen sich zusammen einschalten.
//!
//! **Grenzen, die immer gelten:** `|m| <= max_shift`, `|J| <= max_shift`, fester Speicher je Brain
//! ([`Brains::bytes_per_brain`]), eine Obergrenze fuer die Zahl der Brains. Jeder Schreibzugriff nennt genau
//! einen Mandanten; das Grundmodell hat keinen Schreibweg.
//!
//! **Schutz gegen vergiftete Rueckmeldungen ([`Guard`]).** Wer 100 % falsche Rueckmeldungen schickt, darf
//! sein eigenes Brain nicht zerstoeren koennen. Drei Stufen, alle je Mandant:
//!
//! 1. *Huber-Kappung:* der Anstoss einer Rueckmeldung ist hoechstens `huber` (statt bis 1). Eine einzelne
//!    Rueckmeldung, der das Modell stark widerspricht, bekommt so nur begrenztes Gewicht.
//! 2. *Schrittgrenze:* je Rueckmeldung bewegt sich `m` und `J` um hoechstens `max_step` (L2). Wie weit ein
//!    Brain insgesamt wandern darf, regelt weiter `max_shift`.
//! 3. *Reichweite und Waechter:* kein Punkt darf sich durch den Zusatz um mehr als `reach` Logits
//!    verschieben (weiche Kappung mit `tanh`). `reach` startet bei `min_logit` und waechst bis `max_logit`,
//!    sobald sich der Zusatz bewaehrt hat: Das Update vergleicht vor dem Lernen, wie das Grundmodell und der
//!    Zusatz jedes Paar der neuen Rueckmeldung ordnen. Wo sie sich uneinig sind, zaehlt ein Streitfall fuer
//!    den Zusatz (er hatte recht) oder gegen ihn. Echte Korrekturen gewinnen diese Streitfaelle klar,
//!    Rauschen nur etwa zur Haelfte. Verliert der Zusatz dauerhaft, oder widerspricht die Rueckmeldung
//!    dem Grundmodell schlechter als der Zufall, wird das Brain auf das Grundmodell zurueckgesetzt
//!    (Rollback) und lernt neu.
//!
//!    Damit ist der Schaden einer vergifteten Rueckmeldungsfolge begrenzt: Der Zusatz kann nur Kandidaten
//!    umordnen, deren Grundpunkte weniger als `2 * reach` auseinanderliegen.
//!
//! Grenze des Waechters: eine *gleichmaessige* Vergiftung (immer derselbe Fehler) kann das Modell
//! vorhersagen, der Vorsprung bleibt hoch. Gegen sie wirken nur die Reichweite, die Schrittgrenze und der
//! Widerspruch zum Grundmodell. Ein Mandant, dessen echte Wahrheit dauerhaft schlechter als der Zufall zum Grundmodell
//! passt, braucht ein anderes Grundmodell, keinen Zusatz.

use crate::bilinear::Bilinear;
use crate::features::{Candidate, Corpus, IdfTable};
use crate::qcache::MAX_TENANT_BYTES;
use crate::text::for_each_word;
use std::collections::HashMap;
use std::fmt::Write;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnlineParams {
    /// Standardabweichung des Priors je Merkmal: wie weit ein Gewicht ohne Beleg wandern darf.
    pub tau: f64,
    /// Gewicht einer Rueckmeldung, verteilt auf ihre Paare.
    pub weight: f64,
    /// Schrittweite des Wortteils.
    pub word_rate: f32,
    /// Anteil, um den `P` je Rueckmeldung zum Prior zurueckkehrt. 0: nie; > 0: folgt Drift.
    pub drift: f64,
    /// Obergrenze der Laenge beider Zusaetze.
    pub max_shift: f64,
    /// Plaetze des Wortteils, hoechstens 65 536.
    pub slots: usize,
    /// Hoechstzahl gleichzeitig gehaltener Brains.
    pub max_brains: usize,
    /// So viele Rueckmeldungen braucht ein Brain, bevor sie die Reihenfolge aendern (Einstiegsschutz). 0: sofort, so ist es im Standard.
    pub min_updates: u64,
    /// Staerke des L2-Ankers auf das Grundmodell, in Rueckmeldungen. 0: kein Anker, so ist es im Standard.
    pub anchor: f64,
    /// Verlangter Vorsprung eines Paares in Logits (weicher Randverlust `ln(1 + exp(margin - Abstand))`). 0: reine
    /// logistische Regression, so ist es im Standard. Groesser: auch knapp richtige Paare lernen weiter.
    pub margin: f64,
    /// Schutz gegen vergiftete Rueckmeldungen.
    pub guard: Guard,
}

/// Schutz gegen vergiftete oder widerspruechliche Rueckmeldungen, je Mandant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Guard {
    /// Obergrenze des Anstosses einer Rueckmeldung, in `(0, 1]`. 1: keine Kappung.
    pub huber: f64,
    /// Obergrenze der L2-Laenge, um die eine Rueckmeldung `m` und `J` je bewegt. `INFINITY`: keine.
    pub max_step: f64,
    /// Zerfall der Zaehler des Waechters je Rueckmeldung, in `[0, 1)`. 0: Waechter aus.
    pub rate: f64,
    /// So viele Rueckmeldungen nach Anlage oder Rollback darf der Waechter noch nicht zurueckrollen.
    pub warmup: u64,
    /// Reichweite des Zusatzes in Logits ohne jeden Beleg: weiter verschiebt er keinen Punkt.
    pub min_logit: f64,
    /// Reichweite des Zusatzes in Logits, wenn er sich voll bewaehrt hat. `INFINITY`: keine Kappung.
    pub max_logit: f64,
    /// Vorsprung (gewonnene minus verlorene Streitfaelle, in Rueckmeldungen gezaehlt), ab dem der Zusatz voll zaehlt.
    pub net_full: f64,
    /// Anteil gewonnener Streitfaelle, unter dem der Zusatz nichts bewiesen hat. Zufall liegt bei 0,5.
    pub share_min: f64,
    /// Anteil gewonnener Streitfaelle, ab dem der Zusatz voll zaehlt.
    pub share_full: f64,
    /// Rollback, wenn der Zusatz um so viele Streitfaelle hinten liegt.
    pub rollback_net: f64,
    /// Widerspruch (0,5 minus Trefferquote des Grundmodells auf den Rueckmeldungen), ab dem das Vertrauen sinkt.
    pub conflict_alarm: f64,
    /// Widerspruch, bei dem das Vertrauen 0 erreicht und das Brain zurueckgesetzt wird.
    pub conflict_panic: f64,
}

impl Guard {
    /// Verhalten vor dem Schutz (PR #1905): keine Kappung, keine Schrittgrenze, kein Waechter.
    pub const OFF: Self = Self {
        huber: 1.0,
        max_step: f64::INFINITY,
        rate: 0.0,
        warmup: 0,
        min_logit: f64::INFINITY,
        max_logit: f64::INFINITY,
        net_full: 1.0,
        share_min: 0.5,
        share_full: 1.0,
        rollback_net: f64::INFINITY,
        conflict_alarm: 1.0,
        conflict_panic: 2.0,
    };
}

impl Default for Guard {
    fn default() -> Self {
        Self {
            huber: 0.8,
            max_step: 1.0,
            rate: 0.03,
            warmup: 30,
            min_logit: 1.0,
            max_logit: 4.0,
            net_full: 4.0,
            share_min: 0.6,
            share_full: 0.8,
            rollback_net: 3.0,
            conflict_alarm: 0.3,
            conflict_panic: 0.45,
        }
    }
}

impl Default for OnlineParams {
    fn default() -> Self {
        Self {
            tau: 0.2,
            weight: 3.0,
            word_rate: 1.0,
            drift: 0.0,
            max_shift: 8.0,
            slots: 4096,
            max_brains: 10_000,
            min_updates: 0,
            anchor: 0.0,
            margin: 0.0,
            guard: Guard::default(),
        }
    }
}

impl OnlineParams {
    /// Wie `default()`, aber ohne den Schutz: bitgleich zum Stand vor der Haertung.
    pub fn unguarded() -> Self {
        Self {
            guard: Guard::OFF,
            ..Self::default()
        }
    }
}

/// Wortpaare je Kandidat, siehe [`Corpus::associations`].
#[derive(Debug, Clone, Default)]
pub struct Associations {
    ends: Vec<u32>,
    cells: Vec<(u32, f32)>,
    idf: IdfTable,
}

impl Associations {
    fn of(&self, i: usize) -> &[(u32, f32)] {
        let from = if i == 0 { 0 } else { self.ends[i - 1] };
        &self.cells[from as usize..self.ends[i] as usize]
    }
}

const Q_TOP: usize = 12;
const D_TOP: usize = 48;

impl Corpus {
    /// Wortpaare (Fragewort, Dokumentwort) je Kandidat: die 12 bzw. 48 seltensten Woerter, Laenge 1 je Kandidat.
    pub fn associations(&self, query: &str, cands: &[Candidate], out: &mut Associations) {
        out.ends.clear();
        out.cells.clear();
        // Sortieren statt suchen: eine Frage darf so lang sein wie ein Dokument.
        let mut asked: Vec<u64> = Vec::new();
        for_each_word(query, |w| asked.push(w.hash));
        asked.sort_unstable();
        asked.dedup();
        let df = |h: &u64| self.terms.get(h).map_or(0, |&t| self.df[t as usize]);
        let mut q: Vec<(f32, u64)> = asked.iter().map(|h| (self.idf(df(h)), *h)).collect();
        let rare = |v: &mut Vec<(f32, u64)>, k: usize| {
            let first = |a: &(f32, u64), b: &(f32, u64)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
            if v.len() > k {
                v.select_nth_unstable_by(k, first);
                v.truncate(k);
            }
            v.sort_unstable_by(first);
            let n = v.iter().map(|t| t.0 * t.0).sum::<f32>().sqrt().max(1e-9);
            v.iter_mut().for_each(|t| t.0 /= n);
        };
        rare(&mut q, Q_TOP);
        let mut d: Vec<(f32, u64)> = Vec::new();
        for c in cands {
            d.clear();
            let set = &self.units[c.unit as usize].set;
            d.extend(set.iter().map(|&t| (out.idf.get(self, t), self.hash_of[t as usize])));
            rare(&mut d, D_TOP);
            for &(a, t) in &q {
                for &(b, u) in &d {
                    let h = (t.rotate_left(17) ^ u).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    // Vorzeichen aus dem Streuwert: Zusammenstoesse heben sich im Mittel auf.
                    let v = if h & 1 == 0 { a * b } else { -a * b };
                    out.cells.push(((h >> 40) as u32, v));
                }
            }
            out.ends.push(out.cells.len() as u32);
        }
    }
}

/// Eine Frage mit ihren Kandidaten: Merkmale zeilenweise, dazu die Wortpaare derselben Kandidaten.
#[derive(Clone, Copy)]
pub struct Pool<'a> {
    pub x: &'a [f32],
    pub words: &'a Associations,
}

/// Eine Rueckmeldung zu einer Frage, wie `recall_feedback` sie liefert. Plaetze zeigen in den Pool.
#[derive(Debug, Clone, Copy)]
pub struct Feedback<'a> {
    /// Hat geholfen, oder ist die nachgereichte Korrektur.
    pub helped: &'a [usize],
    /// Wurde gezeigt und nicht als hilfreich gemeldet. Mehr als 16 werden nicht gelesen.
    pub shown: &'a [usize],
}

#[derive(Debug, Clone, PartialEq)]
pub enum OnlineError {
    /// Merkmalszahl, Platz oder Zahl passt nicht.
    Invalid(&'static str),
    /// Obergrenze der Brains erreicht. Kein Brain wird dafuer verdraengt.
    Full,
    /// Zustand gehoert zu einem anderen Mandanten oder Grundmodell.
    Foreign,
}

impl std::fmt::Display for OnlineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(why) => f.write_str(why),
            Self::Full => f.write_str("Obergrenze der Brains erreicht"),
            Self::Foreign => f.write_str("Zustand gehoert zu einem anderen Brain oder Grundmodell"),
        }
    }
}

impl std::error::Error for OnlineError {}

/// Was eine Rueckmeldung bewirkt hat.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Update {
    pub pairs: usize,
    /// Mittlere Wahrscheinlichkeit, die das Modell den Paaren VOR dem Lernen gab.
    pub confidence: f64,
    /// Vertrauen in den Zusatz nach dieser Rueckmeldung, 0..1. 1: voll, 0: nur Grundmodell.
    pub trust: f64,
    /// Der Waechter hat das Brain auf das Grundmodell zurueckgesetzt.
    pub rolled_back: bool,
}

const SHOWN_MAX: usize = 16;

/// Obergrenzen der Einstellungen. Darueber liefen Quadrate und `f32` ueber, und das Brain bestuende aus NaN.
const TAU_MAX: f64 = 1e3;
const LARGE: f64 = 1e6;

#[derive(Debug, Clone, PartialEq)]
struct Adapter {
    m: Vec<f64>,
    /// Kovarianz, `n x n`, symmetrisch.
    p: Vec<f64>,
    j: Vec<f32>,
    updates: u64,
    /// Rueckmeldungen seit Anlage oder Rollback.
    since: u64,
    rollbacks: u32,
    /// Zerfallende Zaehler der Streitfaelle: angepasstes Modell hat recht / Grundmodell hat recht.
    wins: f64,
    losses: f64,
    /// Zerfallendes Mittel der Trefferquote des Grundmodells auf den Rueckmeldungen, noch nicht entzerrt.
    base_hits: f64,
}

/// Setzt `now` auf `before + (now - before) * min(1, max_step / |now - before|)`. Gibt die Laenge davor zurueck.
fn clip_step<T: Copy + Into<f64>>(now: &mut [T], before: &[T], max_step: f64, from: impl Fn(f64) -> T) -> f64 {
    let long = now
        .iter()
        .zip(before)
        .map(|(a, b)| {
            let d: f64 = (*a).into() - (*b).into();
            d * d
        })
        .sum::<f64>()
        .sqrt();
    if long > max_step {
        let k = max_step / long;
        for (a, b) in now.iter_mut().zip(before) {
            let (x, y): (f64, f64) = ((*a).into(), (*b).into());
            *a = from(y + (x - y) * k);
        }
    }
    long
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Adapter {
    fn new(n: usize, p: &OnlineParams) -> Self {
        let mut cov = vec![0.0; n * n];
        (0..n).for_each(|i| cov[i * n + i] = p.tau * p.tau);
        Self {
            m: vec![0.0; n],
            p: cov,
            j: vec![0.0; p.slots],
            updates: 0,
            since: 0,
            rollbacks: 0,
            wins: 0.0,
            losses: 0.0,
            base_hits: 0.0,
        }
    }

    /// Vertrauen in den Zusatz, 0..1. Mit ausgeschaltetem Waechter immer 1.
    fn trust(&self, g: &Guard) -> f64 {
        if g.rate <= 0.0 {
            return 1.0;
        }
        let share = (self.wins + 1.0) / (self.wins + self.losses + 2.0);
        let earned = ((self.wins - self.losses) / g.net_full).clamp(0.0, 1.0)
            * ((share - g.share_min) / (g.share_full - g.share_min)).clamp(0.0, 1.0);
        earned
            .min(1.0 - (self.conflict(g) - g.conflict_alarm) / (g.conflict_panic - g.conflict_alarm).max(1e-9))
            .clamp(0.0, 1.0)
    }

    /// Weiter verschiebt der Zusatz keinen Punkt, in Logits.
    fn reach(&self, g: &Guard) -> f64 {
        if !g.max_logit.is_finite() {
            return f64::INFINITY;
        }
        g.min_logit + self.trust(g) * (g.max_logit - g.min_logit)
    }

    /// 0,5 minus Trefferquote des Grundmodells auf den bisherigen Rueckmeldungen (entzerrt). Positiv: Widerspruch.
    fn conflict(&self, g: &Guard) -> f64 {
        let seen = 1.0 - (1.0 - g.rate).powi(self.since.min(i32::MAX as u64) as i32);
        0.5 - self.base_hits / seen.max(1e-12)
    }

    fn doomed(&self, g: &Guard) -> bool {
        g.rate > 0.0
            && self.since >= g.warmup
            && (self.losses - self.wins >= g.rollback_net || self.conflict(g) >= g.conflict_panic)
    }

    fn words(&self, cells: &[(u32, f32)]) -> f64 {
        let s: f32 = cells.iter().map(|&(h, v)| self.j[h as usize % self.j.len()] * v).sum();
        s as f64
    }
}

/// Kann `p` eine Kovarianz sein: endlich, symmetrisch, keine negative Varianz in irgendeiner Richtung? Sonst wuechse
/// sie beim Lernen, statt zu fallen. Cholesky-Zerlegung mit etwas Spiel fuer Rundung.
fn is_covariance(p: &[f64], n: usize) -> bool {
    let top = (0..n).map(|i| p[i * n + i]).fold(0.0, f64::max);
    if !p.iter().all(|v| v.abs() <= top * (1.0 + 1e-6)) || top > TAU_MAX * TAU_MAX * (1.0 + 1e-6) {
        return false;
    }
    if top == 0.0 {
        return true;
    }
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let (a, b) = (p[i * n + j], p[j * n + i]);
            if (a - b).abs() > 1e-6 * top {
                return false;
            }
            let rest = (a + b) / 2.0 - dot(&l[i * n..i * n + j], &l[j * n..j * n + j]);
            l[i * n + j] = if i > j {
                rest / l[j * n + j]
            } else if rest + 1e-9 * top > 0.0 {
                (rest + 1e-9 * top).sqrt()
            } else {
                return false;
            };
        }
    }
    true
}

/// Der leere Name gehoert niemandem: alle Aufrufer, die ihren Mandanten vergessen, teilten sich ein Brain.
fn named(brain: &str) -> Result<(), OnlineError> {
    if brain.is_empty() || brain.len() > MAX_TENANT_BYTES {
        return Err(OnlineError::Invalid("Name des Brains fehlt oder ist zu lang"));
    }
    Ok(())
}

/// Grundmodell und die Zusaetze aller Brains eines Prozesses.
pub struct Brains {
    base: Arc<Bilinear>,
    base_id: u64,
    params: OnlineParams,
    adapters: HashMap<String, Adapter>,
}

fn fnv(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

impl Brains {
    pub fn new(base: Arc<Bilinear>, params: OnlineParams) -> Result<Self, OnlineError> {
        let upto = |v: f64, most: f64| v > 0.0 && v <= most; // auch NaN faellt hier durch
        let ok = upto(params.tau, TAU_MAX)
            && upto(params.weight, LARGE)
            && upto(params.max_shift, LARGE)
            && (0.0..1.0).contains(&params.drift)
            && (0.0..=LARGE).contains(&f64::from(params.word_rate))
            && (1..=65_536).contains(&params.slots)
            && params.anchor.is_finite()
            && params.anchor >= 0.0
            && params.margin.is_finite()
            && params.margin >= 0.0;
        let g = params.guard;
        let ok = ok
            && g.huber > 0.0
            && g.huber <= 1.0
            && g.max_step > 0.0 // auch NaN faellt hier durch
            && (0.0..1.0).contains(&g.rate)
            && g.min_logit > 0.0
            && g.max_logit >= g.min_logit
            && g.net_full > 0.0
            && (0.0..1.0).contains(&g.share_min)
            && g.share_full > g.share_min
            && g.share_full <= 1.0
            && g.rollback_net > 0.0
            && g.conflict_alarm.is_finite()
            && g.conflict_panic.is_finite()
            && (g.rate == 0.0 || g.conflict_panic > g.conflict_alarm);
        if !ok {
            return Err(OnlineError::Invalid("Einstellung ausserhalb des erlaubten Bereichs"));
        }
        Ok(Self {
            base_id: fnv(&base.to_text()),
            base,
            params,
            adapters: HashMap::new(),
        })
    }

    pub fn len(&self) -> usize {
        self.adapters.len()
    }

    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    /// Zahlen je Brain: Mittel, Kovarianz und Wortteil. Haengt nicht von der Zahl der Rueckmeldungen ab.
    pub fn bytes_per_brain(&self) -> usize {
        let n = self.base.n_features() + 1;
        8 * (n + n * n) + 4 * self.params.slots + size_of::<Adapter>()
    }

    pub fn updates(&self, brain: &str) -> u64 {
        self.adapters.get(brain).map_or(0, |a| a.updates)
    }

    /// Vertrauen in den Zusatz eines Brains, 0..1. Ein unbekanntes Brain hat nur das Grundmodell: 1.
    pub fn trust(&self, brain: &str) -> f64 {
        self.adapters.get(brain).map_or(1.0, |a| a.trust(&self.params.guard))
    }

    /// Anteil des Gelernten, der in [`Brains::score`] wirkt (Einstiegsschutz): 0 bis `min_updates`, danach
    /// `n / (n + anchor)`. Mit dem Standard (`min_updates` 0, `anchor` 0) ist es 1, sobald das Brain etwas gelernt hat.
    pub fn entry_trust(&self, brain: &str) -> f64 {
        let n = self.updates(brain);
        if n == 0 || n < self.params.min_updates {
            return 0.0;
        }
        n as f64 / (n as f64 + self.params.anchor)
    }

    /// Weiter verschiebt der Zusatz dieses Brains keinen Punkt, in Logits. Unbekanntes Brain: 0.
    pub fn reach(&self, brain: &str) -> f64 {
        self.adapters.get(brain).map_or(0.0, |a| a.reach(&self.params.guard))
    }

    /// Wie oft der Waechter dieses Brain auf das Grundmodell zurueckgesetzt hat.
    pub fn rollbacks(&self, brain: &str) -> u32 {
        self.adapters.get(brain).map_or(0, |a| a.rollbacks)
    }

    /// Loescht alles Gelernte eines Brains.
    pub fn forget(&mut self, brain: &str) -> bool {
        self.adapters.remove(brain).is_some()
    }

    fn check(&self, pool: &Pool) -> Result<usize, OnlineError> {
        let f = self.base.n_features();
        if !pool.x.len().is_multiple_of(f) || pool.x.len() / f != pool.words.ends.len() {
            return Err(OnlineError::Invalid(
                "Merkmale passen nicht zum Modell oder zu den Wortpaaren",
            ));
        }
        Ok(f)
    }

    /// `[z, s0(z)]` und `s0(z)` einer Zeile.
    fn lift(&self, row: &[f32]) -> (Vec<f64>, f64) {
        let mut z = vec![0.0f32; row.len()];
        self.base.scale(row, &mut z);
        let s = self.base.eval(&z) as f64;
        let mut v: Vec<f64> = z.iter().map(|&x| x as f64).collect();
        v.push(s.clamp(-20.0, 20.0));
        (v, s)
    }

    /// Ein Punkt je Kandidat. Ein Brain ohne Rueckmeldungen oder mit weniger als `min_updates` bekommt bitgleich das
    /// Grundmodell.
    pub fn score(&self, brain: &str, pool: &Pool, out: &mut Vec<f32>) -> Result<(), OnlineError> {
        let f = self.check(pool)?;
        let entry = self.entry_trust(brain);
        let Some(a) = self.adapters.get(brain).filter(|_| entry > 0.0) else {
            self.base.score(pool.x, out);
            return Ok(());
        };
        out.clear();
        let reach = a.reach(&self.params.guard);
        out.extend(pool.x.chunks_exact(f).enumerate().map(|(i, row)| {
            let (v, s) = self.lift(row);
            let shift = entry * (dot(&a.m, &v) + a.words(pool.words.of(i)));
            // Ohne Kappung (`reach` unendlich) rechnet das Brain wie vor dem Schutz, bitgleich.
            if reach.is_finite() {
                (s + reach * (shift / reach).tanh()) as f32
            } else {
                (s + shift) as f32
            }
        }));
        Ok(())
    }

    /// Lernt aus einer Rueckmeldung, nur fuer `brain`. Der Name hat 1 bis [`MAX_TENANT_BYTES`] Byte. Ein mehrfach
    /// genannter Platz zaehlt einmal.
    pub fn update(&mut self, brain: &str, pool: &Pool, fb: &Feedback) -> Result<Update, OnlineError> {
        named(brain)?;
        let f = self.check(pool)?;
        let rows = pool.words.ends.len();
        if fb.helped.iter().chain(fb.shown).any(|&i| i >= rows) {
            return Err(OnlineError::Invalid("Platz ausserhalb des Pools"));
        }
        let mut seen = vec![false; rows];
        let mut fresh = |l: &[usize]| -> Vec<usize> {
            let mut l: Vec<usize> = (l.iter().copied())
                .filter(|&i| !std::mem::replace(&mut seen[i], true))
                .collect();
            l.truncate(SHOWN_MAX);
            l
        };
        let better = fresh(fb.helped);
        let worse = fresh(fb.shown);
        if better.is_empty() || worse.is_empty() {
            return Err(OnlineError::Invalid(
                "braucht einen hilfreichen und einen anderen Treffer",
            ));
        }
        if !self.adapters.contains_key(brain) && self.adapters.len() >= self.params.max_brains {
            return Err(OnlineError::Full);
        }
        let lift = |i: &usize| self.lift(&pool.x[i * f..(i + 1) * f]);
        let (hi, lo): (Vec<_>, Vec<_>) = (better.iter().map(lift).collect(), worse.iter().map(lift).collect());
        let (p, n) = (self.params, f + 1);
        let a = self
            .adapters
            .entry(brain.to_string())
            .or_insert_with(|| Adapter::new(n, &p));
        if p.drift > 0.0 {
            a.p.iter_mut().for_each(|v| *v *= 1.0 - p.drift);
            (0..n).for_each(|i| a.p[i * n + i] += p.drift * p.tau * p.tau);
        }
        let pairs = better.len() * worse.len();
        let w = p.weight / pairs as f64;
        let g = p.guard;
        // Vorab, bevor irgendetwas dieser Rueckmeldung gelernt ist: wie ordnen Grundmodell und angepasstes
        // Modell diese Paare, und wer hat recht, wo sie sich uneinig sind? Nur wenn der Waechter an ist.
        let (mut won, mut lost, mut hits) = (0.0, 0.0, 0.0);
        if g.rate > 0.0 {
            let (wb, ww): (Vec<f64>, Vec<f64>) = (
                better.iter().map(|&i| a.words(pool.words.of(i))).collect(),
                worse.iter().map(|&i| a.words(pool.words.of(i))).collect(),
            );
            let right = |margin: f64| match margin.partial_cmp(&0.0) {
                Some(std::cmp::Ordering::Greater) => 1.0,
                Some(std::cmp::Ordering::Equal) => 0.5,
                _ => 0.0,
            };
            let mut d = vec![0.0; n];
            for (bi, (zb, sb)) in hi.iter().enumerate() {
                for (wi, (zw, sw)) in lo.iter().enumerate() {
                    (0..n).for_each(|i| d[i] = zb[i] - zw[i]);
                    let own = sb - sw;
                    let (was, is) = (right(own), right(own + dot(&a.m, &d) + wb[bi] - ww[wi]));
                    hits += was / pairs as f64;
                    if is > was {
                        won += (is - was) / pairs as f64;
                    } else {
                        lost += (was - is) / pairs as f64;
                    }
                }
            }
        }
        let (m0, j0) = (
            a.m.clone(),
            if g.max_step.is_finite() {
                a.j.clone()
            } else {
                Vec::new()
            },
        );
        let (mut sure, mut d, mut pd) = (0.0, vec![0.0; n], vec![0.0; n]);
        let mut pull = vec![0.0f64; rows];
        for (bi, (zb, sb)) in better.iter().zip(&hi) {
            let wb = a.words(pool.words.of(*bi));
            for (wi, (zw, sw)) in worse.iter().zip(&lo) {
                (0..n).for_each(|i| d[i] = zb[i] - zw[i]);
                let margin = sb - sw + dot(&a.m, &d) + wb - a.words(pool.words.of(*wi));
                sure += 1.0 / (1.0 + (-margin).exp()) / pairs as f64;
                let prob = 1.0 / (1.0 + (p.margin - margin).exp());
                a.p.chunks_exact(n).zip(&mut pd).for_each(|(row, o)| *o = dot(row, &d));
                let h = w * (prob * (1.0 - prob)).max(1e-6);
                // Rundung darf die Varianz nicht unter null druecken.
                let k = 1.0 / (1.0 + h * dot(&d, &pd).max(0.0));
                for (i, row) in a.p.chunks_exact_mut(n).enumerate() {
                    let c = h * k * pd[i];
                    row.iter_mut().zip(&pd).for_each(|(v, x)| *v -= c * x);
                }
                // Huber: wie sehr das Modell auch irrt, der Anstoss ueberschreitet `huber` nicht.
                let push = (1.0 - prob).min(g.huber);
                let step = w * push * k;
                a.m.iter_mut().zip(&pd).for_each(|(m, x)| *m += step * x);
                pull[*bi] += push / pairs as f64;
                pull[*wi] -= push / pairs as f64;
            }
        }
        for (i, c) in pull.iter().enumerate().filter(|(_, c)| **c != 0.0) {
            for &(h, v) in pool.words.of(i) {
                let at = h as usize % a.j.len();
                a.j[at] += p.word_rate * *c as f32 * v;
            }
        }
        if g.max_step.is_finite() {
            clip_step(&mut a.m, &m0, g.max_step, |v| v);
            clip_step(&mut a.j, &j0, g.max_step, |v| v as f32);
        }
        let long = dot(&a.m, &a.m).sqrt();
        if long > p.max_shift {
            a.m.iter_mut().for_each(|v| *v *= p.max_shift / long);
        }
        let long = a.j.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
        if long > p.max_shift {
            a.j.iter_mut().for_each(|v| *v *= (p.max_shift / long) as f32);
        }
        // Ein geladener Stand darf die Zaehler am Anschlag haben.
        a.updates = a.updates.saturating_add(1);
        a.since = a.since.saturating_add(1);
        if g.rate > 0.0 {
            let keep = 1.0 - g.rate;
            a.wins = a.wins * keep + won;
            a.losses = a.losses * keep + lost;
            a.base_hits = a.base_hits * keep + g.rate * hits;
        }
        let mut rolled_back = false;
        if a.doomed(&g) {
            // Rollback: zurueck auf das Grundmodell, Zaehler bleiben, Anlauf beginnt neu.
            let (updates, rollbacks) = (a.updates, a.rollbacks.saturating_add(1));
            *a = Adapter::new(n, &p);
            (a.updates, a.rollbacks) = (updates, rollbacks);
            rolled_back = true;
        }
        Ok(Update {
            pairs,
            confidence: sure,
            trust: a.trust(&g),
            rolled_back,
        })
    }

    /// Zustand eines Brains als Text, bitgenau. Der Kopf bindet ihn an Mandant, Grundmodell und Groesse.
    pub fn export(&self, brain: &str) -> Option<String> {
        let a = self.adapters.get(brain)?;
        let mut s = format!(
            "cortex-ltr-online 2 {:016x} {:016x} {} {} {} {} {} {:016x} {:016x} {:016x}\n",
            fnv(brain),
            self.base_id,
            a.m.len(),
            a.j.len(),
            a.updates,
            a.since,
            a.rollbacks,
            a.wins.to_bits(),
            a.losses.to_bits(),
            a.base_hits.to_bits()
        );
        for v in a.m.iter().chain(&a.p) {
            let _ = writeln!(s, "{:016x}", v.to_bits());
        }
        for v in &a.j {
            let _ = writeln!(s, "{:08x}", v.to_bits());
        }
        Some(s)
    }

    /// Liest [`Brains::export`]. Lehnt fremde und kaputte Zustaende ab und laesst dann alles unveraendert. Kaputt ist
    /// auch, was Lernen nie ergibt: ein Zusatz ueber `max_shift` oder eine Kovarianz mit negativer Varianz.
    pub fn import(&mut self, brain: &str, s: &str) -> Result<(), OnlineError> {
        named(brain)?;
        let bad = OnlineError::Invalid("kein lesbarer Online-Zustand der Fassung 1 oder 2");
        let mut lines = s.lines();
        let head: Vec<&str> = lines.next().unwrap_or("").split(' ').collect();
        // Fassung 1 (vor dem Waechter) wird gelesen und beginnt mit frischem Waechter.
        let (who, base, n, slots, updates, watch) = match head[..] {
            ["cortex-ltr-online", "1", who, base, n, slots, updates] => (who, base, n, slots, updates, None),
            ["cortex-ltr-online", "2", who, base, n, slots, updates, since, rollbacks, wins, losses, hits] => (
                who,
                base,
                n,
                slots,
                updates,
                Some((since, rollbacks, [wins, losses, hits])),
            ),
            _ => return Err(bad),
        };
        if who != format!("{:016x}", fnv(brain)) || base != format!("{:016x}", self.base_id) {
            return Err(OnlineError::Foreign);
        }
        let want = self.base.n_features() + 1;
        if n != want.to_string() || slots != self.params.slots.to_string() {
            return Err(bad);
        }
        let updates: u64 = updates.parse().map_err(|_| bad.clone())?;
        let (mut since, mut rollbacks, mut counts) = (0u64, 0u32, [0.0f64; 3]);
        if let Some((s, r, c)) = watch {
            let bits = |t: &str| u64::from_str_radix(t, 16).map(f64::from_bits).map_err(|_| bad.clone());
            (since, rollbacks) = (s.parse().map_err(|_| bad.clone())?, r.parse().map_err(|_| bad.clone())?);
            for (o, t) in counts.iter_mut().zip(c) {
                *o = bits(t)?;
            }
            // Zaehler zerfallen und wachsen je Rueckmeldung um hoechstens 1: sie bleiben endlich und >= 0.
            if !counts.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1e6) {
                return Err(bad);
            }
        }
        let mut wide = Vec::with_capacity(want + want * want);
        for l in lines.by_ref().take(want + want * want) {
            wide.push(
                u64::from_str_radix(l, 16)
                    .map(f64::from_bits)
                    .map_err(|_| bad.clone())?,
            );
        }
        let mut j = Vec::with_capacity(self.params.slots);
        for l in lines.by_ref().take(self.params.slots) {
            j.push(
                u32::from_str_radix(l, 16)
                    .map(f32::from_bits)
                    .map_err(|_| bad.clone())?,
            );
        }
        let whole = wide.len() == want + want * want && j.len() == self.params.slots && lines.next().is_none();
        if !whole || !wide.iter().all(|v| v.is_finite()) || !j.iter().all(|v| v.is_finite()) {
            return Err(bad);
        }
        if !self.adapters.contains_key(brain) && self.adapters.len() >= self.params.max_brains {
            return Err(OnlineError::Full);
        }
        let p = wide.split_off(want);
        let within = |sq: f64| sq.sqrt() <= self.params.max_shift * (1.0 + 1e-4);
        let fits = within(dot(&wide, &wide)) && within(j.iter().map(|v| f64::from(*v).powi(2)).sum());
        if !fits || !is_covariance(&p, want) {
            return Err(bad);
        }
        self.adapters.insert(
            brain.to_string(),
            Adapter {
                m: wide,
                p,
                j,
                updates,
                since,
                rollbacks,
                wins: counts[0],
                losses: counts[1],
                base_hits: counts[2],
            },
        );
        Ok(())
    }
}
