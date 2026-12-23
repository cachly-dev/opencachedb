//! Signale aus `cortex-ben` als zusaetzliche Merkmale neben den 32 aus [`crate::features`].
//!
//! Uebernommen ist, was die Messung in `cortex-ben/README.md` trug: Belegauswahl als Menge (4b),
//! Belegpfade (2) und der Lévy-Ordnungskern (4a). Kegel und Sliced Wasserstein sind dort
//! zurueckgestellt bzw. verworfen und fehlen hier absichtlich.
//!
//! * Block 1 rechnet nur auf Woertern, ohne Modell.
//! * Block 2 braucht Vektoren eines kleinen Bi-Encoders, fuer Dokumente beim Schreiben kodiert.
//! * Block 3 ([`Corpus::dialog`]): drei Gespraechssignale, ebenfalls nur auf Woertern und Metadaten.
//!   Eigener Block mit eigener Zahl ([`N_DIALOG`]): `N_FUSION`, `N_DENSE` und alle bisherigen Werte bleiben
//!   unveraendert, wer ihn nicht aufruft, merkt nichts.

use crate::features::{Candidate, Corpus, IdfTable};
use crate::text::for_each_word;
use cortex_ben::levy::Similarity;
use cortex_ben::path::{Edge, Interval, TypedGraph};
use cortex_ben::pursuit::Evidence;
use cortex_ben::{dot, Invalid};

/// Merkmale ohne Modell.
pub const N_FUSION: usize = 5;
/// Merkmale aus Vektoren.
pub const N_DENSE: usize = 10;

pub const FUSION: [&str; N_FUSION + N_DENSE] = [
    "levy_word",         // Ordnung der getroffenen Fragewoerter, -1..1
    "levy_word_mass",    // gleichlaeufige Wortpaare / alle Wortpaare der Frage
    "pursuit_word_rr",   // 1 / Platz in der Belegauswahl, 0 = nicht gewaehlt
    "pursuit_word_gain", // Zugewinn / erster Zugewinn
    "path_word",         // beste Kette von einem anderen starken Treffer hierher
    "cos",               // Kosinus der CLS-Vektoren
    "cos_rel",           // derselbe, auf 0..1 im Pool
    "cos_rr",            // 1 / Rang nach Kosinus
    "maxsim",            // mittleres bestes Dokumenttoken je Fragetoken
    "maxsim_rel",        // dasselbe, auf 0..1 im Pool
    "levy_ctx",          // Ordnung auf Kontextvektoren
    "pursuit_ctx_rr",
    "pursuit_ctx_gain",
    "path_ctx", // Kette ueber aehnliche Dokumente
    "cos_bm25", // Produkt aus cos_rel und Abrufpunkt: beide einig
];

/// Gespraechssignale.
pub const N_DIALOG: usize = 3;

pub const DIALOG: [&str; N_DIALOG] = [
    "session_decay",  // exp(-Abstand der Sitzungen / tau): 1 in der Sitzung der Frage, dann abnehmend
    "speaker_match",  // 1 = gleicher Sprecher wie der gesuchte, 0 = anderer, 0,5 = unbekannt
    "entity_overlap", // IDF-Anteil der Eigennamen der Frage, die Einheit, Sprecher oder Nachbarzug nennen
];

/// Vektoren eines Textes, auf Laenge 1. `tokens` zeilenweise, i8 mit Faktor 127.
#[derive(Debug, Clone, Copy)]
pub struct Dense<'a> {
    pub cls: &'a [f32],
    pub tokens: &'a [i8],
}

/// Fragewoerter ueber dieser Zahl sieht der Wort-Block nicht.
const Q_WORDS: usize = 32;
/// So viele Stellen eines Textes, an denen ein Fragewort steht, sieht der Wort-Block. Ohne Grenze belegt ein einziger
/// Text aus lauter Wiederholungen beliebig viel Speicher.
const HITS: usize = 4096;
/// So viele Treffer duerfen eine Kette beginnen.
const SEEDS: usize = 10;
/// So viele Plaetze vergibt die Belegauswahl.
const PICKS: usize = 10;
/// Wert eines Treffers, der nur im Praefix stimmt.
const PREFIX_HIT: f32 = 0.6;
/// Unter dieser Aehnlichkeit gilt ein Tokenpaar als Grundrauschen.
const FLOOR: f32 = 0.5;
/// Vertrauen in "steht daneben" gegenueber "sagt dasselbe".
const NEXT_TO: f32 = 0.5;

/// Woran sich die Gespraechssignale ausrichten. Alles ist freiwillig: `Dialog::default()` nimmt die
/// Sitzung und den Sprecher aus der Frage und dem besten Kandidaten.
#[derive(Debug, Clone, Copy)]
pub struct Dialog<'a> {
    /// Sitzung, in der die Frage gestellt wird. Ohne Angabe: Sitzung des besten Kandidaten.
    pub session: Option<u32>,
    /// Name des Sprechers, dessen Beitrag gesucht wird. Ohne Angabe: ein Sprecher, den die Frage nennt,
    /// sonst der des besten Kandidaten mit bekanntem Sprecher.
    pub speaker: Option<&'a str>,
    /// Abstand in Sitzungen, nach dem das Signal auf 1/e faellt. Bei 0 zaehlt nur dieselbe Sitzung.
    pub tau: f32,
}

impl Default for Dialog<'_> {
    fn default() -> Self {
        Self {
            session: None,
            speaker: None,
            tau: 3.0,
        }
    }
}

/// Gewicht eines Eigennamens, den nur der Nachbarzug der Einheit nennt (Antwort auf "sie", "dort").
const NEIGHBOUR: f32 = 0.5;

/// Wiederverwendbare Puffer, je Thread einer.
#[derive(Default)]
pub struct FusionScratch {
    sim: Similarity,
    q: Vec<f32>,
    d: Vec<f32>,
    idf: IdfTable,
    hits: Vec<(usize, f32)>,
    /// Praefixnummer -> kommt in der Frage vor. Nach jedem Aufruf wieder leer.
    asked: Vec<bool>,
    /// Wortnummer -> IDF² im gerade betrachteten Ausgangstext. Nach jedem Aufruf wieder leer.
    mark: Vec<f32>,
}

pub(crate) fn spread(v: &[f32]) -> Vec<f32> {
    let (lo, hi) = v.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
    v.iter()
        .map(|x| if hi > lo { (x - lo) / (hi - lo) } else { 0.5 })
        .collect()
}

/// 1 / Platz und anteiliger Zugewinn je Kandidat.
fn pursue(support: &[f32], weights: &[f32], origins: &[u32], prior: &[f32]) -> Result<Vec<[f32; 2]>, Invalid> {
    let mut out = vec![[0.0; 2]; origins.len()];
    let s = Evidence {
        support,
        weights,
        origins,
        prior,
    }
    .select(PICKS)?;
    let first = s.gains.first().copied().unwrap_or(0.0).max(1e-9);
    for (r, (&i, g)) in s.picks.iter().zip(&s.gains).enumerate() {
        out[i] = [1.0 / (r as f32 + 1.0), g / first];
    }
    Ok(out)
}

/// Staerke der besten Kette (ein oder zwei Schritte) von einem der Startknoten zu jedem Kandidaten.
fn chains(strength: &[f32], mut link: impl FnMut(usize, usize) -> f32) -> Result<Vec<f32>, Invalid> {
    let n = strength.len();
    let mut by: Vec<usize> = (0..n).collect();
    by.sort_by(|&a, &b| strength[b].total_cmp(&strength[a]).then(a.cmp(&b)));
    by.truncate(SEEDS);
    let mut edges = Vec::new();
    for &a in &by {
        for b in (0..n).filter(|&b| b != a) {
            let w = link(a, b).min(1.0);
            if w > 0.05 {
                edges.push(Edge {
                    from: a as u32,
                    to: b as u32,
                    rel: 0,
                    weight: w.ln(),
                    valid: Interval::ALWAYS,
                });
            }
        }
    }
    let graph = TypedGraph::new(n, edges)?;
    let starts: Vec<(u32, f32)> = by
        .iter()
        .filter(|&&i| strength[i] > 0.0)
        .map(|&i| (i as u32, strength[i].min(1.0).ln()))
        .collect();
    let mut out = vec![0.0f32; n];
    for pattern in [&[1u64][..], &[1, 1]] {
        for h in graph.search(&starts, pattern, Interval::ALWAYS, 1)?.hits {
            // Eine Kette, die zu ihrem Anfang zurueckkehrt, belegt nichts.
            let start = graph.edge(h.edges[0]).from;
            if start != h.node {
                out[h.node as usize] = out[h.node as usize].max(h.score.exp());
            }
        }
    }
    Ok(out)
}

impl Corpus {
    /// Block 1: [`N_FUSION`] Werte je Kandidat. Reihenfolge wie `cands`, die absteigend nach `base` stehen.
    pub fn fusion(&self, query: &str, cands: &[Candidate], s: &mut FusionScratch) -> Result<Vec<f32>, Invalid> {
        if cands.is_empty() {
            return Ok(Vec::new());
        }
        let mut q: Vec<(Option<u32>, Option<u32>)> = Vec::new();
        for_each_word(query, |w| {
            let t = (self.terms.get(&w.hash).copied(), self.prefixes.get(&w.prefix).copied());
            if q.len() < Q_WORDS && t.1.is_some() && !q.contains(&t) {
                q.push(t);
            }
        });
        let (n, m) = (cands.len(), q.len());
        let top = cands[0].point().max(1e-9);
        let prior: Vec<f32> = cands.iter().map(|c| (c.point() / top).clamp(0.0, 1.0)).collect();
        let mut out = vec![0.0; n * N_FUSION];
        if m > 0 {
            let pairs = (m * (m - 1) / 2).max(1) as f32;
            let mut support = vec![0.0f32; n * m];
            s.asked.resize(self.prefixes.len().max(s.asked.len()), false);
            q.iter().filter_map(|w| w.1).for_each(|p| s.asked[p as usize] = true);
            for (c, k) in cands.iter().enumerate() {
                s.hits.clear();
                for &t in &self.units[k.unit as usize].seq {
                    let p = self.prefix_of[t as usize];
                    // Dasselbe Wort hat dasselbe Praefix: ohne Praefixtreffer gibt es auch keinen genauen.
                    if !s.asked[p as usize] {
                        continue;
                    }
                    let hit = q.iter().position(|w| w.0 == Some(t)).map(|i| (i, 1.0));
                    let hit = hit.or_else(|| q.iter().position(|w| w.1 == Some(p)).map(|i| (i, PREFIX_HIT)));
                    if hit.is_some() {
                        if s.hits.len() == HITS {
                            break;
                        }
                        s.hits.extend(hit);
                    }
                }
                if s.hits.is_empty() {
                    continue;
                }
                s.sim.fill_hits(m, &s.hits)?;
                s.sim.row_max().enumerate().for_each(|(i, v)| support[c * m + i] = v);
                let o = s.sim.order(0, s.hits.len());
                out[c * N_FUSION] = o.ratio();
                out[c * N_FUSION + 1] = (o.concordant / pairs).min(1.0);
            }
            q.iter().filter_map(|w| w.1).for_each(|p| s.asked[p as usize] = false);
            // Praefixtreffer unbekannter Woerter bekommen das IDF eines nie gesehenen Wortes.
            let idf: Vec<f32> = q
                .iter()
                .map(|w| self.idf(w.0.map_or(0, |t| self.df[t as usize])))
                .collect();
            let sum = idf.iter().sum::<f32>().max(1e-9);
            let w: Vec<f32> = idf.iter().map(|v| v / sum).collect();
            let origins: Vec<u32> = cands.iter().map(|c| self.units[c.unit as usize].session).collect();
            for (c, v) in pursue(&support, &w, &origins, &prior)?.into_iter().enumerate() {
                out[c * N_FUSION + 2..c * N_FUSION + 4].copy_from_slice(&v);
            }
        }
        let norm: Vec<f32> = cands
            .iter()
            .map(|c| {
                let set = &self.units[c.unit as usize].set;
                set.iter().map(|&t| s.idf.get(self, t).powi(2)).sum::<f32>()
            })
            .collect();
        s.mark.resize(self.df.len().max(s.mark.len()), 0.0);
        let (mark, idf) = (&mut s.mark, &mut s.idf);
        // `chains` fragt alle `b` zu einem `a` nacheinander: `a` steht dann als Tabelle bereit.
        let mut from = None;
        let set = |i: usize| self.units[cands[i].unit as usize].set.iter().map(|&t| t as usize);
        let link = |a: usize, b: usize| {
            if from != Some(a) {
                from.into_iter().flat_map(set).for_each(|t| mark[t] = 0.0);
                set(a).for_each(|t| mark[t] = idf.get(self, t as u32).powi(2));
                from = Some(a);
            }
            let (x, y) = (&self.units[cands[a].unit as usize], &self.units[cands[b].unit as usize]);
            let near = x.session == y.session && x.place.abs_diff(y.place) == 1;
            let both: f32 = set(b).map(|t| mark[t]).sum();
            let same = both / (norm[a] * norm[b]).sqrt().max(1e-9);
            same.max(if near { NEXT_TO } else { 0.0 })
        };
        let chain = chains(&prior, link);
        from.into_iter().flat_map(set).for_each(|t| mark[t] = 0.0);
        for (c, v) in chain?.into_iter().enumerate() {
            out[c * N_FUSION + 4] = v;
        }
        Ok(out)
    }

    /// Block 3: [`N_DIALOG`] Werte je Kandidat, alle in 0..1. Reihenfolge wie `cands`; keine Voraussetzung an
    /// ihre Ordnung ausser: der erste Kandidat ist der beste (er ist der Ersatz fuer fehlende Angaben in `ctx`).
    ///
    /// Rechnet nur auf Zahlen und Sortiertem, ohne Modell: Groessenordnung wenige Mikrosekunden je Pool.
    pub fn dialog(&self, query: &str, cands: &[Candidate], ctx: &Dialog) -> Vec<f32> {
        let mut out = vec![0.0; cands.len() * N_DIALOG];
        let Some(best) = cands.first() else { return out };
        // Eigennamen der Frage, die der Korpus kennt, mit ihrem IDF. Alle Frageworter fuer die Sprechersuche.
        let (mut names, mut asked): (Vec<(u32, f32)>, Vec<u32>) = (Vec::new(), Vec::new());
        for_each_word(query, |w| {
            let Some(&t) = self.terms.get(&w.hash) else { return };
            if asked.len() < 64 && !asked.contains(&t) {
                asked.push(t);
            }
            if w.proper && names.len() < 16 && !names.iter().any(|n| n.0 == t) {
                names.push((t, self.idf(self.df[t as usize])));
            }
        });
        let total: f32 = names.iter().map(|n| n.1).sum();
        let speaker_of = |c: &Candidate| self.units[c.unit as usize].speaker;
        let wanted: Option<u32> = match ctx.speaker {
            Some(name) => {
                let mut id = None;
                for_each_word(name, |w| {
                    if id.is_none() {
                        id = self.terms.get(&w.hash).copied();
                    }
                });
                id
            }
            None => cands
                .iter()
                .filter_map(speaker_of)
                .find(|s| asked.contains(s))
                .or_else(|| cands.iter().find_map(speaker_of)),
        };
        let anchor = ctx.session.unwrap_or(self.units[best.unit as usize].session);
        for (i, c) in cands.iter().enumerate() {
            let unit = &self.units[c.unit as usize];
            let gap = unit.session.abs_diff(anchor) as f32;
            let decay = if gap == 0.0 {
                1.0
            } else if ctx.tau > 0.0 {
                (-gap / ctx.tau).exp()
            } else {
                0.0
            };
            let speaker = match (wanted, unit.speaker) {
                (Some(a), Some(b)) => f32::from(a == b),
                _ => 0.5,
            };
            let entity = if total > 0.0 {
                let around = self.sessions.get(&unit.session).map(|m| {
                    let at = unit.place as usize;
                    [at.checked_sub(1), at.checked_add(1)]
                        .map(|k| k.and_then(|k| m.get(k)).map(|&u| &self.units[u as usize]))
                });
                let named = |e: u32, u: &crate::features::Unit| u.speaker == Some(e) || u.set.binary_search(&e).is_ok();
                let got: f32 = names
                    .iter()
                    .map(|&(e, idf)| {
                        if named(e, unit) {
                            idf
                        } else if around.is_some_and(|n| n.iter().flatten().any(|u| named(e, u))) {
                            idf * NEIGHBOUR
                        } else {
                            0.0
                        }
                    })
                    .sum();
                (got / total).min(1.0)
            } else {
                0.0
            };
            out[i * N_DIALOG..(i + 1) * N_DIALOG].copy_from_slice(&[decay, speaker, entity]);
        }
        out
    }
}

/// Der Teil von Block 2, der nur einen Vektor je Text braucht: `cos`, `cos_rel`, `cos_rr`, `path_ctx`, `cos_bm25`.
pub const N_COSINE: usize = 5;

/// [`N_COSINE`] Werte je Kandidat aus Vektoren der Laenge 1, bitgleich mit denselben Spalten von [`dense`].
pub fn cosine(q: &[f32], docs: &[&[f32]], cands: &[Candidate]) -> Result<Vec<f32>, Invalid> {
    let n = docs.len();
    if n != cands.len() || q.is_empty() || docs.iter().any(|d| d.len() != q.len()) {
        return Err(Invalid("Vektoren passen nicht zu den Kandidaten"));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let cos: Vec<f32> = docs.iter().map(|d| dot(q, d)).collect();
    if !cos.iter().all(|v| v.is_finite()) {
        return Err(Invalid("Vektor ist nicht endlich"));
    }
    let cos_rel = spread(&cos);
    let mut by: Vec<usize> = (0..n).collect();
    by.sort_by(|&a, &b| cos[b].total_cmp(&cos[a]).then(a.cmp(&b)));
    let mut rr = vec![0.0; n];
    by.iter().enumerate().for_each(|(r, &i)| rr[i] = 1.0 / (r as f32 + 1.0));
    let chain = chains(&cos_rel, |a, b| 2.0 * dot(docs[a], docs[b]) - 1.0)?;
    let top = cands[0].point().max(1e-9);
    let row = |c: usize| [cos[c], cos_rel[c], rr[c], chain[c], cos_rel[c] * cands[c].point() / top];
    Ok((0..n).flat_map(row).collect())
}

/// Block 2: [`N_DENSE`] Werte je Kandidat. `docs` in der Reihenfolge von `cands`, `dim` ist die Breite der Token.
pub fn dense(
    q: Dense,
    docs: &[Dense],
    cands: &[Candidate],
    dim: usize,
    s: &mut FusionScratch,
) -> Result<Vec<f32>, Invalid> {
    let n = docs.len();
    let bad = |why| Err(Invalid(why));
    if n != cands.len() || dim == 0 || q.tokens.is_empty() || !q.tokens.len().is_multiple_of(dim) {
        return bad("Vektoren passen nicht zu den Kandidaten");
    }
    if docs
        .iter()
        .any(|d| d.cls.len() != q.cls.len() || !d.tokens.len().is_multiple_of(dim))
    {
        return bad("Dokumentvektor hat die falsche Breite");
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let widen = |t: &[i8], out: &mut Vec<f32>| {
        out.clear();
        out.extend(t.iter().map(|&v| v as f32 / 127.0));
    };
    widen(q.tokens, &mut s.q);
    let m = q.tokens.len() / dim;
    let cls: Vec<&[f32]> = docs.iter().map(|d| d.cls).collect();
    let near = cosine(q.cls, &cls, cands)?;
    let near = near.as_chunks::<N_COSINE>().0;
    let cos_rel: Vec<f32> = near.iter().map(|v| v[1]).collect();
    let (mut maxsim, mut levy, mut support) = (vec![0.0; n], vec![0.0; n], vec![0.0; n * m]);
    for (c, d) in docs.iter().enumerate().filter(|(_, d)| !d.tokens.is_empty()) {
        widen(d.tokens, &mut s.d);
        s.sim.fill(&s.q, &s.d, dim)?;
        maxsim[c] = s.sim.row_max().sum::<f32>() / m as f32;
        s.sim.sharpen(FLOOR);
        s.sim
            .row_max()
            .enumerate()
            .for_each(|(i, v)| support[c * m + i] = v.clamp(0.0, 1.0));
        levy[c] = s.sim.order(0, s.d.len() / dim).ratio();
    }
    let maxsim_rel = spread(&maxsim);
    let own: Vec<u32> = (0..n as u32).collect();
    let picks = pursue(&support, &vec![1.0 / m as f32; m], &own, &cos_rel)?;
    let mut out = Vec::with_capacity(n * N_DENSE);
    for (c, &[cos, cos_rel, rr, chain, both]) in near.iter().enumerate() {
        out.extend_from_slice(&[
            cos,
            cos_rel,
            rr,
            maxsim[c],
            maxsim_rel[c],
            levy[c],
            picks[c][0],
            picks[c][1],
            chain,
            both,
        ]);
    }
    Ok(out)
}
