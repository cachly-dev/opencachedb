//! 32 Merkmale je Kandidat. Alles, was am Dokument haengt, steht schon im [`Corpus`]; zur Abfragezeit
//! laeuft nur ein linearer Durchgang ueber die Wortnummern des Pools und der Sitzungsnachbarn.

use crate::text::{for_each_word, is_question};
use std::collections::HashMap;

pub const N_FEATURES: usize = 32;

pub const FEATURES: [&str; N_FEATURES] = [
    "bm25_rel",        // Abrufpunkt / bester Abrufpunkt im Pool
    "bm25_per_idf",    // Abrufpunkt / IDF-Summe der Frage
    "bm25_rr",         // 1 / Rang im Abruf
    "cov_idf",         // IDF-gewichtete Abdeckung der Frage
    "cov_plain",       // ungewichtete Abdeckung
    "cov_prefix_idf",  // Abdeckung ueber 5-Zeichen-Praefixe
    "cov_max_idf",     // seltenstes getroffenes Wort / seltenstes Wort der Frage
    "bigram_frac",     // Anteil der Wortpaare der Frage, die benachbart vorkommen
    "span_density",    // getroffene Woerter / kuerzestes Fenster, das sie enthaelt
    "run_frac",        // laengste woertliche Folge / Fragelaenge
    "proper_cov",      // Abdeckung der Eigennamen
    "number_cov",      // Abdeckung der Zahlen
    "doc_len_log",     // ln(1 + Woerter)
    "query_len",       // Woerter der Frage
    "doc_has_number",  //
    "doc_is_question", // endet auf ?
    "role_user",       //
    "speaker_named",   // Sprecher der Einheit kommt in der Frage vor
    "prev_cov",        // Abdeckung der vorigen Einheit derselben Sitzung
    "next_cov",        // Abdeckung der naechsten Einheit
    "window_cov",      // Abdeckung von voriger + dieser + naechster zusammen
    "window_gain",     // window_cov - cov_idf
    "session_cov",     // Abdeckung ueber die ganze Sitzung
    "session_share",   // Anteil der Sitzung an den Abrufpunkten des Pools
    "session_best",    // bester Abrufpunkt der Sitzung / bester im Pool
    "pos_in_session",  // 0..1
    "pos_in_corpus",   // 0..1, Zeitachse
    "prf",             // Ueberlappung mit den besten drei Treffern (ohne sich selbst)
    "dup_of_top",      // Jaccard zum besten Treffer
    "pool_margin",     // (bester - zehnter) / bester Abrufpunkt: wie eindeutig ist die Frage
    "query_max_idf",   // seltenstes Wort der Frage, normiert
    "unseen_frac",     // Anteil der Fragewoerter, die im Korpus nie vorkommen
];

/// Merkmale, die [`Corpus::quick_features`] auslaesst.
pub const NOT_QUICK: [&str; 7] = [
    "prev_cov",
    "next_cov",
    "window_cov",
    "window_gain",
    "session_cov",
    "prf",
    "dup_of_top",
];

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Depth {
    Quick,
    Full,
    /// `Full` direkt nach `Quick`: gleicher Korpus, gleiche Frage, gleicher `Scratch`. Das prueft niemand,
    /// deshalb bleibt es im Crate; ein fremder `Scratch` traege Treffer eines anderen Mandanten herein.
    AfterQuick,
}

#[derive(Debug, Clone, Default)]
pub struct UnitMeta<'a> {
    pub session: u32,
    pub user: bool,
    /// Name des Sprechers, falls bekannt.
    pub speaker: Option<&'a str>,
}

pub(crate) struct Unit {
    /// Wortnummern in Textfolge.
    pub(crate) seq: Vec<u32>,
    /// Dieselben, sortiert und ohne Doppelte.
    pub(crate) set: Vec<u32>,
    pub(crate) session: u32,
    pub(crate) place: u32,
    pub(crate) speaker: Option<u32>,
    user: bool,
    number: bool,
    question: bool,
}

/// Vorab zerlegte Einheiten eines Mandanten, in Gespraechsfolge angelegt.
#[derive(Default)]
pub struct Corpus {
    pub(crate) units: Vec<Unit>,
    pub(crate) terms: HashMap<u64, u32>,
    pub(crate) prefixes: HashMap<u64, u32>,
    pub(crate) prefix_of: Vec<u32>,
    /// Streuwert je Wortnummer: ueberlebt einen Neuaufbau, die Nummer nicht.
    pub(crate) hash_of: Vec<u64>,
    pub(crate) df: Vec<u32>,
    df_prefix: Vec<u32>,
    pub(crate) sessions: HashMap<u32, Vec<u32>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    pub unit: u32,
    /// Punkt der Abrufschicht, >= 0. Nachbarn ohne eigenen Treffer haben 0. NaN und Negatives zaehlen als 0.
    pub base: f32,
}

/// `v` als endliche Zahl >= 0; NaN und Negatives werden 0. Die Grenze ist gross genug fuer jeden Abruf und klein genug,
/// dass Summen und Verhaeltnisse endlich bleiben. Kein `clamp`: das liesse NaN durch.
pub(crate) fn sane(v: f32) -> f32 {
    if v > 0.0 {
        v.min(1e25)
    } else {
        0.0
    }
}

impl Candidate {
    /// `base` als endliche Zahl >= 0. Eine einzige kaputte Zahl wuerde sonst den ganzen Pool entwerten.
    pub(crate) fn point(&self) -> f32 {
        sane(self.base)
    }
}

#[derive(Clone, Copy, Default)]
struct Hit {
    mask: u64,
    pmask: u64,
    bigrams: u64,
    span: u32,
    run: u32,
}

/// IDF nach Haeufigkeit. Es haengt nur von ihr und der Zahl der Einheiten ab, nicht vom Wort: die Tabelle traegt
/// nichts von einem Mandanten zum anderen und erspart einen Logarithmus je Wort.
#[derive(Debug, Clone, Default)]
pub(crate) struct IdfTable {
    units: usize,
    by_df: Vec<f32>,
}

impl IdfTable {
    pub(crate) fn get(&mut self, c: &Corpus, term: u32) -> f32 {
        let df = c.df[term as usize];
        if self.units != c.units.len() {
            self.units = c.units.len();
            self.by_df.clear();
        }
        if df as usize >= self.by_df.len() {
            self.by_df.resize(df as usize + 1, f32::NAN);
        }
        let v = &mut self.by_df[df as usize];
        if v.is_nan() {
            *v = c.idf(df);
        }
        *v
    }
}

/// Wiederverwendete Puffer; je Thread einer.
#[derive(Default)]
pub struct Scratch {
    idf: IdfTable,
    /// Wortnummer -> 1 + Platz in der Frage.
    q_of: Vec<u8>,
    qp_of: Vec<u8>,
    prf: Vec<f32>,
    hits: HashMap<u32, Hit>,
    pos: Vec<(u32, u8)>,
}

struct QTerm {
    id: Option<u32>,
    prefix: Option<u32>,
    idf: f32,
    proper: bool,
    number: bool,
}

impl Corpus {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.units.len()
    }

    pub fn is_empty(&self) -> bool {
        self.units.is_empty()
    }

    pub fn push(&mut self, text: &str, meta: UnitMeta) -> u32 {
        let id = self.units.len() as u32;
        let (mut seq, mut number) = (Vec::new(), false);
        for_each_word(text, |w| {
            number |= w.number;
            seq.push(self.intern(w.hash, w.prefix));
        });
        let mut set = seq.clone();
        set.sort_unstable();
        set.dedup();
        let mut ps: Vec<u32> = set.iter().map(|&t| self.prefix_of[t as usize]).collect();
        ps.sort_unstable();
        ps.dedup();
        set.iter().for_each(|&t| self.df[t as usize] += 1);
        ps.iter().for_each(|&p| self.df_prefix[p as usize] += 1);
        let mut speaker = None;
        if let Some(s) = meta.speaker {
            for_each_word(s, |w| {
                speaker.get_or_insert((w.hash, w.prefix));
            });
        }
        let speaker = speaker.map(|(h, p)| self.intern(h, p));
        let members = self.sessions.entry(meta.session).or_default();
        let place = members.len() as u32;
        members.push(id);
        self.units.push(Unit {
            seq,
            set,
            session: meta.session,
            place,
            speaker,
            user: meta.user,
            number,
            question: is_question(text),
        });
        id
    }

    fn intern(&mut self, hash: u64, prefix: u64) -> u32 {
        if let Some(&t) = self.terms.get(&hash) {
            return t;
        }
        let np = self.prefixes.len() as u32;
        let p = *self.prefixes.entry(prefix).or_insert(np);
        if p == np {
            self.df_prefix.push(0);
        }
        let t = self.df.len() as u32;
        self.terms.insert(hash, t);
        self.df.push(0);
        self.prefix_of.push(p);
        self.hash_of.push(hash);
        t
    }

    pub(crate) fn idf(&self, df: u32) -> f32 {
        let n = self.units.len() as f32;
        (1.0 + (n - df as f32 + 0.5) / (df as f32 + 0.5)).ln()
    }

    fn scan(&self, u: u32, s: &mut Scratch) -> Hit {
        if let Some(h) = s.hits.get(&u) {
            return *h;
        }
        let mut h = Hit::default();
        s.pos.clear();
        let (mut last, mut run) = (0u8, 0u32);
        for (i, &t) in self.units[u as usize].seq.iter().enumerate() {
            let q = s.q_of[t as usize];
            let p = s.qp_of[self.prefix_of[t as usize] as usize];
            if p > 0 {
                h.pmask |= 1 << (p - 1);
            }
            if q > 0 {
                h.mask |= 1 << (q - 1);
                s.pos.push((i as u32, q - 1));
                if last > 0 && q == last + 1 {
                    h.bigrams |= 1 << (last - 1);
                    run += 1;
                } else {
                    run = 1;
                }
                h.run = h.run.max(run);
            }
            last = q;
        }
        h.span = shortest_span(&s.pos, h.mask);
        s.hits.insert(u, h);
        h
    }

    /// Schreibt je Kandidat [`N_FEATURES`] Werte nach `out`, Reihenfolge wie `cands`.
    /// Erwartet `cands` absteigend nach `base`; Fragen mit mehr als 64 verschiedenen Woertern
    /// werden nach 64 Woertern abgeschnitten. Panik, wenn ein Kandidat nicht in diesem Korpus steht.
    pub fn features(&self, query: &str, cands: &[Candidate], s: &mut Scratch, out: &mut Vec<f32>) {
        self.fill(query, cands, s, out, Depth::Full);
    }

    /// Wie [`Corpus::features`], liest aber nur die Kandidaten selbst. Was Nachbarn, die ganze Sitzung oder
    /// andere Treffer braucht ([`NOT_QUICK`]), ist 0. Braucht ein eigenes, darauf trainiertes Modell.
    pub fn quick_features(&self, query: &str, cands: &[Candidate], s: &mut Scratch, out: &mut Vec<f32>) {
        self.fill(query, cands, s, out, Depth::Quick);
    }

    pub(crate) fn fill(&self, query: &str, cands: &[Candidate], s: &mut Scratch, out: &mut Vec<f32>, depth: Depth) {
        out.clear();
        if cands.is_empty() {
            return;
        }
        // Vor dem ersten Schreiben: ein Abbruch mittendrin liesse Reste dieses Mandanten im Puffer.
        assert!(
            cands.iter().all(|c| (c.unit as usize) < self.units.len()),
            "Kandidat steht nicht im Korpus"
        );
        s.q_of.resize(self.df.len(), 0);
        s.qp_of.resize(self.df_prefix.len(), 0);
        s.prf.resize(self.df.len(), 0.0);
        if depth != Depth::AfterQuick {
            s.hits.clear();
        }
        let full = depth != Depth::Quick;

        let mut q: Vec<QTerm> = Vec::new();
        let mut seen: Vec<u64> = Vec::new();
        for_each_word(query, |w| {
            if seen.len() == 64 || seen.contains(&w.hash) {
                return;
            }
            seen.push(w.hash);
            let id = self.terms.get(&w.hash).copied();
            let prefix = self.prefixes.get(&w.prefix).copied();
            q.push(QTerm {
                id,
                prefix,
                idf: self.idf(id.map_or(0, |t| self.df[t as usize])),
                proper: w.proper,
                number: w.number,
            });
        });
        for (i, t) in q.iter().enumerate() {
            if let Some(id) = t.id {
                s.q_of[id as usize] = i as u8 + 1;
            }
            if let Some(p) = t.prefix {
                // zwei Fragewoerter mit gleichem Praefix: das erste gewinnt
                if s.qp_of[p as usize] == 0 {
                    s.qp_of[p as usize] = i as u8 + 1;
                }
            }
        }

        // Ein Sprechername hat eine Nummer, aber df 0, wenn er in keinem Text steht: er zaehlt nicht zur Abdeckung.
        let known: u64 = bits(&q, |t| t.id.is_some_and(|i| self.df[i as usize] > 0));
        let known_p: u64 = bits(&q, |t| t.prefix.is_some());
        let proper = bits(&q, |t| t.proper) & known;
        let number = bits(&q, |t| t.number) & known;
        let sum = |m: u64| -> f32 {
            q.iter()
                .enumerate()
                .filter(|(i, _)| m >> i & 1 == 1)
                .map(|(_, t)| t.idf)
                .sum()
        };
        let max = |m: u64| -> f32 {
            let it = q.iter().enumerate().filter(|(i, _)| m >> i & 1 == 1);
            it.fold(0.0, |a, (_, t)| a.max(t.idf))
        };
        let (total, total_p, qmax) = (sum(known), sum(known_p), max(known));
        let pairs = (0..q.len().saturating_sub(1)).filter(|&i| known >> i & 3 == 3).count();

        let top = cands[0].point().max(1e-9);
        let tenth = cands.get(9).map_or(0.0, Candidate::point);
        let pool: f32 = cands.iter().map(Candidate::point).sum::<f32>().max(1e-9);
        let mut by_session: HashMap<u32, (f32, f32, u64)> = HashMap::new();
        for c in cands {
            let e = by_session.entry(self.units[c.unit as usize].session).or_default();
            e.0 += c.point();
            e.1 = e.1.max(c.point());
        }
        for (sid, e) in by_session.iter_mut().filter(|_| full) {
            for &u in &self.sessions[sid] {
                e.2 |= self.scan(u, s).mask;
            }
        }
        let lead: Vec<u32> = cands.iter().take(if full { 3 } else { 0 }).map(|c| c.unit).collect();
        for &u in &lead {
            for &t in &self.units[u as usize].set {
                s.prf[t as usize] += s.idf.get(self, t);
            }
        }

        for (rank, c) in cands.iter().enumerate() {
            let unit = &self.units[c.unit as usize];
            let h = self.scan(c.unit, s);
            let members = &self.sessions[&unit.session];
            let near = |d: i64| members.get((unit.place as i64 + d) as usize).copied().filter(|_| full);
            let prev = near(-1).map_or(0, |u| self.scan(u, s).mask);
            let next = near(1).map_or(0, |u| self.scan(u, s).mask);
            let (share, best, smask) = by_session[&unit.session];
            let own = lead.contains(&c.unit);
            let (mut prf, mut norm) = (0.0f32, 0.0f32);
            for &t in unit.set.iter().filter(|_| full) {
                let i = s.idf.get(self, t);
                prf += i * (s.prf[t as usize] - if own { i } else { 0.0 });
                norm += i * i;
            }
            let cov = ratio(sum(h.mask), total);
            let window = ratio(sum(h.mask | prev | next), total);
            let n = h.mask.count_ones() as f32;
            out.extend_from_slice(&[
                c.point() / top,
                ratio(c.point(), total),
                1.0 / (rank as f32 + 1.0),
                cov,
                ratio(n, known.count_ones() as f32),
                ratio(sum(h.pmask & known_p), total_p),
                ratio(max(h.mask), qmax),
                ratio(h.bigrams.count_ones() as f32, pairs as f32),
                ratio(n, h.span as f32),
                ratio(h.run as f32, q.len() as f32),
                ratio(sum(h.mask & proper), sum(proper)),
                ratio(sum(h.mask & number), sum(number)),
                (1.0 + unit.seq.len() as f32).ln(),
                q.len() as f32,
                unit.number as u8 as f32,
                unit.question as u8 as f32,
                unit.user as u8 as f32,
                unit.speaker.is_some_and(|t| s.q_of[t as usize] > 0) as u8 as f32,
                ratio(sum(prev), total),
                ratio(sum(next), total),
                if full { window } else { 0.0 },
                if full { window - cov } else { 0.0 },
                ratio(sum(smask), total),
                share / pool,
                best / top,
                unit.place as f32 / members.len() as f32,
                c.unit as f32 / self.units.len() as f32,
                ratio(prf, 3.0 * norm),
                if rank == 0 || !full {
                    0.0
                } else {
                    jaccard(&unit.set, &self.units[cands[0].unit as usize].set)
                },
                (top - tenth) / top,
                qmax / self.idf(0),
                1.0 - ratio(known.count_ones() as f32, q.len() as f32),
            ]);
        }

        // Puffer nur dort leeren, wo geschrieben wurde.
        for t in &q {
            if let Some(id) = t.id {
                s.q_of[id as usize] = 0;
            }
            if let Some(p) = t.prefix {
                s.qp_of[p as usize] = 0;
            }
        }
        for &u in &lead {
            for &t in &self.units[u as usize].set {
                s.prf[t as usize] = 0.0;
            }
        }
    }

    /// Frage-Abdeckung je Kandidat als Bitmaske und das IDF je Bit, fuer [`crate::cover`].
    pub fn coverage(&self, query: &str, cands: &[Candidate], s: &mut Scratch) -> (Vec<u64>, Vec<f32>) {
        let mut out = Vec::new();
        self.features(query, cands, s, &mut out);
        let mut idf = Vec::new();
        let mut seen: Vec<u64> = Vec::new();
        for_each_word(query, |w| {
            if seen.len() < 64 && !seen.contains(&w.hash) {
                seen.push(w.hash);
                let df = self.terms.get(&w.hash).map_or(0, |&t| self.df[t as usize]);
                idf.push(if df == 0 { 0.0 } else { self.idf(df) });
            }
        });
        let masks = cands
            .iter()
            .map(|c| s.hits.get(&c.unit).map_or(0, |h| h.mask))
            .collect();
        (masks, idf)
    }

    pub fn session(&self, unit: u32) -> u32 {
        self.units[unit as usize].session
    }
}

fn bits(q: &[QTerm], f: impl Fn(&QTerm) -> bool) -> u64 {
    q.iter().enumerate().fold(0, |m, (i, t)| m | (f(t) as u64) << i)
}

fn ratio(a: f32, b: f32) -> f32 {
    if b > 0.0 {
        a / b
    } else {
        0.0
    }
}

fn jaccard(a: &[u32], b: &[u32]) -> f32 {
    let (mut i, mut j, mut n) = (0, 0, 0u32);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => (i, j, n) = (i + 1, j + 1, n + 1),
        }
    }
    ratio(n as f32, (a.len() + b.len()) as f32 - n as f32)
}

/// Kuerzestes Fenster (in Woertern), das jedes getroffene Fragewort mindestens einmal enthaelt.
fn shortest_span(pos: &[(u32, u8)], mask: u64) -> u32 {
    let need = mask.count_ones();
    if need == 0 {
        return 0;
    }
    let (mut cnt, mut have, mut lo, mut best) = ([0u32; 64], 0, 0, u32::MAX);
    for &(p, q) in pos {
        cnt[q as usize] += 1;
        have += (cnt[q as usize] == 1) as u32;
        while have == need {
            let (l, lq) = pos[lo];
            best = best.min(p - l + 1);
            cnt[lq as usize] -= 1;
            have -= (cnt[lq as usize] == 0) as u32;
            lo += 1;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(name: &str) -> usize {
        FEATURES.iter().position(|f| *f == name).unwrap()
    }

    fn corpus() -> Corpus {
        let mut c = Corpus::new();
        for (t, s, sp) in [
            ("I adopted a grey cat in Berlin.", 0, "Anna"),
            ("What is the name of the cat?", 0, "Ben"),
            ("Her name is Mimi", 0, "Anna"),
            ("The weather is fine", 1, "Ben"),
        ] {
            let meta = UnitMeta {
                session: s,
                user: sp == "Anna",
                speaker: Some(sp),
            };
            c.push(t, meta);
        }
        c
    }

    fn row(q: &str, cands: &[Candidate], i: usize) -> Vec<f32> {
        let (mut s, mut o) = (Scratch::default(), Vec::new());
        corpus().features(q, cands, &mut s, &mut o);
        assert_eq!(o.len(), cands.len() * N_FEATURES);
        assert!(o.iter().all(|x| x.is_finite()));
        o[i * N_FEATURES..(i + 1) * N_FEATURES].to_vec()
    }

    const C: [Candidate; 3] = [
        Candidate { unit: 0, base: 4.0 },
        Candidate { unit: 1, base: 2.0 },
        Candidate { unit: 2, base: 0.0 },
    ];

    #[test]
    fn lexical_structure_and_neighbours() {
        let r = row("did Anna get a grey cat", &C, 0);
        assert_eq!(r[at("bm25_rel")], 1.0);
        assert_eq!(r[at("speaker_named")], 1.0);
        assert_eq!(r[at("role_user")], 1.0);
        // "a grey cat" steht woertlich da: Folge 3 von 6 Woertern, Fenster dicht
        assert_eq!(r[at("run_frac")], 0.5);
        assert_eq!(r[at("span_density")], 1.0);
        // Einheit 2 trifft selbst nichts, der Vorgaenger aber "cat"
        let n = row("did Anna get a grey cat", &C, 2);
        assert_eq!(n[at("cov_idf")], 0.0);
        assert!(n[at("prev_cov")] > 0.0 && n[at("window_gain")] > 0.0);
    }

    #[test]
    fn prefix_catches_inflection_and_scratch_is_clean() {
        let c = corpus();
        let (mut s, mut a, mut b) = (Scratch::default(), Vec::new(), Vec::new());
        c.features("adoption", &C, &mut s, &mut a);
        assert_eq!(a[at("cov_idf")], 0.0);
        assert_eq!(a[at("cov_prefix_idf")], 1.0);
        c.features("grey cat", &C, &mut s, &mut b);
        c.features("adoption", &C, &mut s, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn quick_features_are_the_full_ones_or_zero() {
        let c = corpus();
        let (mut s, mut full, mut quick, mut after) = (Scratch::default(), vec![], vec![], vec![]);
        for q in ["did Anna get a grey cat", "name of the cat 7", "", "Berlin"] {
            c.features(q, &C, &mut s, &mut full);
            c.quick_features(q, &C, &mut s, &mut quick);
            c.fill(q, &C, &mut s, &mut after, Depth::AfterQuick);
            assert_eq!(full, after, "{q}");
            for (i, (f, q)) in full.iter().zip(&quick).enumerate() {
                let skipped = NOT_QUICK.contains(&FEATURES[i % N_FEATURES]);
                assert_eq!(*q, if skipped { 0.0 } else { *f }, "{}", FEATURES[i % N_FEATURES]);
            }
        }
    }

    #[test]
    fn hostile_input_stays_finite() {
        row("", &C, 0);
        row("?!", &C, 0);
        row(&"w".repeat(10_000), &C, 0);
        row(&(0..200).map(|i| format!("w{i} ")).collect::<String>(), &C, 0);
    }

    #[test]
    fn span() {
        let p = [(0, 0), (5, 1), (6, 0), (9, 1)];
        assert_eq!(shortest_span(&p, 0b11), 2);
        assert_eq!(shortest_span(&[], 0), 0);
    }
}
