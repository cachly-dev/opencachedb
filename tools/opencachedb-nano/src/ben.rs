//! Ben Nano: reranks up to 20 candidates without a neural model and learns from feedback, after `cortex-ltr::online`.
//!
//! ```text
//! s(q, d) = s0(z) + reach · tanh((m·[z, s0(z)] + Σ J[h(t,u)]·e(t,u)) / reach)
//!           fixed            learned: features       learned: word pairs
//! ```
//!
//! `m` is a Bayesian logistic regression on pairs (helped, did not help) with full covariance `P`; `J` learns that the
//! query says `t` where the right text says `u`. The guard of `cortex-ltr` stays: capped push and step, limited reach
//! that grows only while the learned part wins its disputes with the fixed one, and a rollback when it keeps losing.
//!
//! Differences to `cortex-ltr`: 16 features instead of 32, `f32` instead of `f64`, one brain per [`Ben`], no drift, no
//! entry guard. The step of `J` is limited by an upper bound instead of its exact length, which saves a 16 KB copy.
//! **The fixed weights are set by hand, not trained**; no ranking quality has been measured for them.

use crate::sketch::{Probe, Sketch};
use crate::text::{for_each_word, is_question, Word};
use libm::{expf, logf, sqrtf, tanhf};

pub const MAX_CANDIDATES: usize = 20;
pub const N_FEATURES: usize = 16;
const N: usize = N_FEATURES + 1;

/// Name and fixed weight. The first 13 mean the same as in `cortex-ltr`.
pub const FEATURES: [(&str, f32); N_FEATURES] = [
    ("bm25_rel", 1.5),
    ("bm25_rr", 0.5),
    ("cov_idf", 2.0),
    ("cov_plain", 0.5),
    ("cov_prefix_idf", 1.0),
    ("cov_max_idf", 0.8),
    ("bigram_frac", 0.6),
    ("span_density", 0.4),
    ("run_frac", 0.6),
    ("proper_cov", 0.4),
    ("number_cov", 0.6),
    ("doc_len_log", 0.0), // ln(1 + words) / 5
    ("doc_is_question", -0.5),
    ("recency", 0.2),    // given by the caller, 0 to 1
    ("rabitq_cos", 1.0), // estimated cosine of the sketches
    ("rabitq_rel", 0.5), // the same, relative to the best in the pool
];

const DF: usize = 2048;
const J_BITS: u32 = 12;
const J: usize = 1 << J_BITS;
/// Query words that are looked at. The rest is ignored.
const Q_MAX: usize = 32;
/// Words of a document that are looked at.
const D_MAX: usize = 64;
/// Rarest words that form word pairs.
const Q_TOP: usize = 8;
const D_TOP: usize = 24;

// Values of `OnlineParams::default()` and `Guard::default()`.
const TAU: f32 = 0.2;
const WEIGHT: f32 = 3.0;
const MAX_SHIFT: f32 = 8.0;
const HUBER: f32 = 0.8;
const MAX_STEP: f32 = 1.0;
const RATE: f32 = 0.03;
const WARMUP: u32 = 30;
const MIN_LOGIT: f32 = 1.0;
const MAX_LOGIT: f32 = 4.0;
const NET_FULL: f32 = 4.0;
const SHARE_MIN: f32 = 0.6;
const SHARE_FULL: f32 = 0.8;
const ROLLBACK_NET: f32 = 3.0;
const CONFLICT_ALARM: f32 = 0.3;
const CONFLICT_PANIC: f32 = 0.45;

#[derive(Debug, Clone, Copy)]
pub struct Candidate<'a> {
    pub text: &'a str,
    /// Score of the retrieval, >= 0.
    pub base: f32,
    /// 0 = oldest, 1 = newest.
    pub recency: f32,
    pub sketch: Sketch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenError {
    /// More than 20 candidates, or a number that is not finite.
    Invalid,
    /// Feedback needs at least one candidate that helped and one that did not, all from the pool.
    Feedback,
}

/// What a feedback did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Update {
    /// Mean probability the model gave the pairs before learning.
    pub confidence: f32,
    /// Trust in the learned part, 0 to 1.
    pub trust: f32,
    /// The guard threw the learned part away.
    pub rolled_back: bool,
}

type Pair = (u32, f32);

/// One query with its candidates, filled by [`Ben::rerank`] and read by [`Ben::update`].
#[repr(C)]
pub struct Pool {
    len: u32,
    /// Features and, last, the fixed score.
    z: [[f32; N]; MAX_CANDIDATES],
    score: [f32; MAX_CANDIDATES],
    /// Rarest words of the query and of each candidate, each list with length 1. Unused places have weight 0.
    q: [Pair; Q_TOP],
    d: [[Pair; D_TOP]; MAX_CANDIDATES],
    order: [u8; MAX_CANDIDATES],
}

impl Pool {
    pub const fn new() -> Self {
        Self {
            len: 0,
            z: [[0.0; N]; MAX_CANDIDATES],
            score: [0.0; MAX_CANDIDATES],
            q: [(0, 0.0); Q_TOP],
            d: [[(0, 0.0); D_TOP]; MAX_CANDIDATES],
            order: [0; MAX_CANDIDATES],
        }
    }

    /// Positions of the candidates, best first.
    pub fn order(&self) -> &[u8] {
        &self.order[..self.len as usize]
    }

    /// Scores in the order the candidates were given.
    pub fn scores(&self) -> &[f32] {
        &self.score[..self.len as usize]
    }

    /// Features of a candidate, in the order of [`FEATURES`].
    pub fn features(&self, i: usize) -> &[f32] {
        &self.z[..self.len as usize][i][..N_FEATURES]
    }

    /// Word pairs of a candidate: place in `J` and weight.
    fn cells(&self, i: usize) -> impl Iterator<Item = (usize, f32)> + '_ {
        let used = |p: &&Pair| p.1 > 0.0;
        self.q.iter().take_while(used).flat_map(move |&(t, a)| {
            self.d[i].iter().take_while(used).map(move |&(u, b)| {
                let h = (t.rotate_left(17) ^ u).wrapping_mul(0x9e37_79b9);
                // The sign makes collisions cancel out on average.
                let v = if h >> (31 - J_BITS) & 1 == 0 { a * b } else { -a * b };
                ((h >> (32 - J_BITS)) as usize, v)
            })
        })
    }
}

impl Default for Pool {
    fn default() -> Self {
        Self::new()
    }
}

/// The learned state and the word statistics.
#[repr(C)]
pub struct Ben {
    /// Texts per word hash; collisions make a word look more frequent.
    df: [u16; DF],
    docs: u32,
    m: [f32; N],
    /// Covariance minus the prior `TAU² · I`: this way the empty state is all zeros.
    p: [[f32; N]; N],
    j: [f32; J],
    /// Squared length of `j`, kept up to date to save 4096 additions per feedback.
    j_sq: f32,
    updates: u32,
    /// Feedbacks since the start or the last rollback.
    since: u32,
    rollbacks: u32,
    wins: f32,
    losses: f32,
    base_hits: f32,
}

#[derive(Clone, Copy, Default)]
struct Term {
    word: Word,
    idf: f32,
    known: bool,
}

/// Collects up to `M` items and ignores the rest.
struct List<T, const M: usize> {
    a: [T; M],
    n: usize,
}

impl<T: Copy + Default, const M: usize> List<T, M> {
    fn new() -> Self {
        Self {
            a: [T::default(); M],
            n: 0,
        }
    }
    fn push(&mut self, t: T) {
        if let Some(p) = self.a.get_mut(self.n) {
            *p = t;
            self.n += 1;
        }
    }
    fn get(&self) -> &[T] {
        &self.a[..self.n]
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn ratio(a: f32, b: f32) -> f32 {
    if b > 0.0 {
        a / b
    } else {
        0.0
    }
}

/// Keeps the `out.len()` rarest words, scaled to length 1.
fn rarest(words: &mut [Pair], out: &mut [Pair]) {
    words.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let n = words.len().min(out.len());
    let len = sqrtf(words[..n].iter().map(|w| w.1 * w.1).sum());
    out.fill((0, 0.0));
    for (o, w) in out.iter_mut().zip(&words[..n]) {
        *o = (w.0, ratio(w.1, len));
    }
}

impl Ben {
    pub const fn new() -> Self {
        Self {
            df: [0; DF],
            docs: 0,
            m: [0.0; N],
            p: [[0.0; N]; N],
            j: [0.0; J],
            j_sq: 0.0,
            updates: 0,
            since: 0,
            rollbacks: 0,
            wins: 0.0,
            losses: 0.0,
            base_hits: 0.0,
        }
    }

    /// Forgets everything, in place.
    pub fn clear(&mut self) {
        self.df.fill(0);
        self.docs = 0;
        self.forget();
        (self.updates, self.rollbacks) = (0, 0);
    }

    /// Back to the fixed weights. The counters stay.
    fn forget(&mut self) {
        self.m.fill(0.0);
        self.p.iter_mut().for_each(|r| r.fill(0.0));
        self.j.fill(0.0);
        (self.j_sq, self.since) = (0.0, 0);
        (self.wins, self.losses, self.base_hits) = (0.0, 0.0, 0.0);
    }

    /// Counts the words of a stored text. Rare words weigh more later.
    ///
    /// Before a counter could overflow, all of them are halved. If only the full ones stopped, the most frequent words
    /// would look rarer with every further text.
    pub fn observe(&mut self, text: &str) {
        if self.docs >= u32::from(u16::MAX) {
            self.df.iter_mut().for_each(|c| *c = c.div_ceil(2));
            self.docs = self.docs.div_ceil(2);
        }
        let mut seen = List::<u32, D_MAX>::new();
        for_each_word(text, |w| {
            if !seen.get().contains(&w.hash) {
                seen.push(w.hash);
            }
        });
        for h in seen.get() {
            let c = &mut self.df[*h as usize % DF];
            *c = c.saturating_add(1);
        }
        self.docs = self.docs.saturating_add(1);
    }

    pub fn updates(&self) -> u32 {
        self.updates
    }

    pub fn rollbacks(&self) -> u32 {
        self.rollbacks
    }

    fn df(&self, hash: u32) -> u32 {
        u32::from(self.df[hash as usize % DF]).min(self.docs)
    }

    fn idf(&self, df: u32) -> f32 {
        logf(1.0 + ((self.docs - df) as f32 + 0.5) / (df as f32 + 0.5))
    }

    /// Orders the candidates, which come sorted by descending `base`. Returns their positions, best first.
    pub fn rerank<'p>(&self, query: &str, cands: &[Candidate<'_>], pool: &'p mut Pool) -> Result<&'p [u8], BenError> {
        pool.len = 0;
        let sane = |c: &Candidate<'_>| c.base.is_finite() && c.base >= 0.0 && (0.0..=1.0).contains(&c.recency);
        if cands.len() > MAX_CANDIDATES || !cands.iter().all(sane) {
            return Err(BenError::Invalid);
        }
        // `seq`: place of every query word in `terms`.
        let (mut seq, mut terms) = (List::<u8, Q_MAX>::new(), List::<Term, Q_MAX>::new());
        for_each_word(query, |word| {
            let at = terms.get().iter().position(|t| t.word.hash == word.hash);
            if at.is_none() {
                let df = self.df(word.hash);
                terms.push(Term {
                    word,
                    idf: self.idf(df),
                    known: df > 0,
                });
            }
            if let Some(at) = at.or_else(|| terms.n.checked_sub(1)) {
                seq.push(at as u8);
            }
        });
        let (seq, terms) = (seq.get(), terms.get());
        let mut words = List::<Pair, Q_MAX>::new();
        terms.iter().for_each(|t| words.push((t.word.hash, t.idf)));
        rarest(&mut words.a[..words.n], &mut pool.q);

        let probe = Probe::new(query);
        let top = cands.iter().map(|c| c.base).fold(0.0, f32::max);
        let mut best_cos = 0.0f32;
        for (i, c) in cands.iter().enumerate() {
            let z = &mut pool.z[i];
            self.lexical(seq, terms, c.text, z, &mut pool.d[i]);
            z[0] = ratio(c.base, top);
            z[1] = 1.0 / (i as f32 + 1.0);
            z[13] = c.recency;
            z[14] = probe.cosine(&c.sketch).max(0.0);
            best_cos = best_cos.max(z[14]);
        }
        let reach = self.reach();
        for i in 0..cands.len() {
            let z = &mut pool.z[i];
            z[15] = ratio(z[14], best_cos);
            z[N_FEATURES] = z.iter().zip(&FEATURES).map(|(x, f)| x * f.1).sum();
            let z = &pool.z[i];
            let shift = if self.since == 0 { 0.0 } else { self.shift(pool, i) };
            pool.score[i] = z[N_FEATURES] + reach * tanhf(shift / reach);
            pool.order[i] = i as u8;
        }
        pool.len = cands.len() as u32;
        let score = &pool.score;
        pool.order[..cands.len()].sort_unstable_by(|a, b| {
            let by_score = score[*b as usize].total_cmp(&score[*a as usize]);
            by_score.then(a.cmp(b))
        });
        Ok(pool.order())
    }

    /// Fills the features that come from the words of the text, and its rarest words.
    fn lexical(&self, seq: &[u8], terms: &[Term], text: &str, z: &mut [f32; N], rare: &mut [Pair; D_TOP]) {
        const NONE: u8 = u8::MAX;
        let mut words = List::<Pair, D_MAX>::new();
        // Place in `terms` of every word of the text.
        let mut hits = List::<u8, D_MAX>::new();
        let (mut mask, mut prefixes) = (0u32, 0u32);
        for_each_word(text, |w| {
            let mut hit = NONE;
            for (k, t) in terms.iter().enumerate() {
                if t.word.hash == w.hash {
                    hit = k as u8;
                }
                if t.word.prefix == w.prefix {
                    prefixes |= 1 << k;
                }
            }
            if hits.n < D_MAX {
                hits.push(hit);
                if hit != NONE {
                    mask |= 1 << hit;
                }
                if !words.get().iter().any(|p| p.0 == w.hash) {
                    words.push((w.hash, self.idf(self.df(w.hash))));
                }
            }
        });
        let hits = hits.get();
        rarest(&mut words.a[..words.n], rare);

        let sum = |mask: u32, of: &dyn Fn(&Term) -> bool| -> f32 {
            let part = terms.iter().enumerate();
            part.filter(|(k, t)| mask >> k & 1 == 1 && of(t))
                .map(|(_, t)| t.idf)
                .sum()
        };
        let rarest_hit = |mask: u32| {
            let part = terms.iter().enumerate().filter(|(k, _)| mask >> k & 1 == 1);
            part.map(|(_, t)| t.idf).fold(0.0, f32::max)
        };
        let all = |_: &Term| true;
        let matched = mask.count_ones() as f32;
        let known = terms.iter().filter(|t| t.known).count() as f32;
        let total = sum(!0, &all);

        // Longest run of words that also stands in the query, and pairs of neighbours.
        let (mut run, mut pairs) = (0, 0u32);
        for i in 0..hits.len() {
            for j in 0..seq.len() {
                let same = hits[i..].iter().zip(&seq[j..]).take_while(|(a, b)| a == b).count();
                run = run.max(same);
                if same >= 2 {
                    pairs |= 1 << j;
                }
            }
        }
        z[2] = ratio(sum(mask, &all), total);
        z[3] = ratio(matched, known).min(1.0);
        z[4] = ratio(sum(prefixes, &all), total);
        z[5] = ratio(rarest_hit(mask), rarest_hit(!0));
        z[6] = ratio(pairs.count_ones() as f32, seq.len().saturating_sub(1) as f32);
        z[7] = ratio(matched, shortest_span(hits, mask) as f32);
        z[8] = ratio(run as f32, seq.len() as f32);
        z[9] = ratio(sum(mask, &|t| t.word.proper), sum(!0, &|t| t.word.proper));
        z[10] = ratio(sum(mask, &|t| t.word.number), sum(!0, &|t| t.word.number));
        z[11] = logf(1.0 + hits.len() as f32) / 5.0;
        z[12] = is_question(text) as u8 as f32;
    }

    fn words(&self, pool: &Pool, i: usize) -> f32 {
        pool.cells(i).map(|(at, v)| self.j[at] * v).sum()
    }

    /// What the learned part adds to a candidate, before the cap.
    fn shift(&self, pool: &Pool, i: usize) -> f32 {
        dot(&self.m, &pool.z[i]) + self.words(pool, i)
    }

    /// Learns from one feedback about the pool of the last [`Ben::rerank`]: which candidates helped, and which were
    /// shown but did not. Candidates in both lists count as helpful.
    pub fn update(&mut self, pool: &Pool, helped: &[usize], shown: &[usize]) -> Result<Update, BenError> {
        let n = pool.len as usize;
        let mask = |l: &[usize]| {
            l.iter()
                .try_fold(0u32, |m, &i| (i < n).then(|| m | 1 << i))
                .ok_or(BenError::Feedback)
        };
        let better = mask(helped)?;
        let worse = mask(shown)? & !better;
        if better == 0 || worse == 0 {
            return Err(BenError::Feedback);
        }
        let of = |m: u32| (0..n).filter(move |i| m >> i & 1 == 1);
        let share = 1.0 / (better.count_ones() * worse.count_ones()) as f32;
        let w = WEIGHT * share;

        let mut words = [0.0f32; MAX_CANDIDATES];
        of(better | worse).for_each(|i| words[i] = self.words(pool, i));

        // Before learning: where fixed and learned order disagree, who was right?
        let (mut won, mut lost, mut hits) = (0.0, 0.0, 0.0);
        let right = |margin: f32| match margin.total_cmp(&0.0) {
            _ if margin == 0.0 => 0.5,
            core::cmp::Ordering::Greater => 1.0,
            _ => 0.0,
        };
        for b in of(better) {
            for l in of(worse) {
                let own = pool.z[b][N_FEATURES] - pool.z[l][N_FEATURES];
                let learned = dot(&self.m, &pool.z[b]) - dot(&self.m, &pool.z[l]) + words[b] - words[l];
                let (was, is) = (right(own), right(own + learned));
                hits += was * share;
                won += (is - was).max(0.0) * share;
                lost += (was - is).max(0.0) * share;
            }
        }

        let before = self.m;
        let mut pull = [0.0f32; MAX_CANDIDATES];
        let mut sure = 0.0;
        for b in of(better) {
            for l in of(worse) {
                let mut d = [0.0f32; N];
                for (o, (x, y)) in d.iter_mut().zip(pool.z[b].iter().zip(&pool.z[l])) {
                    *o = x - y;
                }
                let prob = 1.0 / (1.0 + expf(-(d[N_FEATURES] + dot(&self.m, &d) + words[b] - words[l])));
                sure += prob * share;
                let mut pd = [0.0f32; N];
                for ((o, row), x) in pd.iter_mut().zip(&self.p).zip(&d) {
                    *o = dot(row, &d) + TAU * TAU * x;
                }
                let h = w * (prob * (1.0 - prob)).max(1e-6);
                // Rounding must not make the variance negative.
                let k = 1.0 / (1.0 + h * dot(&d, &pd).max(0.0));
                for r in 0..N {
                    let c = h * k * pd[r];
                    for (s, x) in pd.iter().enumerate().skip(r) {
                        let v = self.p[r][s] - c * x;
                        (self.p[r][s], self.p[s][r]) = (v, v);
                    }
                }
                let push = (1.0 - prob).min(HUBER);
                self.m.iter_mut().zip(&pd).for_each(|(m, x)| *m += w * push * k * x);
                pull[b] += push * share;
                pull[l] -= push * share;
            }
        }

        let mut step = [0.0f32; N];
        step.iter_mut()
            .zip(self.m.iter().zip(&before))
            .for_each(|(o, (a, b))| *o = a - b);
        let long = sqrtf(dot(&step, &step));
        if long > MAX_STEP {
            let k = MAX_STEP / long;
            self.m
                .iter_mut()
                .zip(before.iter().zip(&step))
                .for_each(|(m, (b, s))| *m = b + s * k);
        }
        let long = sqrtf(dot(&self.m, &self.m));
        if long > MAX_SHIFT {
            self.m.iter_mut().for_each(|v| *v *= MAX_SHIFT / long);
        }

        // Each candidate's word pairs have length 1, so the step is at most the sum of the pulls.
        let bound: f32 = pull.iter().map(|c| c.abs()).sum();
        let k = (MAX_STEP / bound.max(1e-9)).min(1.0);
        for i in of(better | worse) {
            for (at, v) in pool.cells(i) {
                let old = self.j[at];
                let new = old + k * pull[i] * v;
                self.j[at] = new;
                self.j_sq += new * new - old * old;
            }
        }
        if self.j_sq > MAX_SHIFT * MAX_SHIFT {
            let long = sqrtf(dot(&self.j, &self.j));
            let k = (MAX_SHIFT / long).min(1.0);
            self.j.iter_mut().for_each(|v| *v *= k);
            self.j_sq = dot(&self.j, &self.j);
        }

        self.updates = self.updates.saturating_add(1);
        self.since = self.since.saturating_add(1);
        self.wins = self.wins * (1.0 - RATE) + won;
        self.losses = self.losses * (1.0 - RATE) + lost;
        self.base_hits = self.base_hits * (1.0 - RATE) + RATE * hits;
        let lost = self.losses - self.wins >= ROLLBACK_NET || self.conflict() >= CONFLICT_PANIC;
        let rolled_back = self.since >= WARMUP && lost;
        if rolled_back {
            self.forget();
            self.rollbacks = self.rollbacks.saturating_add(1);
        }
        Ok(Update {
            confidence: sure,
            trust: self.trust(),
            rolled_back,
        })
    }

    /// Trust in the learned part, 0 to 1. Grows with won disputes, falls when feedback contradicts the fixed order
    /// more than chance would.
    pub fn trust(&self) -> f32 {
        let share = (self.wins + 1.0) / (self.wins + self.losses + 2.0);
        let earned = ((self.wins - self.losses) / NET_FULL).clamp(0.0, 1.0)
            * ((share - SHARE_MIN) / (SHARE_FULL - SHARE_MIN)).clamp(0.0, 1.0);
        let calm = 1.0 - (self.conflict() - CONFLICT_ALARM) / (CONFLICT_PANIC - CONFLICT_ALARM);
        earned.min(calm).clamp(0.0, 1.0)
    }

    /// 0.5 minus the hit rate of the fixed order on the feedback so far.
    fn conflict(&self) -> f32 {
        if self.since == 0 {
            return 0.0;
        }
        let seen = 1.0 - expf(self.since as f32 * logf(1.0 - RATE));
        0.5 - self.base_hits / seen
    }

    /// The learned part moves no score further than this.
    pub fn reach(&self) -> f32 {
        MIN_LOGIT + self.trust() * (MAX_LOGIT - MIN_LOGIT)
    }
}

impl Default for Ben {
    fn default() -> Self {
        Self::new()
    }
}

/// Shortest window, in words, that holds every matched query word.
fn shortest_span(hits: &[u8], mask: u32) -> usize {
    let need = mask.count_ones();
    if need == 0 {
        return 0;
    }
    let (mut count, mut have, mut lo, mut best) = ([0u8; Q_MAX], 0, 0, usize::MAX);
    for (i, &h) in hits.iter().enumerate() {
        let Some(c) = count.get_mut(h as usize) else { continue };
        *c += 1;
        have += (*c == 1) as u32;
        while have == need {
            best = best.min(i - lo + 1);
            if let Some(c) = count.get_mut(hits[lo] as usize) {
                *c -= 1;
                have -= (*c == 0) as u32;
            }
            lo += 1;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::boxed::Box;

    /// The bounds of the learned state must hold in `f32` as well, however long it learns and whatever it is told.
    #[test]
    fn learned_state_keeps_its_bounds_for_long() {
        const ROUNDS: u32 = 20_000;
        let words = ["alpha", "beta", "gamma", "delta", "kappa", "sigma", "omega", "theta"];
        for mode in 0..3 {
            let (mut b, mut pool, mut r) = (Box::new(Ben::new()), Box::new(Pool::new()), 1u32);
            let (mut worst_j, mut worst_p, mut worst_v) = (0.0f32, 0.0f32, f32::MAX);
            for n in 0..ROUNDS {
                r = r.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let w = |k: u32| words[(r >> (3 * k + 5)) as usize % 8];
                let texts = [
                    [w(0), " ", w(1)].concat(),
                    [w(2), " ", w(3), " 7"].concat(),
                    [w(4), "?"].concat(),
                ];
                let c = [0, 1, 2].map(|i| Candidate {
                    text: &texts[i],
                    base: 3.0 - i as f32,
                    recency: (r >> 20) as f32 / 4096.0,
                    sketch: Sketch::new(&texts[i]),
                });
                b.rerank([w(5), " ", w(6)].concat().as_str(), &c, &mut pool).unwrap();
                // Always the best, always the worst, or at random.
                let at = [pool.order()[0] as usize, pool.order()[2] as usize, r as usize % 3][mode];
                b.update(&pool, &[at], &[0, 1, 2]).unwrap();
                if n % 97 == 0 || n + 1 == ROUNDS {
                    worst_j = worst_j.max((sqrtf(dot(&b.j, &b.j)) - sqrtf(b.j_sq.max(0.0))).abs());
                    assert!(sqrtf(dot(&b.m, &b.m)) <= MAX_SHIFT * 1.001);
                    assert!(sqrtf(dot(&b.j, &b.j)) <= MAX_SHIFT * 1.001, "{mode} {n}");
                    for i in 0..N {
                        worst_v = worst_v.min(b.p[i][i] + TAU * TAU);
                        worst_p = worst_p.max(b.p[i][i]);
                    }
                }
            }
            assert!(worst_j < 0.01, "{mode}: running length of J is off by {worst_j}");
            assert!(
                worst_v > -1e-4 && worst_p <= 1e-6,
                "{mode}: variance {worst_v} {worst_p}"
            );
        }
    }

    #[test]
    fn span() {
        const X: u8 = u8::MAX;
        assert_eq!(shortest_span(&[0, X, X, 1, 0, X, 1], 0b11), 2);
        assert_eq!(shortest_span(&[X, 3, X], 0b1000), 1);
        assert_eq!(shortest_span(&[X], 0), 0);
    }
}
