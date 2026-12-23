//! **Versuch** (`experimental-storage-native-rerank`): Ben v1 auf Wortnummern, die ein Speicher schon haelt.
//!
//! [`crate::Corpus`] haelt seine Texte selbst und belegt je Anfrage Speicher. Hier gehoeren die Wortlisten dem
//! Aufrufer, [`BenScratch::score`] liest sie als Slices und belegt nach [`BenScratch::new`] nichts mehr.
//!
//! Gerechnet wird dasselbe: 32 Merkmale aus `features.rs`, 5 aus `fusion.rs` und der bilineare Kern, in derselben
//! Reihenfolge der Additionen. Solange nichts entfernt wurde, sind die Punkte bitgleich mit einem `Corpus`, in dem
//! jeder Text seine eigene Sitzung ohne Sprecher ist (so rechnet auch `api/internal/ben`); das prueft
//! `tests/stored.rs`. Nach dem Entfernen vergibt [`Lexicon`] Nummern neu, die Summen laufen dann in anderer
//! Reihenfolge und weichen im letzten Bit ab; kippt dabei ein Gleichstand in der Belegauswahl, aendert sich ein Punkt
//! auch sichtbar (gemessen: ein Fall in rund 670 000).

use crate::bilinear::Bilinear;
use crate::features::sane;
use crate::standard::ben;
use crate::text::{for_each_word, is_question};
use crate::{N_FEATURES, N_FUSION};
use cortex_ben::levy::Order;
use std::collections::HashMap;
use std::sync::Arc;

/// So viele Kandidaten ordnet ein Aufruf hoechstens.
pub const MAX_POOL: usize = 64;
/// So viele Woerter darf ein Text haben; danach richten sich die festen Puffer.
pub const MAX_WORDS: usize = 16_384;

const N: usize = N_FEATURES + N_FUSION;
/// Grenzen aus `features.rs` und `fusion.rs`.
const Q_TERMS: usize = 64;
const Q_WORDS: usize = 32;
const HITS: usize = 4096;
const SEEDS: usize = 10;
const PICKS: usize = 10;
const PREFIX_HIT: f32 = 0.6;
const MARKS: usize = 1024;
/// Plaetze der Tabelle in [`Sources`]: [`SEEDS`] Texte zu [`MAX_WORDS`] Woertern fuellen sie zu fuenf Achteln.
const SOURCE_SLOTS: usize = 1 << 18;
const _: () = assert!(SEEDS * MAX_WORDS * 3 / 2 <= SOURCE_SLOTS);
/// Fuer kleinere Dokumenthaeufigkeiten merkt sich [`IdfCache`] den Logarithmus.
const IDF_CACHE: usize = 4096;

/// Wortschatz eines Mandanten: Nummern, Dokumenthaeufigkeit, Praefixe. Ein Wort, das in keinem Text mehr steht,
/// verschwindet, und seine Nummer wird neu vergeben.
#[derive(Default)]
pub struct Lexicon {
    terms: HashMap<u64, u32>,
    hash_of: Vec<u64>,
    /// Beides zusammen, weil Ben fuer jedes Wort beides liest: ein Sprung im Speicher statt zwei.
    entries: Vec<Entry>,
    free: Vec<u32>,
    prefixes: HashMap<u64, u32>,
    prefix_hash: Vec<u64>,
    /// Woerter je Praefix.
    prefix_terms: Vec<u32>,
    free_prefixes: Vec<u32>,
    docs: u32,
    words: u64,
}

#[derive(Clone, Copy, Default)]
struct Entry {
    df: u32,
    prefix: u32,
}

/// Was ausser den Wortlisten an einem Text haengt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    pub number: bool,
    pub question: bool,
}

/// Ein zerlegter Text. Das Zerlegen braucht den Wortschatz nicht und damit auch keine Sperre.
#[derive(Clone, Debug, Default)]
pub struct Words {
    /// Streuwert und Praefix je Wort, in Textfolge.
    hashes: Vec<(u64, u64)>,
    pub shape: Shape,
}

impl Words {
    /// `None` bei mehr als [`MAX_WORDS`] Woertern.
    pub fn of(text: &str) -> Option<Words> {
        let (mut hashes, mut number) = (Vec::new(), false);
        let mut fits = true;
        for_each_word(text, |w| {
            fits &= hashes.len() < MAX_WORDS;
            if fits {
                number |= w.number;
                hashes.push((w.hash, w.prefix));
            }
        });
        fits.then(|| Words {
            hashes,
            shape: Shape {
                number,
                question: is_question(text),
            },
        })
    }

    pub fn len(&self) -> usize {
        self.hashes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hashes.is_empty()
    }
}

impl Lexicon {
    /// Texte im Bestand.
    pub fn docs(&self) -> u32 {
        self.docs
    }

    /// Mittlere Textlaenge in Woertern, 1 bei leerem Bestand.
    pub fn mean_words(&self) -> f32 {
        if self.words == 0 {
            1.0
        } else {
            (self.words as f64 / f64::from(self.docs)) as f32
        }
    }

    /// Verschiedene Woerter im Bestand.
    pub fn terms(&self) -> usize {
        self.terms.len()
    }

    /// Streuwert des Wortes; er haengt nur am Wort, nicht am Bestand.
    pub fn hash_of(&self, term: u32) -> u64 {
        self.hash_of[term as usize]
    }

    /// Belegter Speicher, geschaetzt.
    pub fn bytes(&self) -> usize {
        self.fields().iter().map(|(_, capacity, size)| capacity * size).sum()
    }

    /// Hoechstens so viel kommt hinzu, wenn ein Text mit `words` Woertern einen anderen ersetzt: ein Feld, das nicht
    /// mehr reicht, verdoppelt sich.
    pub fn growth(&self, words: usize) -> usize {
        let short = self
            .fields()
            .into_iter()
            .filter(|(len, capacity, _)| capacity - len < words);
        short.map(|(_, capacity, size)| (capacity + 2 * words + 8) * size).sum()
    }

    /// Laenge, Kapazitaet und Byte je Platz aller Felder.
    fn fields(&self) -> [(usize, usize, usize); 8] {
        fn of<T>(v: &Vec<T>) -> (usize, usize, usize) {
            (v.len(), v.capacity(), size_of::<T>())
        }
        // hashbrown: 16 Byte je Platz und ein Steuerbyte, hoechstens sieben Achtel voll.
        let map = |m: &HashMap<u64, u32>| (m.len(), m.capacity(), 20);
        [
            map(&self.terms),
            map(&self.prefixes),
            of(&self.hash_of),
            of(&self.prefix_hash),
            of(&self.entries),
            of(&self.free),
            of(&self.prefix_terms),
            of(&self.free_prefixes),
        ]
    }

    /// Nimmt einen Text auf und schreibt seine Wortnummern in Textfolge nach `seq`, sortiert und ohne Doppelte
    /// nach `set`.
    pub fn add(&mut self, words: &Words, seq: &mut Vec<u32>, set: &mut Vec<u32>) {
        seq.clear();
        seq.extend(words.hashes.iter().map(|&(h, p)| self.intern(h, p)));
        set.clear();
        set.extend_from_slice(seq);
        set.sort_unstable();
        set.dedup();
        set.iter().for_each(|&t| self.entries[t as usize].df += 1);
        self.docs += 1;
        self.words += seq.len() as u64;
    }

    /// Nimmt einen Text wieder heraus. `set` und `words` sind die aus [`Lexicon::add`].
    pub fn remove(&mut self, set: &[u32], words: usize) {
        for &t in set {
            let i = t as usize;
            self.entries[i].df -= 1;
            if self.entries[i].df > 0 {
                continue;
            }
            self.terms.remove(&self.hash_of[i]);
            self.free.push(t);
            let p = self.entries[i].prefix;
            self.prefix_terms[p as usize] -= 1;
            if self.prefix_terms[p as usize] == 0 {
                self.prefixes.remove(&self.prefix_hash[p as usize]);
                self.free_prefixes.push(p);
            }
        }
        self.docs -= 1;
        self.words -= words as u64;
    }

    fn intern(&mut self, hash: u64, prefix: u64) -> u32 {
        if let Some(&t) = self.terms.get(&hash) {
            return t;
        }
        let p = match self.prefixes.get(&prefix) {
            Some(&p) => p,
            None => {
                let p = self.free_prefixes.pop().unwrap_or_else(|| {
                    self.prefix_hash.push(0);
                    self.prefix_terms.push(0);
                    self.prefix_hash.len() as u32 - 1
                });
                self.prefix_hash[p as usize] = prefix;
                self.prefixes.insert(prefix, p);
                p
            }
        };
        self.prefix_terms[p as usize] += 1;
        let t = self.free.pop().unwrap_or_else(|| {
            self.hash_of.push(0);
            self.entries.push(Entry::default());
            self.entries.len() as u32 - 1
        });
        self.hash_of[t as usize] = hash;
        self.entries[t as usize] = Entry { df: 0, prefix: p };
        self.terms.insert(hash, t);
        t
    }

    fn idf(&self, df: u32) -> f32 {
        let n = self.docs as f32;
        (1.0 + (n - df as f32 + 0.5) / (df as f32 + 0.5)).ln()
    }
}

/// Ein Kandidat, dessen Wortlisten im Speicher des Aufrufers liegen.
#[derive(Clone, Copy, Debug, Default)]
pub struct Doc<'a> {
    pub seq: &'a [u32],
    pub set: &'a [u32],
    pub shape: Shape,
    /// Punkt der Abrufschicht, wie [`crate::Candidate::base`].
    pub base: f32,
    /// Platz im Bestand, 0..`docs`: das Merkmal `pos_in_corpus` und die Reihenfolge der Belege.
    pub place: u32,
}

/// Ein Wort der Frage, das der Bestand kennt.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Term {
    pub id: u32,
    pub df: u32,
}

const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Default)]
struct QTerm {
    /// [`NONE`], wenn unbekannt.
    id: u32,
    prefix: u32,
    idf: f32,
    proper: bool,
    number: bool,
}

#[derive(Clone, Copy, Default)]
struct Hit {
    mask: u64,
    pmask: u64,
    bigrams: u64,
    span: u32,
    run: u32,
}

/// Wort -> in welchen der ersten [`SEEDS`] Kandidaten es steht. Ein Durchgang ueber einen Kandidaten beantwortet
/// damit, was sonst je Startknoten ein eigener Durchgang ueber beide Wortlisten waere.
struct Sources {
    /// Wortnummer + 1; 0 ist frei.
    ids: Box<[u32]>,
    masks: Box<[u16]>,
    /// Benutzt ist nur der Anfang der Tabelle, `1 << bits` Plaetze.
    bits: u32,
}

impl Sources {
    fn slot(&self, t: u32) -> usize {
        (t.wrapping_mul(0x9E37_79B1) >> (32 - self.bits)) as usize
    }

    fn fill(&mut self, docs: &[Doc]) {
        let words: usize = docs.iter().take(SEEDS).map(|d| d.set.len()).sum();
        self.bits = (words * 2)
            .clamp(1024, SOURCE_SLOTS)
            .next_power_of_two()
            .trailing_zeros();
        self.ids[..1 << self.bits].fill(0);
        for (a, d) in docs.iter().take(SEEDS).enumerate() {
            for &t in d.set {
                let mut i = self.slot(t);
                while self.ids[i] != 0 && self.ids[i] != t + 1 {
                    i = (i + 1) % (1 << self.bits);
                }
                if self.ids[i] == 0 {
                    (self.ids[i], self.masks[i]) = (t + 1, 0);
                }
                self.masks[i] |= 1 << a;
            }
        }
    }

    fn mask(&self, t: u32) -> u16 {
        let mut i = self.slot(t);
        loop {
            match self.ids[i] {
                0 => return 0,
                x if x == t + 1 => return self.masks[i],
                _ => i = (i + 1) % (1 << self.bits),
            }
        }
    }
}

/// `Lexicon::idf` je Dokumenthaeufigkeit. Der Wert haengt nur an ihr und der Zahl der Texte.
struct IdfCache {
    docs: u32,
    /// NaN: noch nicht gerechnet.
    of: Box<[f32; IDF_CACHE]>,
}

impl IdfCache {
    fn get(&mut self, lex: &Lexicon, t: u32) -> f32 {
        let df = lex.entries[t as usize].df;
        let Some(v) = self.of.get_mut(df as usize) else {
            return lex.idf(df);
        };
        if v.is_nan() {
            *v = lex.idf(df);
        }
        *v
    }
}

/// Puffer eines Threads, alle fest belegt.
pub struct BenScratch {
    model: Arc<Bilinear>,
    q: [QTerm; Q_TERMS],
    n_q: usize,
    /// Woerter der Frage fuer die Fusionsmerkmale: Nummer oder [`NONE`], Praefix.
    w: [(u32, u32); Q_WORDS],
    w_idf: [f32; Q_WORDS],
    n_w: usize,
    /// Je Rest der Praefixnummer 1 + Platz in `groups`, 0: kein Wort der Frage passt.
    marks: Box<[u8; MARKS]>,
    /// Woerter der Frage in `q` und `w`, deren Praefix diesen Rest hat.
    groups: [(u64, u32); Q_TERMS + Q_WORDS],
    n_groups: usize,
    sources: Sources,
    idf: IdfCache,
    /// IDF-Quadrate, die ein Kandidat mit jedem Startknoten teilt, und die Summe seiner eigenen.
    both: Box<[[f32; SEEDS]; MAX_POOL]>,
    norm: [f32; MAX_POOL],
    pos: Box<[(u32, u8)]>,
    hits: Box<[(u8, f32)]>,
    above: Box<[f32]>,
    support: Box<[[f32; Q_WORDS]; MAX_POOL]>,
    rows: Box<[[f32; N]; MAX_POOL]>,
}

impl Default for BenScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl BenScratch {
    pub fn new() -> Self {
        Self {
            model: ben(),
            q: [QTerm::default(); Q_TERMS],
            n_q: 0,
            w: [(NONE, 0); Q_WORDS],
            w_idf: [0.0; Q_WORDS],
            n_w: 0,
            marks: Box::new([0; MARKS]),
            groups: [(0, 0); Q_TERMS + Q_WORDS],
            n_groups: 0,
            sources: Sources {
                ids: vec![0; SOURCE_SLOTS].into(),
                masks: vec![0; SOURCE_SLOTS].into(),
                bits: 0,
            },
            idf: IdfCache {
                docs: 0,
                of: Box::new([f32::NAN; IDF_CACHE]),
            },
            both: Box::new([[0.0; SEEDS]; MAX_POOL]),
            norm: [0.0; MAX_POOL],
            pos: vec![(0, 0); MAX_WORDS].into(),
            hits: vec![(0, 0.0); HITS].into(),
            above: vec![0.0; HITS].into(),
            support: Box::new([[0.0; Q_WORDS]; MAX_POOL]),
            rows: Box::new([[0.0; N]; MAX_POOL]),
        }
    }

    /// Zerlegt die Frage. Gilt, bis sich `lex` aendert.
    pub fn question(&mut self, lex: &Lexicon, query: &str) {
        (self.n_q, self.n_w, self.n_groups) = (0, 0, 0);
        self.marks.fill(0);
        let mut seen = [0u64; Q_TERMS];
        for_each_word(query, |w| {
            let id = lex.terms.get(&w.hash).copied().unwrap_or(NONE);
            let prefix = lex.prefixes.get(&w.prefix).copied().unwrap_or(NONE);
            let new = prefix != NONE && !self.w[..self.n_w].contains(&(id, prefix));
            if new && self.n_w < Q_WORDS {
                self.w[self.n_w] = (id, prefix);
                self.w_idf[self.n_w] = lex.idf(if id == NONE { 0 } else { lex.entries[id as usize].df });
                let g = self.group(prefix as usize % MARKS);
                self.groups[g].1 |= 1 << self.n_w;
                self.n_w += 1;
            }
            if self.n_q == Q_TERMS || seen[..self.n_q].contains(&w.hash) {
                return;
            }
            seen[self.n_q] = w.hash;
            self.q[self.n_q] = QTerm {
                id,
                prefix,
                idf: lex.idf(if id == NONE { 0 } else { lex.entries[id as usize].df }),
                proper: w.proper,
                number: w.number,
            };
            if prefix != NONE {
                let g = self.group(prefix as usize % MARKS);
                self.groups[g].0 |= 1 << self.n_q;
            }
            self.n_q += 1;
        });
        if self.idf.docs != lex.docs {
            self.idf.docs = lex.docs;
            self.idf.of.fill(f32::NAN);
        }
    }

    /// Platz des Rests in `groups`, bei Bedarf ein neuer. Jeder gehoert zu einem Wort in `q` oder `w`, also reichen sie.
    fn group(&mut self, rest: usize) -> usize {
        if self.marks[rest] == 0 {
            self.groups[self.n_groups] = (0, 0);
            self.n_groups += 1;
            self.marks[rest] = self.n_groups as u8;
        }
        usize::from(self.marks[rest]) - 1
    }

    /// Die bekannten Woerter der Frage, jedes einmal, in ihrer Reihenfolge, hoechstens 64.
    pub fn terms<'a>(&'a self, lex: &'a Lexicon) -> impl Iterator<Item = Term> + 'a {
        let known = self.q[..self.n_q].iter().filter(|t| t.id != NONE);
        known.map(|t| Term {
            id: t.id,
            df: lex.entries[t.id as usize].df,
        })
    }

    /// Ein Punkt je Kandidat nach `out`. `docs` stehen absteigend nach `base`, hoechstens [`MAX_POOL`]; die Frage
    /// kommt aus [`BenScratch::question`]. Panik bei mehr Kandidaten oder einem zu kleinen `out`.
    pub fn score(&mut self, lex: &Lexicon, docs: &[Doc], out: &mut [f32]) {
        assert!(docs.len() <= MAX_POOL && docs.len() <= out.len(), "zu viele Kandidaten");
        if docs.is_empty() {
            return;
        }
        self.features(lex, docs);
        let mut prior = [0.0; MAX_POOL];
        let top = sane(docs[0].base).max(1e-9);
        for (p, d) in prior.iter_mut().zip(docs) {
            *p = (sane(d.base) / top).clamp(0.0, 1.0);
        }
        self.pursue(docs, &prior);
        self.chains(docs.len(), &prior);
        for (rows, out) in self.rows[..docs.len()].chunks(8).zip(out[..docs.len()].chunks_mut(8)) {
            let eight = std::array::from_fn(|i| rows.get(i).unwrap_or(&rows[0]));
            out.copy_from_slice(&self.model.eval8(eight)[..rows.len()]);
        }
    }

    fn scan(&mut self, lex: &Lexicon, d: usize, seq: &[u32]) -> Hit {
        let (q, w) = (&self.q[..self.n_q], &self.w[..self.n_w]);
        let (mut h, mut n_pos, mut n_hits) = (Hit::default(), 0, 0);
        let (mut last, mut run) = (0u8, 0u32);
        for (i, &t) in seq.iter().enumerate() {
            let p = lex.entries[t as usize].prefix;
            let mark = self.marks[p as usize % MARKS];
            if mark == 0 {
                last = 0;
                continue;
            }
            let (in_q, in_w) = self.groups[usize::from(mark) - 1];
            // Zwei Fragewoerter mit gleichem Praefix: das erste gewinnt.
            if let Some(x) = first(in_q, |x| q[x].prefix == p) {
                h.pmask |= 1 << x;
            }
            let x = first(in_q, |x| q[x].id == t).map_or(0, |x| x as u8 + 1);
            if x > 0 {
                h.mask |= 1 << (x - 1);
                self.pos[n_pos] = (i as u32, x - 1);
                n_pos += 1;
                if last > 0 && x == last + 1 {
                    h.bigrams |= 1 << (last - 1);
                    run += 1;
                } else {
                    run = 1;
                }
                h.run = h.run.max(run);
            }
            last = x;
            let hit = first(u64::from(in_w), |i| w[i].0 == t).map(|i| (i as u8, 1.0));
            let hit = hit.or_else(|| first(u64::from(in_w), |i| w[i].1 == p).map(|i| (i as u8, PREFIX_HIT)));
            if let Some(hit) = hit.filter(|_| n_hits < HITS) {
                self.hits[n_hits] = hit;
                n_hits += 1;
            }
        }
        h.span = shortest_span(&self.pos[..n_pos], h.mask);
        self.levy(d, n_hits);
        h
    }

    /// Die ersten beiden Fusionsmerkmale und die Belege von `d`. Die Matrix Frage × Treffer hat je Spalte nur eine
    /// Zelle ungleich null; sie wird deshalb nie aufgebaut.
    fn levy(&mut self, d: usize, n: usize) {
        let support = &mut self.support[d];
        support.fill(0.0);
        let (hits, above) = (&self.hits[..n], &mut self.above[..n]);
        above.fill(0.0);
        let mut o = Order {
            concordant: 0.0,
            discordant: 0.0,
        };
        let mut total = 0f32;
        let found = hits.iter().fold(0u32, |m, h| m | 1 << h.0);
        for (i, best) in support[..self.n_w].iter_mut().enumerate() {
            // Ohne Treffer sind alle Zellen der Zeile null und aendern nichts.
            if found >> i & 1 == 0 {
                continue;
            }
            let (mut left, mut sum) = (0f32, 0f32);
            for (&(slot, s), above) in hits.iter().zip(above.iter_mut()) {
                if usize::from(slot) == i {
                    o.concordant += s * left;
                    o.discordant += s * (total - left - *above);
                    left += *above;
                    *above += s;
                    sum += s;
                    *best = best.max(s);
                } else {
                    left += *above;
                }
            }
            total += sum;
        }
        let m = self.n_w;
        let pairs = (m * m.saturating_sub(1) / 2).max(1) as f32;
        let row = &mut self.rows[d];
        row[N_FEATURES] = o.ratio();
        row[N_FEATURES + 1] = (o.concordant / pairs).min(1.0);
    }

    fn features(&mut self, lex: &Lexicon, docs: &[Doc]) {
        let bits = |f: &dyn Fn(&QTerm) -> bool| {
            let q = self.q[..self.n_q].iter().enumerate();
            q.fold(0u64, |m, (i, t)| m | u64::from(f(t)) << i)
        };
        let known = bits(&|t| t.id != NONE);
        let known_p = bits(&|t| t.prefix != NONE);
        let proper = bits(&|t| t.proper) & known;
        let number = bits(&|t| t.number) & known;
        let q = self.q;
        let n_q = self.n_q;
        let of = |m: u64| q[..n_q].iter().enumerate().filter(move |(i, _)| m >> i & 1 == 1);
        let sum = |m: u64| -> f32 { of(m).map(|(_, t)| t.idf).sum() };
        let max = |m: u64| -> f32 { of(m).fold(0.0, |a, (_, t)| a.max(t.idf)) };
        let (total, total_p, qmax) = (sum(known), sum(known_p), max(known));
        let pairs = (0..n_q.saturating_sub(1)).filter(|&i| known >> i & 3 == 3).count();

        let point = |d: &Doc| sane(d.base);
        let top = point(&docs[0]).max(1e-9);
        let tenth = docs.get(9).map_or(0.0, point);
        let pool = docs.iter().map(point).sum::<f32>().max(1e-9);

        self.sources.fill(docs);
        for (rank, d) in docs.iter().enumerate() {
            let h = self.scan(lex, rank, d.seq);
            let (mut prf, mut norm, mut twins) = (0.0f32, 0.0f32, 0u32);
            let both = &mut self.both[rank];
            both.fill(0.0);
            for &t in d.set {
                let i = self.idf.get(lex, t);
                norm += i * i;
                let mut mask = self.sources.mask(t);
                if mask == 0 {
                    continue;
                }
                // IDF-Masse der besten drei Treffer, ohne sich selbst.
                let fed = match (mask & 7).count_ones() {
                    0 => 0.0,
                    1 => i,
                    2 => i + i,
                    _ => i + i + i,
                };
                prf += i * (fed - if rank < 3 { i } else { 0.0 });
                twins += u32::from(mask & 1);
                while mask != 0 {
                    both[mask.trailing_zeros() as usize] += i * i;
                    mask &= mask - 1;
                }
            }
            self.norm[rank] = norm;
            let cov = ratio(sum(h.mask), total);
            let n = h.mask.count_ones() as f32;
            let b = point(d);
            self.rows[rank][..N_FEATURES].copy_from_slice(&[
                b / top,
                ratio(b, total),
                1.0 / (rank as f32 + 1.0),
                cov,
                ratio(n, known.count_ones() as f32),
                ratio(sum(h.pmask & known_p), total_p),
                ratio(max(h.mask), qmax),
                ratio(h.bigrams.count_ones() as f32, pairs as f32),
                ratio(n, h.span as f32),
                ratio(h.run as f32, n_q as f32),
                ratio(sum(h.mask & proper), sum(proper)),
                ratio(sum(h.mask & number), sum(number)),
                (1.0 + d.seq.len() as f32).ln(),
                n_q as f32,
                f32::from(u8::from(d.shape.number)),
                f32::from(u8::from(d.shape.question)),
                0.0, // Rolle, Sprecher, Nachbarn: gibt es hier nicht
                0.0,
                0.0,
                0.0,
                cov, // Fenster und Sitzung sind der Text selbst
                0.0,
                cov,
                b / pool,
                b / top,
                0.0,
                d.place as f32 / lex.docs as f32,
                ratio(prf, 3.0 * norm),
                if rank == 0 {
                    0.0
                } else {
                    let twins = twins as f32;
                    ratio(twins, (d.set.len() + docs[0].set.len()) as f32 - twins)
                },
                (top - tenth) / top,
                qmax / lex.idf(0),
                1.0 - ratio(known.count_ones() as f32, n_q as f32),
            ]);
        }
    }

    /// Belegauswahl wie [`cortex_ben::pursuit`], jeder Kandidat mit eigener Herkunft. Dann haben nur schon gewaehlte
    /// Kandidaten einen Faktor ungleich 1, und statt eines Haufens genuegt die Suche nach dem Groessten.
    fn pursue(&mut self, docs: &[Doc], prior: &[f32; MAX_POOL]) {
        let (n, m) = (docs.len(), self.n_w);
        for row in &mut self.rows[..n] {
            row[N_FEATURES + 2..N_FEATURES + 4].fill(0.0);
        }
        if m == 0 {
            return;
        }
        let sum = self.w_idf[..m].iter().sum::<f32>().max(1e-9);
        let mut weight = [0.0; Q_WORDS];
        for (w, i) in weight.iter_mut().zip(&self.w_idf[..m]) {
            *w = i / sum;
        }
        let support = &self.support;
        // Gewaehlte, nach Platz im Bestand: so ordnet `pursuit` die Herkuenfte.
        let (mut picks, mut n_picks) = ([0usize; PICKS], 0);
        let gain = |i: usize, picks: &[usize]| {
            let cover: f32 = (0..m)
                .map(|j| {
                    let up = support[i][j];
                    if up > 0.0 {
                        weight[j] * up * picks.iter().map(|&h| 1.0 - support[h][j]).product::<f32>()
                    } else {
                        0.0
                    }
                })
                .sum();
            prior[i] + cover
        };
        // Zugewinn und die Runde, in der er gerechnet wurde; `None`, sobald gewaehlt.
        let mut state = [None; MAX_POOL];
        for (i, s) in state[..n].iter_mut().enumerate() {
            *s = Some((gain(i, &[]), 0));
        }
        let mut first = 1e-9f32;
        while n_picks < PICKS.min(n) {
            let mut best: Option<(usize, f32, usize)> = None;
            for (i, s) in state[..n].iter().enumerate() {
                if let Some((g, round)) = *s {
                    if best.is_none_or(|b| g.total_cmp(&b.1).is_gt()) {
                        best = Some((i, g, round));
                    }
                }
            }
            let Some((i, g, round)) = best else { break };
            if round < n_picks {
                state[i] = Some((gain(i, &picks[..n_picks]), n_picks));
                continue;
            }
            if n_picks == 0 {
                first = g.max(1e-9);
            }
            state[i] = None;
            self.rows[i][N_FEATURES + 2] = 1.0 / (n_picks as f32 + 1.0);
            self.rows[i][N_FEATURES + 3] = g / first;
            let at = picks[..n_picks].partition_point(|&p| docs[p].place < docs[i].place);
            picks.copy_within(at..n_picks, at + 1);
            picks[at] = i;
            n_picks += 1;
        }
    }

    /// Staerkste Kette aus ein oder zwei Schritten, wie `chains` in `fusion.rs`.
    fn chains(&mut self, n: usize, prior: &[f32; MAX_POOL]) {
        // `docs` stehen absteigend, `prior` also auch: die Startknoten sind die ersten.
        let seeds = n.min(SEEDS);
        let (both, norm) = (&self.both, &self.norm);
        // Gewicht der Kante a -> b, `None` ohne Kante.
        let mut edge = [[None; MAX_POOL]; SEEDS];
        for (a, edge) in edge[..seeds].iter_mut().enumerate() {
            for b in (0..n).filter(|&b| b != a) {
                let w = (both[b][a] / (norm[a] * norm[b]).sqrt().max(1e-9)).min(1.0);
                edge[b] = (w > 0.05).then(|| w.ln());
            }
        }
        #[derive(Clone, Copy)]
        struct Label {
            weight: f32,
            start: usize,
        }
        let mut out = [0.0f32; MAX_POOL];
        // Ein Schritt. Die Reihenfolge, in der Knoten zuerst erreicht werden, entscheidet bei Gleichstand.
        let step = |from: &[(usize, Label)], out: &mut [f32; MAX_POOL], next: &mut [(usize, Label); MAX_POOL]| {
            let mut label = [None::<Label>; MAX_POOL];
            let (mut order, mut k) = ([0usize; MAX_POOL], 0);
            for &(a, l) in from.iter().filter(|(a, _)| *a < seeds) {
                for (b, e) in edge[a][..n].iter().enumerate() {
                    let Some(e) = e else { continue };
                    let weight = l.weight + e;
                    match label[b] {
                        Some(old) if old.weight >= weight => continue,
                        Some(_) => {}
                        None => {
                            order[k] = b;
                            k += 1;
                        }
                    }
                    label[b] = Some(Label { weight, start: l.start });
                }
            }
            for (slot, &b) in next.iter_mut().zip(&order[..k]) {
                let l = label[b].unwrap_or(Label { weight: 0.0, start: b });
                if l.start != b {
                    out[b] = out[b].max(l.weight.exp());
                }
                *slot = (b, l);
            }
            k
        };
        let none = (0, Label { weight: 0.0, start: 0 });
        let (mut start, mut k) = ([none; MAX_POOL], 0);
        for (a, p) in prior[..seeds].iter().enumerate().filter(|(_, p)| **p > 0.0) {
            let weight = p.min(1.0).ln();
            start[k] = (a, Label { weight, start: a });
            k += 1;
        }
        let (mut one, mut two) = ([none; MAX_POOL], [none; MAX_POOL]);
        let k = step(&start[..k], &mut out, &mut one);
        step(&one[..k], &mut out, &mut two);
        for (row, v) in self.rows[..n].iter_mut().zip(out) {
            row[N_FEATURES + 4] = v;
        }
    }
}

/// Kleinster Platz aus `among`, fuer den `f` gilt.
fn first(mut among: u64, f: impl Fn(usize) -> bool) -> Option<usize> {
    while among != 0 {
        let i = among.trailing_zeros() as usize;
        if f(i) {
            return Some(i);
        }
        among &= among - 1;
    }
    None
}

fn ratio(a: f32, b: f32) -> f32 {
    if b > 0.0 {
        a / b
    } else {
        0.0
    }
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
        have += u32::from(cnt[q as usize] == 1);
        while have == need {
            let (l, lq) = pos[lo];
            best = best.min(p - l + 1);
            cnt[lq as usize] -= 1;
            have -= u32::from(cnt[lq as usize] == 0);
            lo += 1;
        }
    }
    best
}
