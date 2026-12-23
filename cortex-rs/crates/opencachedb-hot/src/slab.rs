//! Texte eines Mandanten, abgelegt zum Suchen und Ordnen an Ort und Stelle
//! (**Versuch**, `experimental-storage-native-rerank`).
//!
//! ```text
//! Slab     = Wortschatz | Schlüssel -> Platz | Streifen
//! Streifen = Signaturspalten | 1 bis 16 Blöcke, alle derselben Längenklasse
//! Block    = 512 Zeilen | ihre Wortnummern | ihre Schlüssel
//! ```
//!
//! **Signatur.** Jedes Wort eines Textes setzt sechs Bit, sechs weitere, wenn es mindestens zweimal, und noch einmal
//! sechs, wenn es mindestens viermal vorkommt. Abgelegt ist sie spaltenweise: eine Cache-Zeile (64 Byte, ausgerichtet)
//! hält ein Bit für alle 512 Zeilen eines Blocks. Eine Frage liest nur die Spalten ihrer Wörter.
//!
//! **Streifen.** Dieselbe Spalte aller Blöcke eines Streifens liegt hintereinander. Lägen die Blöcke einzeln, wäre jede
//! gelesene Cache-Zeile ein eigener Sprung im Speicher, und die Suche bestünde fast nur aus Warten. Ein Streifen
//! beginnt mit einem Block und verdoppelt sich, damit ein kleiner Mandant klein bleibt.
//!
//! **Obere Schranke.** Ein gesetztes Wort fehlt nie in der Signatur, es kann nur zu viel darin stehen. Weil ein Block
//! nur Texte einer Längenklasse hält, lässt sich je Spalte sagen, wie viel BM25+ sie höchstens beiträgt.
//! [`Slab::bounds`] summiert das für 512 Zeilen zugleich, bitweise. Wer nach fallender Schranke genau nachrechnet,
//! darf aufhören, sobald sie unter dem schlechtesten behaltenen Treffer liegt.

use std::hash::{BuildHasher, RandomState};

use cortex_ltr::stored::{Lexicon, Shape, Words};
use hashbrown::hash_table::HashTable;

/// Zeilen je Block: so viele Bit hat eine Cache-Zeile.
const DOCS: usize = 512;
/// Spalten, die ein Wort je Stufe setzt. Eine Frage liest davon nur so viele, wie ihr Wort selten ist.
const PER_WORD: usize = 6;
/// Blöcke je Streifen, höchstens.
const LANES: usize = 16;
/// Zeilen je Streifen, höchstens.
const STRIP: usize = DOCS * LANES;
/// Ab so viel totem Platz (und einem Viertel) packt ein Block seine Wörter oder Schlüssel neu.
const MIN_DEAD: usize = 4096;
/// Kleinste Wortzahl je Längenklasse.
const CLASSES: [u16; 12] = [0, 16, 24, 36, 54, 80, 120, 180, 270, 400, 600, 1200];
/// Signaturspalten je Längenklasse, Zweierpotenzen: rund ein Viertel der Bit ist gesetzt, bei kurzen wie bei langen
/// Texten.
const WIDTH: [usize; CLASSES.len()] = [512, 512, 1024, 1024, 2048, 2048, 4096, 4096, 8192, 8192, 16384, 16384];
/// Ein Wort setzt je erreichter Stufe ein eigenes Paar von Spalten.
const LEVELS: [usize; 3] = [1, 2, 4];
/// Bit je Schranke.
const PLANES: usize = 10;

/// Wessen Beitrag über alle Stufen unter so vielen von 1023 Teilen liegt, bekommt nur eine Stufe.
const FOLD: f32 = 40.0;

/// So viele Wörter einer Frage zählen, wie in `cortex-ltr`.
pub const MAX_TERMS: usize = 64;
const K1: f32 = 1.2;
const B: f32 = 0.75;
const DELTA: f32 = 1.0;

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default)]
struct Line([u64; 8]);

impl Line {
    fn ones(&self) -> usize {
        self.0.iter().map(|w| w.count_ones() as usize).sum()
    }
}

/// Eine Zeile. Zeigt in die Wörter und Schlüssel ihres Blocks.
#[derive(Clone, Copy, Debug, Default)]
pub struct Row {
    pub seq: u64,
    words_at: u32,
    key_at: u32,
    n_seq: u16,
    n_set: u16,
    key_len: u8,
    pub shape: Shape,
}

#[derive(Default)]
pub struct Block {
    rows: Vec<Row>,
    /// Je Zeile die Wortnummern in Textfolge, dahinter dieselben sortiert und ohne Doppelte.
    words: Vec<u32>,
    dead_words: usize,
    keys: String,
    dead_keys: usize,
}

/// Wie `Vec::reserve`, wächst aber um ein Viertel statt auf das Doppelte.
fn make_room(len: usize, capacity: usize, more: usize) -> usize {
    if capacity - len < more {
        more.max(len / 4)
    } else {
        0
    }
}

impl Block {
    fn bytes(&self) -> usize {
        size_of::<Block>() + self.rows.capacity() * size_of::<Row>() + self.words.capacity() * 4 + self.keys.capacity()
    }

    pub fn seq<'a>(&'a self, r: &Row) -> &'a [u32] {
        &self.words[r.words_at as usize..][..usize::from(r.n_seq)]
    }

    pub fn set<'a>(&'a self, r: &Row) -> &'a [u32] {
        &self.words[r.words_at as usize + usize::from(r.n_seq)..][..usize::from(r.n_set)]
    }

    pub fn key<'a>(&'a self, r: &Row) -> &'a str {
        &self.keys[r.key_at as usize..][..usize::from(r.key_len)]
    }

    fn repack(&mut self) {
        if self.dead_words >= MIN_DEAD && self.dead_words * 4 >= self.words.len() {
            let mut words = Vec::with_capacity(self.words.len() - self.dead_words);
            for r in &mut self.rows {
                let (at, n) = (r.words_at as usize, usize::from(r.n_seq) + usize::from(r.n_set));
                r.words_at = words.len() as u32;
                words.extend_from_slice(&self.words[at..at + n]);
            }
            self.words = words;
            self.dead_words = 0;
        }
        if self.dead_keys >= MIN_DEAD && self.dead_keys * 4 >= self.keys.len() {
            let mut keys = String::with_capacity(self.keys.len() - self.dead_keys);
            for r in &mut self.rows {
                let at = r.key_at as usize;
                r.key_at = keys.len() as u32;
                keys.push_str(&self.keys[at..at + usize::from(r.key_len)]);
            }
            self.keys = keys;
            self.dead_keys = 0;
        }
    }
}

/// Blöcke einer Längenklasse mit gemeinsamer Signatur.
struct Strip {
    class: usize,
    /// Platz für so viele Blöcke haben die Spalten: 1, 2, 4, 8 oder 16.
    lanes: usize,
    /// Spalte `c` von Block `l` steht in `columns[c * lanes + l]`.
    columns: Box<[Line]>,
    live: [Line; LANES],
    blocks: Vec<Block>,
}

impl Strip {
    fn new(class: usize) -> Strip {
        Strip {
            class,
            lanes: 1,
            columns: vec![Line::default(); WIDTH[class]].into(),
            live: [Line::default(); LANES],
            blocks: vec![Block::default()],
        }
    }

    fn full(&self) -> bool {
        self.blocks.len() == LANES && self.blocks[LANES - 1].rows.len() == DOCS
    }

    /// Hängt eine leere Zeile an und gibt ihren Platz im Streifen zurück. Nicht aufrufen, wenn er voll ist.
    fn push(&mut self) -> usize {
        if self.blocks.last().is_none_or(|b| b.rows.len() == DOCS) {
            if self.blocks.len() == self.lanes {
                let mut wide = vec![Line::default(); self.columns.len() * 2];
                for (to, from) in wide
                    .chunks_exact_mut(self.lanes * 2)
                    .zip(self.columns.chunks_exact(self.lanes))
                {
                    to[..self.lanes].copy_from_slice(from);
                }
                self.columns = wide.into();
                self.lanes *= 2;
            }
            self.blocks.push(Block::default());
        }
        let l = self.blocks.len() - 1;
        let rows = &mut self.blocks[l].rows;
        rows.reserve_exact(make_room(rows.len(), rows.capacity(), 1));
        rows.push(Row::default());
        l * DOCS + rows.len() - 1
    }

    fn column(&self, c: usize) -> &[Line] {
        let at = c % WIDTH[self.class] * self.lanes;
        &self.columns[at..at + self.lanes]
    }

    fn bytes(&self) -> usize {
        size_of::<Strip>()
            + size_of_val(&self.columns[..])
            + self.blocks.iter().map(Block::bytes).sum::<usize>()
            + (self.blocks.capacity() - self.blocks.len()) * size_of::<Block>()
    }
}

/// Die Spalten eines Wortes auf einer Stufe, noch ohne Rücksicht auf die Breite. Sie hängen am Streuwert, nicht an der
/// Nummer: die kann wechseln.
fn columns(hash: u64, level: usize) -> [usize; PER_WORD] {
    let h = (hash ^ (level as u64) << 57).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let h = h ^ h >> 29;
    let (first, step) = (h as u32, (h >> 32) as u32 | 1);
    std::array::from_fn(|i| first.wrapping_add(step.wrapping_mul(i as u32)) as usize)
}

/// Ein bekanntes Wort der Frage mit seinem IDF nach BM25+.
#[derive(Clone, Copy, Debug, Default)]
pub struct Term {
    pub id: u32,
    pub df: u32,
    pub idf: f32,
}

/// Ein Wort der Frage auf einer Stufe.
#[derive(Clone, Copy, Default)]
struct Test {
    columns: [usize; PER_WORD],
    /// So viele Spalten werden gelesen.
    read: usize,
    /// Höchster Beitrag je Längenklasse.
    weight: [u16; CLASSES.len()],
}

/// Puffer für [`Slab::bounds`] und [`cut`]. Wächst nur, wenn der Bestand gewachsen ist.
#[derive(Default)]
pub struct Shortlist {
    /// Je Block die Schranken aller Zeilen, bitweise.
    planes: Vec<[Line; PLANES]>,
    /// Je Block: noch gleichauf mit der Schwelle, schon darüber.
    split: Vec<(Line, Line)>,
    live: Vec<Line>,
    /// Je Block der Platz seiner ersten Zeile.
    first: Vec<u32>,
    /// Schranke in den oberen 32 Bit, Platz in den unteren; absteigend.
    pub rows: Vec<u64>,
    /// Eine Einheit der ganzzahligen Schranke in Punkten.
    unit: f32,
}

impl Shortlist {
    /// Schranke einer Zeile aus `rows` in Punkten.
    pub fn bound(&self, row: u64) -> f32 {
        (row >> 32) as f32 * self.unit
    }
}

#[derive(Default)]
pub struct Slab {
    pub lex: Lexicon,
    strips: Vec<Strip>,
    by_key: HashTable<u32>,
    hasher: RandomState,
    /// Freie Plätze je Klasse und ihr Streifen, der noch wächst.
    free: [Vec<u32>; CLASSES.len()],
    open: [Option<u32>; CLASSES.len()],
    buf: (Vec<u32>, Vec<u32>),
    /// Kleinste und höchste `seq`, die es hier je gab.
    seqs: Option<(u64, u64)>,
}

impl std::fmt::Debug for Slab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Slab({} Texte)", self.lex.docs())
    }
}

fn class_of(words: usize) -> usize {
    CLASSES.partition_point(|&c| usize::from(c) <= words) - 1
}

/// Streifen, Block darin, Zeile darin.
fn locate(slot: u32) -> (usize, usize, usize) {
    let slot = slot as usize;
    (slot / STRIP, slot % STRIP / DOCS, slot % DOCS)
}

fn tf_part(tf: f32, norm: f32) -> f32 {
    tf * (K1 + 1.0) / (tf + norm) + DELTA
}

impl Slab {
    pub fn at(&self, slot: u32) -> (&Block, &Row) {
        let (s, l, i) = locate(slot);
        let b = &self.strips[s].blocks[l];
        (b, &b.rows[i])
    }

    fn find(&self, key: &str) -> Option<u32> {
        let same = |&s: &u32| {
            let (b, r) = self.at(s);
            b.key(r) == key
        };
        self.by_key.find(self.hasher.hash_one(key), same).copied()
    }

    /// `seq` der Zeile, zu der der Text gehört.
    pub fn seq_of(&self, key: &str) -> Option<u64> {
        self.find(key).map(|s| self.at(s).1.seq)
    }

    /// Belegter Speicher.
    pub fn bytes(&self) -> usize {
        self.strips.iter().map(Strip::bytes).sum::<usize>()
            + self.lex.bytes()
            + self.by_key.capacity() * 8 / 7 * 5
            + self.free.iter().map(|f| f.capacity() * 4).sum::<usize>()
            + (self.buf.0.capacity() + self.buf.1.capacity()) * 4
    }

    /// Höchstens so viel Speicher braucht [`Slab::set`] für einen neuen Text zusätzlich.
    pub fn need(&self, key: usize, text: &Words) -> usize {
        let words = text.len() * 4;
        // Zwischenpuffer, Wortlisten, Verzeichnis der Schlüssel, freie Plätze.
        let buffers = [&self.buf.0, &self.buf.1].map(|b| if b.capacity() < text.len() { 2 * words + 64 } else { 0 });
        let tight = self.by_key.capacity() - self.by_key.len() < 1;
        let index = if tight { self.by_key.capacity() * 6 + 64 } else { 0 };
        let freed = self.free.iter().map(|f| f.capacity() * 4 + 16).max().unwrap_or(0);
        let mut n = 4 * size_of::<Block>() + 2 * words + self.lex.growth(text.len());
        n += buffers[0] + buffers[1] + index + freed;
        let class = class_of(text.len());
        let open = self.open[class].map(|s| &self.strips[s as usize]).filter(|s| !s.full());
        let line = size_of::<Line>();
        n += match open {
            _ if !self.free[class].is_empty() => 0,
            Some(s) if s.lanes < LANES && s.blocks.len() == s.lanes && s.blocks[s.lanes - 1].rows.len() == DOCS => {
                size_of_val(&s.columns[..])
            }
            Some(_) => 0,
            None => WIDTH[class] * line + size_of::<Strip>(),
        };
        // Größter Block: ein Viertel mehr als belegt.
        let last = open.and_then(|s| s.blocks.last());
        n + key + last.map_or(0, |b| b.bytes() / 4) + 2 * size_of::<Row>()
    }

    /// Platz der Zeile in der Zeitfolge aller Texte, 0..`docs`: aus der `seq`, denn Plätze werden wieder vergeben.
    pub fn place(&self, seq: u64) -> u32 {
        let (first, last) = self.seqs.unwrap_or_default();
        let span = u128::from(last - first) + 1;
        (u128::from(seq.saturating_sub(first)) * u128::from(self.lex.docs()) / span) as u32
    }

    pub fn remove(&mut self, key: &str) {
        let Some(slot) = self.find(key) else { return };
        if self.by_key.len() == 1 {
            // Der letzte Text: nichts von ihm bleibt, auch kein Speicher.
            *self = Slab::default();
            return;
        }
        if let Ok(e) = self.by_key.find_entry(self.hasher.hash_one(key), |&s| s == slot) {
            e.remove();
        }
        let (at, l, i) = locate(slot);
        let strip = &mut self.strips[at];
        let b = &mut strip.blocks[l];
        let r = std::mem::take(&mut b.rows[i]);
        self.lex.remove(b.set(&r), usize::from(r.n_seq));
        b.dead_words += usize::from(r.n_seq) + usize::from(r.n_set);
        b.dead_keys += usize::from(r.key_len);
        b.repack();
        strip.live[l].0[i / 64] &= !(1 << (i % 64));
        for c in strip.columns.iter_mut().skip(l).step_by(strip.lanes) {
            c.0[i / 64] &= !(1 << (i % 64));
        }
        self.free[strip.class].push(slot);
    }

    fn slot_for(&mut self, class: usize) -> u32 {
        if let Some(s) = self.free[class].pop() {
            return s;
        }
        let room = self.open[class].filter(|&s| !self.strips[s as usize].full());
        let s = room.unwrap_or_else(|| {
            self.strips.push(Strip::new(class));
            self.strips.len() as u32 - 1
        });
        self.open[class] = Some(s);
        let slot = s as usize * STRIP + self.strips[s as usize].push();
        u32::try_from(slot).expect("Slab voll")
    }

    /// Setzt den Text der Zeile. `key` hat höchstens 255 Byte.
    pub fn set(&mut self, key: &str, seq: u64, text: &Words) {
        self.remove(key);
        let class = class_of(text.len());
        let (first, last) = self.seqs.unwrap_or((seq, seq));
        self.seqs = Some((first.min(seq), last.max(seq)));
        let slot = self.slot_for(class);
        let (words, set) = &mut self.buf;
        self.lex.add(text, words, set);
        let (at, l, i) = locate(slot);
        let strip = &mut self.strips[at];
        let b = &mut strip.blocks[l];
        b.rows[i] = Row {
            seq,
            words_at: b.words.len() as u32,
            key_at: b.keys.len() as u32,
            // `Words` hält höchstens 16 384 Wörter.
            n_seq: words.len() as u16,
            n_set: set.len() as u16,
            key_len: key.len() as u8,
            shape: text.shape,
        };
        let more = make_room(b.words.len(), b.words.capacity(), words.len() + set.len());
        b.words.reserve_exact(more);
        b.words.extend_from_slice(words);
        b.words.extend_from_slice(set);
        b.keys
            .reserve_exact(make_room(b.keys.len(), b.keys.capacity(), key.len()));
        b.keys.push_str(key);
        strip.live[l].0[i / 64] |= 1 << (i % 64);
        words.sort_unstable();
        for run in words.chunk_by(|a, b| a == b) {
            let hash = self.lex.hash_of(run[0]);
            for &level in LEVELS.iter().filter(|l| run.len() >= **l) {
                for c in columns(hash, level) {
                    strip.columns[c % WIDTH[class] * strip.lanes + l].0[i / 64] |= 1 << (i % 64);
                }
            }
        }
        let Slab {
            by_key, hasher, strips, ..
        } = self;
        by_key.insert_unique(hasher.hash_one(key), slot, |&s| {
            let (s, l, i) = locate(s);
            let b = &strips[s].blocks[l];
            hasher.hash_one(b.key(&b.rows[i]))
        });
    }

    /// Rechnet für jede Zeile eine obere Schranke ihrer BM25+-Punkte aus. [`cut`] liest die höchsten aus.
    pub fn bounds(&self, terms: &[Term], s: &mut Shortlist) {
        s.rows.clear();
        let blocks = self.strips.iter().map(|s| s.blocks.len()).sum();
        s.planes.clear();
        s.planes.resize(blocks, [Line::default(); PLANES]);
        s.first.clear();
        s.live.clear();
        for (i, strip) in self.strips.iter().enumerate() {
            let live = &strip.live[..strip.blocks.len()];
            s.live.extend_from_slice(live);
            s.first.extend((0..live.len()).map(|l| (i * STRIP + l * DOCS) as u32));
        }
        let most: f32 = terms.iter().map(|t| t.idf * (K1 + 1.0 + DELTA)).sum();
        if most <= 0.0 {
            return;
        }
        // Aufgerundet wird je Spaltenpaar um weniger als eins: so läuft die Summe nie über.
        let per_point = ((1 << PLANES) - 1 - LEVELS.len() * MAX_TERMS.min(terms.len())) as f32 / most;
        s.unit = 1.0 / per_point;
        // Gewichte je Klasse, sonst gleiche Spalten.
        let mean = self.lex.mean_words();
        let mut tests = [Test::default(); LEVELS.len() * MAX_TERMS];
        for (t, tests) in terms.iter().zip(tests.chunks_exact_mut(LEVELS.len())) {
            let hash = self.lex.hash_of(t.id);
            // Falsche Treffer sollen seltener sein als echte: jede Spalte lässt rund ein Viertel durch.
            let rare = 4.0 * self.lex.docs() as f32 / t.df.max(1) as f32;
            let read = (rare.log2() / 2.0).ceil().clamp(1.0, PER_WORD as f32) as usize;
            // Was die höheren Stufen eines häufigen Wortes ausmachen, lohnt das Lesen nicht: es zählt gleich mit.
            let flat = t.idf * per_point * (K1 + 1.0) < FOLD;
            for (l, test) in tests.iter_mut().enumerate() {
                test.columns = columns(hash, LEVELS[l]);
                // Ab der zweiten Stufe ist die Maske schon eng: zwei Spalten genügen.
                test.read = if l == 0 { read } else { read.min(2) };
                for (w, &shortest) in test.weight.iter_mut().zip(&CLASSES) {
                    let norm = K1 * (1.0 - B + B * f32::from(shortest) / mean);
                    // Höchster Beitrag bis vor die nächste Stufe, abzüglich dessen, was die Stufen davor zählen.
                    let top = |l: usize| match LEVELS.get(l + 1) {
                        Some(&next) => tf_part((next - 1) as f32, norm),
                        None => K1 + 1.0 + DELTA,
                    };
                    let gain = match l {
                        0 if flat => K1 + 1.0 + DELTA,
                        0 => top(0),
                        _ if flat => 0.0,
                        _ => top(l) - top(l - 1),
                    };
                    *w = (t.idf * gain * per_point * (1.0 + 1e-6)).ceil() as u16;
                }
            }
        }
        let tests = &tests[..LEVELS.len() * terms.len()];
        let mut planes = &mut s.planes[..];
        for strip in &self.strips {
            let n = strip.blocks.len();
            let here;
            (here, planes) = planes.split_at_mut(n);
            for word in tests.chunks_exact(LEVELS.len()) {
                // Wer eine Stufe erreicht, hat auch die davor: jede engt die nächste ein.
                let mut mask = strip.live;
                for t in word.iter().filter(|t| t.weight[strip.class] > 0) {
                    for &c in &t.columns[..t.read] {
                        for (m, line) in mask[..n].iter_mut().zip(strip.column(c)) {
                            (0..8).for_each(|i| m.0[i] &= line.0[i]);
                        }
                    }
                    let mut any = false;
                    for (m, planes) in mask[..n].iter().zip(here.iter_mut()).filter(|(m, _)| m.0 != [0; 8]) {
                        add(planes, m, t.weight[strip.class]);
                        any = true;
                    }
                    if !any {
                        break;
                    }
                }
            }
        }
    }
}

/// Schreibt mindestens `want` Zeilen mit den höchsten Schranken nach `s.rows`, höchste zuerst; bei Gleichstand an der
/// Grenze sind es mehr, höchstens aber `2 * want`. Keine andere Zeile hat eine höhere Schranke als die letzte. Weniger
/// als `want` sind es nur, wenn keine weitere ein Wort der Frage enthält.
///
/// Die Schwelle entsteht Bit für Bit, vom höchsten an: erst danach werden Zeilen einzeln angefasst.
pub fn cut(want: usize, s: &mut Shortlist) {
    s.rows.clear();
    s.split.clear();
    s.split.extend(s.live.iter().map(|&l| (l, Line::default())));
    let mut above = 0;
    for p in (0..PLANES).rev() {
        let n: usize = s
            .split
            .iter()
            .zip(&s.planes)
            .map(|((eq, _), planes)| Line(std::array::from_fn(|i| eq.0[i] & planes[p].0[i])).ones())
            .sum();
        let enough = above + n >= want;
        above += if enough { 0 } else { n };
        for ((eq, over), planes) in s.split.iter_mut().zip(&s.planes) {
            for i in 0..8 {
                let x = eq.0[i] & planes[p].0[i];
                if enough {
                    eq.0[i] = x;
                } else {
                    over.0[i] |= x;
                    eq.0[i] &= !x;
                }
            }
        }
    }
    for tied in [false, true] {
        for (((eq, over), planes), first) in s.split.iter().zip(&s.planes).zip(&s.first) {
            let from = if tied { eq } else { over };
            for (i, &word) in from.0.iter().enumerate() {
                let mut left = word;
                while left != 0 {
                    let bit = left.trailing_zeros();
                    left &= left - 1;
                    let bound = planes
                        .iter()
                        .enumerate()
                        .fold(0, |v, (p, l)| v | (l.0[i] >> bit & 1) << p);
                    if bound > 0 && s.rows.len() < 2 * want {
                        s.rows.push(bound << 32 | u64::from(first + i as u32 * 64 + bit));
                    }
                }
            }
        }
    }
    s.rows.sort_unstable_by(|a, b| b.cmp(a));
}

/// Zählt `weight` bei allen Zeilen dazu, die in `mask` stehen: ein Addierer über 512 Zeilen zugleich.
#[inline]
fn add(planes: &mut [Line; PLANES], mask: &Line, weight: u16) {
    if weight == 0 {
        return;
    }
    let mut carry = Line::default();
    let top = weight.ilog2() as usize;
    for (p, plane) in planes.iter_mut().enumerate().skip(weight.trailing_zeros() as usize) {
        if weight >> p & 1 == 1 {
            for i in 0..8 {
                let (a, b, c) = (plane.0[i], mask.0[i], carry.0[i]);
                plane.0[i] = a ^ b ^ c;
                carry.0[i] = a & b | c & (a ^ b);
            }
        } else {
            if p > top && carry.0 == [0; 8] {
                break;
            }
            for i in 0..8 {
                let (a, c) = (plane.0[i], carry.0[i]);
                plane.0[i] = a ^ c;
                carry.0[i] = a & c;
            }
        }
    }
}

/// Plätze der Tabelle in [`Exact`].
const SLOTS: usize = 4096;

/// BM25+ genau, mit denselben Zahlen wie `cortex-index`. Vorbereitet für eine Frage.
pub struct Exact<'a> {
    terms: &'a [Term],
    ids: [u32; 128],
    /// Streuwert einer Wortnummer -> 1 + Platz in der Frage. `mult` ist so gewählt, dass keine zwei zusammenfallen.
    place: [u8; SLOTS],
    mult: u32,
    mean: f32,
}

impl<'a> Exact<'a> {
    pub fn new(terms: &'a [Term], mean: f32) -> Self {
        let mut e = Exact {
            terms,
            ids: [u32::MAX; 128],
            place: [0; SLOTS],
            mult: 1,
            mean,
        };
        for (id, t) in e.ids[1..].iter_mut().zip(terms) {
            *id = t.id;
        }
        // Verschiedene Nummern fallen je Versuch mit höchstens 40 % zusammen (64 Wörter); üblich ist ein Versuch.
        let mut mult = 0x9E37_79B1u32;
        while !e.fill(mult) {
            mult = mult.wrapping_mul(0x0019_660D) | 1;
        }
        e.mult = mult;
        e
    }

    fn slot(id: u32, mult: u32) -> usize {
        (id.wrapping_mul(mult) >> 20) as usize
    }

    fn fill(&mut self, mult: u32) -> bool {
        self.place.fill(0);
        self.terms.iter().enumerate().all(|(i, t)| {
            let p = &mut self.place[Self::slot(t.id, mult)];
            std::mem::replace(p, i as u8 + 1) == 0
        })
    }

    pub fn score(&self, words: &[u32]) -> f32 {
        let mut tf = [0u32; 128];
        for words in words.chunks(256) {
            // Erst die Treffer sammeln, dann zählen: ohne Sprung, und ohne dass jedes Wort auf das vorige wartet.
            let (mut found, mut n) = ([0u8; 256], 0usize);
            for &w in words {
                let i = self.place[Self::slot(w, self.mult)] & 127;
                found[n & 255] = i;
                n += usize::from(self.ids[usize::from(i)] == w);
            }
            found[..n].iter().for_each(|&i| tf[usize::from(i)] += 1);
        }
        let norm = K1 * (1.0 - B + B * words.len() as f32 / self.mean);
        let mut score = 0.0;
        for (t, &tf) in self.terms.iter().zip(&tf[1..]) {
            if tf > 0 {
                score += t.idf * tf_part(tf as f32, norm);
            }
        }
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn words(ids: &[u32]) -> Words {
        let text: Vec<String> = ids.iter().map(|i| format!("w{i}")).collect();
        Words::of(&text.join(" ")).unwrap()
    }

    fn terms(slab: &Slab, query: &str) -> Vec<Term> {
        let mut ben = cortex_ltr::stored::BenScratch::new();
        ben.question(&slab.lex, query);
        let n = slab.lex.docs() as f32;
        let idf = |df: u32| ((n + 1.0) / df as f32).ln();
        ben.terms(&slab.lex)
            .map(|t| Term {
                id: t.id,
                df: t.df,
                idf: idf(t.df),
            })
            .collect()
    }

    /// Jede Zeile mit Treffer steht in der Liste, und keine Schranke liegt unter den genauen Punkten.
    fn check(slab: &Slab, query: &str) {
        let terms = terms(slab, query);
        let mut list = Shortlist::default();
        slab.bounds(&terms, &mut list);
        cut(usize::MAX / 2, &mut list);
        let exact = Exact::new(&terms, slab.lex.mean_words());
        let bounds: std::collections::HashMap<u32, f32> =
            list.rows.iter().map(|&x| (x as u32, list.bound(x))).collect();
        assert_eq!(bounds.len(), list.rows.len(), "keine Zeile doppelt");
        for &slot in slab.by_key.iter() {
            let (b, r) = slab.at(slot);
            let score = exact.score(b.seq(r));
            let bound = bounds.get(&slot).copied().unwrap_or(0.0);
            assert!(bound >= score, "Schranke {bound} unter {score} für {}", b.key(r));
        }
        // Jeder kürzere Schnitt ist der Anfang derselben Ordnung.
        let all: Vec<u64> = list.rows.iter().map(|x| x >> 32).collect();
        for want in [1, 7, 60, 512] {
            cut(want, &mut list);
            assert!(list.rows.len() >= want.min(all.len()) && list.rows.len() <= 2 * want);
            assert!(list
                .rows
                .iter()
                .map(|x| x >> 32)
                .eq(all[..list.rows.len()].iter().copied()));
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(150))]

        #[test]
        fn the_bound_never_lies_below_the_score(
            docs in prop::collection::vec(prop::collection::vec(0u32..60, 0..90), 1..120),
            gone in prop::collection::vec(0usize..120, 0..40),
            query in prop::collection::vec(0u32..70, 0..80),
        ) {
            let mut slab = Slab::default();
            for (i, d) in docs.iter().enumerate() {
                slab.set(&format!("k{i}"), i as u64 + 1, &words(d));
            }
            for g in gone {
                slab.remove(&format!("k{g}"));
            }
            let q: Vec<String> = query.iter().map(|i| format!("w{i}")).collect();
            check(&slab, &q.join(" "));
        }
    }

    /// Mehr Zeilen, als ein Streifen fasst: er verdoppelt sich bis zur Grenze, dann kommt der nächste.
    #[test]
    fn strips_grow_and_stay_aligned() {
        let mut slab = Slab::default();
        for i in 0..STRIP as u32 + 700 {
            slab.set(
                &format!("k{i}"),
                u64::from(i) + 1,
                &words(&[i % 97, i % 89 + 100, i, 5]),
            );
        }
        assert_eq!(slab.strips.iter().map(|s| s.lanes).collect::<Vec<_>>(), [LANES, 2]);
        for s in &slab.strips {
            assert_eq!(s.columns.as_ptr() as usize % 64, 0);
        }
        for q in ["w5", "w3 w104", "w8191 w42", "w8800", "w99999"] {
            check(&slab, q);
        }
    }

    /// Ersetzen und Löschen: Speicher bleibt begrenzt, freie Plätze werden wieder benutzt, am Ende ist alles weg.
    #[test]
    fn churn_reuses_space() {
        let mut slab = Slab::default();
        let text = |i: u32, round: u32| -> Vec<u32> { (0..20 + (i * 7 + round) % 30).map(|w| w * i + round).collect() };
        for i in 0..2_000 {
            slab.set(&format!("k{i}"), u64::from(i) + 1, &words(&text(i, 0)));
        }
        let before = slab.bytes();
        for round in 1..12 {
            for i in 0..2_000 {
                slab.set(&format!("k{i}"), u64::from(round * 2_000 + i), &words(&text(i, round)));
            }
        }
        assert!(slab.bytes() < before * 2, "{} statt {before}", slab.bytes());
        check(&slab, "w3 w40 w77");
        (0..2_000).for_each(|i| slab.remove(&format!("k{i}")));
        assert_eq!((slab.lex.docs(), slab.lex.terms(), slab.strips.len()), (0, 0, 0));
        assert_eq!(slab.bytes(), 0);
    }

    /// Die Vormerkung vor dem Schreiben deckt, was dann wirklich dazukommt.
    #[test]
    fn need_covers_the_growth() {
        let mut slab = Slab::default();
        for i in 0..6_000u32 {
            let text = words(&(0..i % 45).map(|w| w * 31 + i).collect::<Vec<_>>());
            let key = format!("k{i}");
            let (need, before) = (slab.need(key.len(), &text), slab.bytes());
            slab.set(&key, u64::from(i) + 1, &text);
            let grown = slab.bytes() - before;
            assert!(grown <= need, "Zeile {i}: {grown} statt höchstens {need}");
        }
    }
}
