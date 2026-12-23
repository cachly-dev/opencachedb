//! BM25+ mit Block-Max WAND ueber kompakte Posting-Bloecke.
//!
//! # Layout
//!
//! Jede Posting-Liste (nach Dokument-Id sortiert) zerfaellt in Bloecke zu
//! [`BLOCK`] = 128 Eintraegen. Die Blockkoepfe liegen spaltenweise in vier
//! flachen Feldern, damit das Ueberspringen nur Kopfdaten beruehrt:
//!
//! | Feld | Typ | Inhalt |
//! |---|---|---|
//! | `blk_last` | `u32` | letzte Dokument-Id des Blocks (Sprungziel) |
//! | `blk_max` | `f32` | groesster BM25+-Beitrag eines Eintrags im Block |
//! | `blk_off` | `u32` | Byte-Versatz der Nutzdaten in `data` |
//! | `blk_meta` | `u32` | Bit 0..7 Anzahl-1, Bit 7 Bitmap-Block, 8..14 Breite Ids, 14..20 Breite tf |
//!
//! Nutzdaten eines Blocks, `base` = letzte Id des Vorgaengerblocks + 1 (0 im
//! ersten Block der Liste):
//!
//! * **gepackt**: Luecken `id[i] - id[i-1] - 1` (bzw. `id[0] - base`) mit fester
//!   Bitbreite, danach `tf - 1` mit fester Bitbreite;
//! * **Bitmap** (Roaring-Prinzip fuer dichte Bloecke, gewaehlt, wenn kleiner):
//!   ein Bit je Id in `[base, last]`, danach `tf - 1` gepackt.
//!
//! # Auswertung
//!
//! * [`Strategy::Wand`]: Block-Max WAND (Ding & Suel 2011), Dokument fuer
//!   Dokument. Pivot aus den globalen Term-Maxima, zweite Schranke aus den
//!   Blockmaxima (nur Kopfdaten), Sprung bis hinter das naechste Blockende.
//! * [`Strategy::Windowed`]: fuer dichte Anfragen (jeder Term in >= 1 % der
//!   Dokumente). Fenster zu [`WINDOW`] Ids, Schranke je 64er-Teilfenster aus
//!   denselben Blockmaxima, MaxScore-Teilung je Fenster, Akkumulation term-weise
//!   in L1-Spuren. Dort zahlt WAND je Dokument die Pivot-Schleife, ohne viel
//!   zu ueberspringen.
//! * [`Strategy::Auto`] waehlt nach [`Bm25Searcher::DENSE_MIN_DF`].
//!
//! # Exaktheit
//!
//! Beitrag und Blockmaximum entstehen aus derselben Funktion
//! ([`Bm25Index::score`]), die Summe eines Dokuments wird immer in der
//! Reihenfolge der Anfrage-Terme gebildet (wie im erschoepfenden Lauf). Die
//! Schranken werden vor dem Vergleich mit einem Rundungszuschlag
//! `1 + (2n + 2)·eps` aufgerundet, damit eine andere Summationsreihenfolge
//! nie ein echtes Top-k-Dokument verwirft. Gleichstand: kleinere Id gewinnt.
//! Ergebnis beider Strategien: bitgleich zu [`Bm25Index::exhaustive`].

use crate::bitpack::{self, PAD};
pub use crate::topk::Hit;
use crate::topk::{sort_hits, TopK};

/// Eintraege je Posting-Block.
pub const BLOCK: usize = 128;
/// Hoechstens so viele verschiedene Terme je Anfrage (weitere werden ignoriert).
pub const MAX_QUERY_TERMS: usize = 64;
const END: u32 = u32::MAX;
const KIND_BITMAP: u32 = 1 << 7;
/// Fenstergroesse des dichten Pfads (Dokument-Ids); je Anfrage-Term eine Spur
/// zu 4 KiB, bei bis zu ~10 Termen liegt alles in L1 (gemessen besser als 2048/4096).
pub const WINDOW: usize = 1024;
/// Teilfenster, fuer das der dichte Pfad eine eigene Schranke bildet (64 je Fenster).
pub const SUB: usize = 64;
// Der dichte Pfad liest "Teilfenster s hat Kandidaten" direkt aus `touched[s]`.
const _: () = assert!(SUB == 64 && WINDOW / SUB <= 64);

/// Auswertungsstrategie. Beide sind exakt (bitgleich zum Referenzlauf).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    /// Waehlt je Anfrage nach [`Bm25Searcher::DENSE_MIN_DF`].
    Auto,
    /// Block-Max WAND, Dokument fuer Dokument.
    Wand,
    /// Fensterweise: Schranke aus Blockmaxima je Teilfenster zu [`SUB`] Ids,
    /// ueberlebende Teilfenster term-weise in einen L1-Akkumulator.
    Windowed,
}

/// BM25+ (Lv & Zhai 2011): `idf * (tf (k1+1) / (tf + k1 (1 - b + b dl/avgdl)) + delta)`,
/// `idf = ln((N + 1) / df)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bm25Params {
    pub k1: f32,
    pub b: f32,
    pub delta: f32,
}

impl Default for Bm25Params {
    fn default() -> Self {
        Bm25Params {
            k1: 1.2,
            b: 0.75,
            delta: 1.0,
        }
    }
}

#[derive(Clone, Copy, Default, Debug)]
struct TermInfo {
    first_block: u32,
    end_block: u32,
    df: u32,
    idf: f32,
    max_score: f32,
}

/// Sammelt Dokumente (als Term-Ids) und baut daraus einen [`Bm25Index`].
#[derive(Default)]
pub struct Bm25Builder {
    postings: Vec<Vec<(u32, u32)>>,
    doc_lens: Vec<u32>,
    scratch: Vec<u32>,
}

impl Bm25Builder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Fuegt ein Dokument hinzu und liefert seine Id (fortlaufend ab 0).
    /// Die Laenge des Dokuments ist `terms.len()`.
    pub fn add_doc(&mut self, terms: &[u32]) -> u32 {
        let doc = self.doc_lens.len() as u32;
        assert!(doc < END, "zu viele Dokumente");
        self.doc_lens.push(terms.len() as u32);
        self.scratch.clear();
        self.scratch.extend_from_slice(terms);
        self.scratch.sort_unstable();
        let mut i = 0;
        while i < self.scratch.len() {
            let t = self.scratch[i];
            let mut j = i + 1;
            while j < self.scratch.len() && self.scratch[j] == t {
                j += 1;
            }
            let t = t as usize;
            if self.postings.len() <= t {
                self.postings.resize_with(t + 1, Vec::new);
            }
            self.postings[t].push((doc, (j - i) as u32));
            i = j;
        }
        doc
    }

    pub fn build(self, params: Bm25Params) -> Bm25Index {
        let n = self.doc_lens.len();
        let total: u64 = self.doc_lens.iter().map(|&l| l as u64).sum();
        let avgdl = if total == 0 {
            1.0
        } else {
            (total as f64 / n as f64) as f32
        };
        let norms: Vec<f32> = self
            .doc_lens
            .iter()
            .map(|&dl| params.k1 * (1.0 - params.b + params.b * dl as f32 / avgdl))
            .collect();
        let mut idx = Bm25Index {
            params,
            k1p1: params.k1 + 1.0,
            n_docs: n as u32,
            avgdl,
            norms,
            terms: vec![TermInfo::default(); self.postings.len()],
            blk_last: Vec::new(),
            blk_max: Vec::new(),
            blk_off: Vec::new(),
            blk_meta: Vec::new(),
            data: Vec::new(),
        };
        let mut deltas: Vec<u32> = Vec::with_capacity(BLOCK);
        let mut tfm1: Vec<u32> = Vec::with_capacity(BLOCK);
        for (t, list) in self.postings.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let idf = ((n as f32 + 1.0) / list.len() as f32).ln();
            let first_block = idx.blk_last.len() as u32;
            let mut prev: Option<u32> = None;
            let mut term_max = 0.0f32;
            for chunk in list.chunks(BLOCK) {
                let base = prev.map_or(0, |p| p + 1);
                deltas.clear();
                tfm1.clear();
                let mut last_doc = base;
                let mut block_max = 0.0f32;
                for (i, &(d, tf)) in chunk.iter().enumerate() {
                    deltas.push(if i == 0 { d - base } else { d - last_doc - 1 });
                    tfm1.push(tf - 1);
                    last_doc = d;
                    block_max = block_max.max(idx.score(idf, tf, d));
                }
                let wd = bitpack::width(deltas.iter().copied().max().unwrap_or(0));
                let wt = bitpack::width(tfm1.iter().copied().max().unwrap_or(0));
                let span = (last_doc - base) as usize + 1;
                let bitmap_bytes = span.div_ceil(8);
                let off = idx.data.len();
                let mut meta = (chunk.len() as u32 - 1) | (wd << 8) | (wt << 14);
                if bitmap_bytes < bitpack::bytes(chunk.len(), wd) {
                    meta |= KIND_BITMAP;
                    idx.data.resize(off + bitmap_bytes, 0);
                    for &(d, _) in chunk {
                        let r = (d - base) as usize;
                        idx.data[off + (r >> 3)] |= 1 << (r & 7);
                    }
                } else {
                    bitpack::pack(&deltas, wd, &mut idx.data);
                }
                bitpack::pack(&tfm1, wt, &mut idx.data);
                idx.blk_last.push(last_doc);
                idx.blk_max.push(block_max);
                idx.blk_off.push(u32::try_from(off).expect("Postings > 4 GiB"));
                idx.blk_meta.push(meta);
                term_max = term_max.max(block_max);
                prev = Some(last_doc);
            }
            idx.terms[t] = TermInfo {
                first_block,
                end_block: idx.blk_last.len() as u32,
                df: list.len() as u32,
                idf,
                max_score: term_max,
            };
        }
        idx.data.extend_from_slice(&[0; PAD]);
        idx
    }
}

/// Unveraenderlicher BM25+-Index (siehe Modul-Doku fuer das Layout).
pub struct Bm25Index {
    params: Bm25Params,
    k1p1: f32,
    n_docs: u32,
    avgdl: f32,
    norms: Vec<f32>,
    terms: Vec<TermInfo>,
    blk_last: Vec<u32>,
    blk_max: Vec<f32>,
    blk_off: Vec<u32>,
    blk_meta: Vec<u32>,
    data: Vec<u8>,
}

impl Bm25Index {
    pub fn n_docs(&self) -> u32 {
        self.n_docs
    }

    pub fn avgdl(&self) -> f32 {
        self.avgdl
    }

    pub fn params(&self) -> Bm25Params {
        self.params
    }

    /// Dokumentfrequenz eines Terms (0, wenn unbekannt).
    pub fn df(&self, term: u32) -> u32 {
        self.terms.get(term as usize).map_or(0, |t| t.df)
    }

    /// Anzahl Posting-Bloecke insgesamt.
    pub fn n_blocks(&self) -> usize {
        self.blk_last.len()
    }

    /// Anzahl Bitmap-Bloecke (dichte Listen).
    pub fn n_bitmap_blocks(&self) -> usize {
        self.blk_meta.iter().filter(|&&m| m & KIND_BITMAP != 0).count()
    }

    /// Byte fuer Postings: Nutzdaten plus Blockkoepfe (16 Byte je Block).
    pub fn postings_bytes(&self) -> usize {
        self.data.len() + self.blk_last.len() * 16
    }

    /// Der BM25+-Beitrag eines Terms mit `idf` und Haeufigkeit `tf` in `doc`.
    /// Einzige Stelle, an der gerechnet wird: Suche, Blockmaxima und
    /// Referenzlauf benutzen sie alle.
    #[inline]
    pub fn score(&self, idf: f32, tf: u32, doc: u32) -> f32 {
        let tf = tf as f32;
        idf * (tf * self.k1p1 / (tf + self.norms[doc as usize]) + self.params.delta)
    }

    /// Dekodierte Posting-Liste `(doc, tf)` eines Terms (fuer Tests und Export).
    pub fn postings(&self, term: u32) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        let Some(ti) = self.terms.get(term as usize) else {
            return out;
        };
        let mut docs = [0u32; BLOCK];
        let mut tfs = [0u32; BLOCK];
        for b in ti.first_block..ti.end_block {
            let n = self.decode_block(b as usize, self.base(ti, b), &mut docs, &mut tfs);
            out.extend(docs[..n].iter().copied().zip(tfs[..n].iter().copied()));
        }
        out
    }

    #[inline]
    fn base(&self, ti: &TermInfo, b: u32) -> u32 {
        if b > ti.first_block {
            self.blk_last[b as usize - 1] + 1
        } else {
            0
        }
    }

    /// Dekodiert Block `b` in `docs`/`tfs`; liefert die Anzahl.
    fn decode_block(&self, b: usize, base: u32, docs: &mut [u32; BLOCK], tfs: &mut [u32; BLOCK]) -> usize {
        let meta = self.blk_meta[b];
        let n = (meta & 0x7f) as usize + 1;
        let wd = (meta >> 8) & 0x3f;
        let wt = (meta >> 14) & 0x3f;
        let off = self.blk_off[b] as usize;
        let tf_off;
        if meta & KIND_BITMAP != 0 {
            let span = (self.blk_last[b] - base) as usize + 1;
            let bytes = span.div_ceil(8);
            let mut k = 0;
            for (wi, chunk) in self.data[off..off + bytes].chunks(8).enumerate() {
                let mut win = [0u8; 8];
                win[..chunk.len()].copy_from_slice(chunk);
                let mut w = u64::from_le_bytes(win);
                while w != 0 {
                    docs[k] = base + (wi * 64) as u32 + w.trailing_zeros();
                    k += 1;
                    w &= w - 1;
                }
            }
            debug_assert_eq!(k, n);
            tf_off = off + bytes;
        } else {
            bitpack::unpack(&self.data[off..], wd, &mut docs[..n]);
            let mut cur = base.wrapping_sub(1);
            for d in docs[..n].iter_mut() {
                cur = cur.wrapping_add(*d).wrapping_add(1);
                *d = cur;
            }
            tf_off = off + bitpack::bytes(n, wd);
        }
        bitpack::unpack(&self.data[tf_off..], wt, &mut tfs[..n]);
        for t in tfs[..n].iter_mut() {
            *t += 1;
        }
        n
    }

    /// Bereitet eine Anfrage vor: unbekannte Terme fallen weg, Duplikate
    /// zaehlen einmal, hoechstens [`MAX_QUERY_TERMS`] Terme (die ersten).
    fn prepare_query(&self, query: &[u32], out: &mut [u32; MAX_QUERY_TERMS]) -> usize {
        let mut n = 0;
        for &t in query {
            if self.df(t) == 0 || out[..n].contains(&t) {
                continue;
            }
            out[n] = t;
            n += 1;
            if n == MAX_QUERY_TERMS {
                break;
            }
        }
        n
    }

    /// Erschoepfender Referenzlauf (term-at-a-time ueber alle Postings).
    /// Langsam und allozierend; Massstab fuer die Exaktheit von
    /// [`Bm25Searcher::search`].
    pub fn exhaustive(&self, query: &[u32], k: usize, out: &mut Vec<Hit>) {
        out.clear();
        let mut q = [0u32; MAX_QUERY_TERMS];
        let nq = self.prepare_query(query, &mut q);
        let mut acc = vec![0.0f32; self.n_docs as usize];
        let mut touched = vec![false; self.n_docs as usize];
        for &t in &q[..nq] {
            let ti = self.terms[t as usize];
            for (d, tf) in self.postings(t) {
                acc[d as usize] += self.score(ti.idf, tf, d);
                touched[d as usize] = true;
            }
        }
        out.extend(touched.iter().enumerate().filter(|(_, &t)| t).map(|(d, _)| Hit {
            doc: d as u32,
            score: acc[d],
        }));
        sort_hits(out);
        out.truncate(k);
    }

    fn find_block(&self, lo: usize, end: usize, d: u32) -> usize {
        find_block(&self.blk_last, lo, end, d)
    }
}

/// Erster Index in `[lo, end)` mit `last[i] >= d`, sonst `end` (galoppierend).
#[inline]
fn find_block(last: &[u32], mut lo: usize, end: usize, d: u32) -> usize {
    if lo >= end || last[lo] >= d {
        return lo;
    }
    let mut step = 1;
    while lo + step < end && last[lo + step] < d {
        lo += step;
        step <<= 1;
    }
    let hi = (lo + step).min(end);
    lo + 1 + last[lo + 1..hi].partition_point(|&x| x < d)
}

struct Cursor {
    qpos: usize,
    first: u32,
    end: u32,
    /// Block, dessen Kopf zuletzt gelesen wurde (flach, ohne Dekodierung).
    hdr: u32,
    /// Block, der in `docs`/`tfs` dekodiert liegt.
    dec: u32,
    pos: usize,
    len: usize,
    doc: u32,
    idf: f32,
    max: f32,
    docs: [u32; BLOCK],
    tfs: [u32; BLOCK],
}

impl Cursor {
    fn empty() -> Self {
        Cursor {
            qpos: 0,
            first: 0,
            end: 0,
            hdr: 0,
            dec: 0,
            pos: 0,
            len: 0,
            doc: END,
            idf: 0.0,
            max: 0.0,
            docs: [0; BLOCK],
            tfs: [0; BLOCK],
        }
    }

    fn init(&mut self, idx: &Bm25Index, term: u32, qpos: usize) {
        let ti = idx.terms[term as usize];
        self.qpos = qpos;
        self.first = ti.first_block;
        self.end = ti.end_block;
        self.idf = ti.idf;
        self.max = ti.max_score;
        self.load(idx, ti.first_block);
        self.doc = self.docs[0];
    }

    #[inline]
    fn block_base(&self, idx: &Bm25Index, b: u32) -> u32 {
        if b > self.first {
            idx.blk_last[b as usize - 1] + 1
        } else {
            0
        }
    }

    #[inline]
    fn load(&mut self, idx: &Bm25Index, b: u32) {
        let base = self.block_base(idx, b);
        self.len = idx.decode_block(b as usize, base, &mut self.docs, &mut self.tfs);
        self.dec = b;
        self.hdr = b;
        self.pos = 0;
    }

    /// Kopf des Blocks, der `d` enthalten koennte, ohne zu dekodieren.
    /// Liefert dessen Blockmaximum (0, wenn die Liste vor `d` endet).
    #[inline]
    fn shallow(&mut self, idx: &Bm25Index, d: u32) -> f32 {
        self.hdr = idx.find_block(self.hdr.max(self.dec) as usize, self.end as usize, d) as u32;
        if self.hdr == self.end {
            0.0
        } else {
            idx.blk_max[self.hdr as usize]
        }
    }

    /// Letzte Id des Kopf-Blocks (`END`, wenn erschoepft).
    #[inline]
    fn hdr_last(&self, idx: &Bm25Index) -> u32 {
        if self.hdr == self.end {
            END
        } else {
            idx.blk_last[self.hdr as usize]
        }
    }

    #[inline]
    fn next(&mut self, idx: &Bm25Index) {
        self.pos += 1;
        if self.pos == self.len {
            if self.dec + 1 == self.end {
                self.doc = END;
                self.hdr = self.end;
                return;
            }
            self.load(idx, self.dec + 1);
        }
        self.doc = self.docs[self.pos];
        self.hdr = self.dec;
    }

    /// Erstes Posting mit Id `>= d`.
    #[inline]
    fn seek(&mut self, idx: &Bm25Index, d: u32) {
        if self.doc >= d {
            return;
        }
        // `hdr` darf als Startpunkt dienen, wenn der Block davor sicher vor `d` endet.
        let mut lo = self.dec as usize;
        if self.hdr > self.dec && idx.blk_last[self.hdr as usize - 1] < d {
            lo = self.hdr as usize;
        }
        let b = idx.find_block(lo, self.end as usize, d);
        if b == self.end as usize {
            self.doc = END;
            self.hdr = self.end;
            return;
        }
        let from = if b as u32 == self.dec {
            self.pos
        } else {
            self.load(idx, b as u32);
            0
        };
        let i = from + self.docs[from..self.len].partition_point(|&x| x < d);
        self.pos = i;
        self.doc = self.docs[i];
        self.hdr = self.dec;
    }
}

/// Wiederverwendbarer Sucher. Alle Arbeitspuffer liegen hier; nach dem
/// ersten Aufruf mit einem bestimmten `k` alloziert [`Self::search`] nichts mehr.
pub struct Bm25Searcher {
    cursors: Box<[Cursor]>,
    order: [usize; MAX_QUERY_TERMS],
    query: [u32; MAX_QUERY_TERMS],
    contrib: [f32; MAX_QUERY_TERMS],
    top: TopK,
    /// Zaehler der letzten Anfrage: vollstaendig bewertete Dokumente.
    pub last_evaluated: u64,
    /// Zaehler der letzten Anfrage: Durchlaeufe der Pivot-Schleife bzw.
    /// ausgewertete Fenster.
    pub last_iterations: u64,
    /// Strategie der letzten Anfrage.
    pub last_strategy: Strategy,
    /// Je Anfrage-Term eine Spur zu `WINDOW` Beitraegen (zusammen 1 MiB bei 64 Termen).
    lanes: Box<[f32]>,
    touched: [u64; WINDOW / 64],
    sub_max: Box<[[f32; WINDOW / SUB]; MAX_QUERY_TERMS]>,
}

impl Default for Bm25Searcher {
    fn default() -> Self {
        Self::new()
    }
}

impl Bm25Searcher {
    pub fn new() -> Self {
        Bm25Searcher {
            cursors: (0..MAX_QUERY_TERMS).map(|_| Cursor::empty()).collect(),
            order: [0; MAX_QUERY_TERMS],
            query: [0; MAX_QUERY_TERMS],
            contrib: [0.0; MAX_QUERY_TERMS],
            top: TopK::default(),
            last_evaluated: 0,
            last_iterations: 0,
            last_strategy: Strategy::Wand,
            lanes: vec![0.0; MAX_QUERY_TERMS * WINDOW].into_boxed_slice(),
            touched: [0; WINDOW / 64],
            sub_max: Box::new([[0.0; WINDOW / SUB]; MAX_QUERY_TERMS]),
        }
    }

    /// Ab diesem Anteil `df / N` des SELTENSTEN Anfrage-Terms waehlt
    /// [`Strategy::Auto`] den Fensterpfad: dann ueberspringt WAND kaum etwas,
    /// zahlt aber je Dokument die Pivot-Schleife. Gemessen in `tests/bench.rs`.
    pub const DENSE_MIN_DF: f32 = 0.01;

    /// Top-`k` nach BM25+. `out` wird geleert und sortiert gefuellt (Score
    /// absteigend, Id aufsteigend); bitgleich zu [`Bm25Index::exhaustive`].
    pub fn search(&mut self, idx: &Bm25Index, query: &[u32], k: usize, out: &mut Vec<Hit>) {
        self.search_with(idx, query, k, Strategy::Auto, out)
    }

    pub fn search_with(&mut self, idx: &Bm25Index, query: &[u32], k: usize, strategy: Strategy, out: &mut Vec<Hit>) {
        out.clear();
        self.last_evaluated = 0;
        self.last_iterations = 0;
        if k == 0 {
            return;
        }
        let nq = idx.prepare_query(query, &mut self.query);
        if nq == 0 {
            return;
        }
        let strategy = match strategy {
            Strategy::Auto => {
                let min_df = self.query[..nq].iter().map(|&t| idx.df(t)).min().unwrap_or(0);
                if min_df as f32 >= Self::DENSE_MIN_DF * idx.n_docs as f32 {
                    Strategy::Windowed
                } else {
                    Strategy::Wand
                }
            }
            s => s,
        };
        self.last_strategy = strategy;
        for i in 0..nq {
            self.cursors[i].init(idx, self.query[i], i);
            self.order[i] = i;
        }
        self.top.reset(k);
        if strategy == Strategy::Windowed {
            self.windowed(idx, nq);
        } else {
            self.wand(idx, nq);
        }
        self.top.sorted_into(out);
    }

    fn wand(&mut self, idx: &Bm25Index, nq: usize) {
        let slack = 1.0 + (2 * nq + 2) as f32 * f32::EPSILON;
        // Schwelle: Score des k-schlechtesten Treffers; -1, solange der Heap nicht voll ist
        // (BM25+-Beitraege sind immer > 0).
        let mut theta = -1.0f32;
        let cur = &mut self.cursors;
        let order = &mut self.order;
        loop {
            self.last_iterations += 1;
            // Insertion-Sort nach aktueller Id (nq <= 64, fast sortiert).
            for i in 1..nq {
                let mut j = i;
                while j > 0 && cur[order[j - 1]].doc > cur[order[j]].doc {
                    order.swap(j - 1, j);
                    j -= 1;
                }
            }
            // Pivot: erster Cursor, ab dem die globalen Maxima die Schwelle schlagen.
            let mut acc = 0.0f32;
            let mut pivot = None;
            for (i, &c) in order[..nq].iter().enumerate() {
                if cur[c].doc == END {
                    break;
                }
                acc += cur[c].max;
                if acc * slack > theta {
                    pivot = Some(i);
                    break;
                }
            }
            let Some(mut p) = pivot else { break };
            let d = cur[order[p]].doc;
            while p + 1 < nq && cur[order[p + 1]].doc == d {
                p += 1;
            }
            // Zweite, schaerfere Schranke aus den Blockmaxima (nur Koepfe gelesen).
            let mut bm = 0.0f32;
            for &c in &order[..=p] {
                bm += cur[c].shallow(idx, d);
            }
            if bm * slack > theta {
                if cur[order[0]].doc == d {
                    self.contrib[..nq].fill(0.0);
                    for &c in &order[..=p] {
                        let c = &cur[c];
                        self.contrib[c.qpos] = idx.score(c.idf, c.tfs[c.pos], d);
                    }
                    let mut s = 0.0f32;
                    for &x in &self.contrib[..nq] {
                        s += x;
                    }
                    self.last_evaluated += 1;
                    if self.top.push(Hit { doc: d, score: s }) && self.top.is_full() {
                        theta = self.top.threshold();
                    }
                    for &c in &order[..=p] {
                        cur[c].next(idx);
                    }
                } else {
                    for &c in &order[..p] {
                        cur[c].seek(idx, d);
                    }
                }
            } else {
                // Kein Dokument in [d, nd) kann die Schwelle schlagen.
                let mut nd = END;
                for &c in &order[..=p] {
                    nd = nd.min(cur[c].hdr_last(idx).saturating_add(1));
                }
                if p + 1 < nq {
                    nd = nd.min(cur[order[p + 1]].doc);
                }
                for &c in &order[..=p] {
                    cur[c].seek(idx, nd);
                }
            }
        }
    }

    /// Dichter Pfad, je Fenster `[w0, w0 + WINDOW)`:
    ///
    /// 1. Schranke je Teilfenster zu [`SUB`] Ids = Summe (ueber die Terme) der
    ///    groessten Blockmaxima, die das Teilfenster beruehren. Teilfenster
    ///    unter der Schwelle sind tot: dort wird nichts dekodiert.
    /// 2. MaxScore-Teilung: die Terme mit den kleinsten Fenstermaxima, deren
    ///    Summe die Schwelle nicht schlaegt, sind "nicht essenziell". Ein
    ///    Dokument nur aus ihnen kann nicht in die Top-k; Kandidaten sind also
    ///    die Dokumente der essenziellen Terme in lebenden Teilfenstern.
    /// 3. Jeder Term schreibt seine Beitraege in eine eigene Spur (essenzielle
    ///    zuerst, dabei entstehen die Kandidaten; dann die uebrigen nur fuer
    ///    Kandidaten). Summiert wird je Kandidat in Anfrage-Reihenfolge, also
    ///    genau wie im Referenzlauf.
    fn windowed(&mut self, idx: &Bm25Index, nq: usize) {
        let slack = 1.0 + (2 * nq + 2) as f32 * f32::EPSILON;
        let mut theta = -1.0f32;
        let n = idx.n_docs;
        let cur = &mut self.cursors[..nq];
        let sub_max = &mut self.sub_max[..nq];
        let mut by_max = [0usize; MAX_QUERY_TERMS];
        let mut wmax = [0.0f32; MAX_QUERY_TERMS];
        let mut w0 = 0u32;
        while w0 < n {
            let w1 = (w0 as u64 + WINDOW as u64).min(n as u64) as u32;
            let mut sub_ub = [0.0f32; WINDOW / SUB];
            let mut next_start = END;
            let mut any = false;
            for (t, c) in cur.iter_mut().enumerate() {
                c.hdr = idx.find_block(c.hdr as usize, c.end as usize, w0) as u32;
                let mut b = c.hdr;
                if b < c.end {
                    next_start = next_start.min(c.block_base(idx, b));
                }
                let m = &mut sub_max[t];
                m.fill(0.0);
                let mut mx = 0.0f32;
                while b < c.end {
                    let base = c.block_base(idx, b);
                    if base >= w1 {
                        break;
                    }
                    let lo = (base.max(w0) - w0) as usize / SUB;
                    let hi = (idx.blk_last[b as usize].min(w1 - 1) - w0) as usize / SUB;
                    let bm = idx.blk_max[b as usize];
                    for x in &mut m[lo..=hi] {
                        *x = x.max(bm);
                    }
                    mx = mx.max(bm);
                    any = true;
                    b += 1;
                }
                wmax[t] = mx;
                for (u, x) in sub_ub.iter_mut().zip(m.iter()) {
                    *u += x;
                }
            }
            if !any {
                if next_start == END {
                    break;
                }
                w0 = next_start.max(w1);
                continue;
            }
            let mut alive = 0u64;
            for (si, &u) in sub_ub.iter().enumerate() {
                if u * slack > theta {
                    alive |= 1 << si;
                }
            }
            if alive == 0 {
                w0 = w1;
                continue;
            }
            self.last_iterations += 1;
            // MaxScore-Teilung nach Fenstermaximum.
            for (t, o) in by_max[..nq].iter_mut().enumerate() {
                *o = t;
            }
            by_max[..nq].sort_unstable_by(|&a, &b| wmax[a].total_cmp(&wmax[b]).then(a.cmp(&b)));
            let mut cum = 0.0f32;
            let mut n_non = 0;
            for &t in &by_max[..nq] {
                if (cum + wmax[t]) * slack > theta {
                    break;
                }
                cum += wmax[t];
                n_non += 1;
            }
            let mut essential = [true; MAX_QUERY_TERMS];
            for &t in &by_max[..n_non] {
                essential[t] = false;
            }
            // Jeder Term schreibt in seine eigene Spur; summiert wird erst beim
            // Ausgeben, in Anfrage-Reihenfolge (fehlende Beitraege sind 0,0).
            // Phase 1: essenzielle Terme, jedes ihrer Dokumente ist Kandidat.
            let lanes = &mut self.lanes;
            let touched = &mut self.touched;
            for (t, c) in cur.iter_mut().enumerate() {
                if essential[t] {
                    let lane = &mut lanes[t * WINDOW..(t + 1) * WINDOW];
                    c.hdr = scan_window(idx, c, w0, w1, alive, |off, x| {
                        lane[off] = x;
                        touched[off / 64] |= 1 << (off % 64);
                    });
                }
            }
            if n_non > 0 {
                // Phase 2: nicht essenzielle Terme nur fuer Kandidaten.
                alive = 0;
                for (si, &w) in touched.iter().enumerate() {
                    alive |= ((w != 0) as u64) << si;
                }
                for (t, c) in cur.iter_mut().enumerate() {
                    if !essential[t] {
                        let lane = &mut lanes[t * WINDOW..(t + 1) * WINDOW];
                        // Nur Kandidaten bewerten: die Bitpruefung kommt vor der Division.
                        c.hdr = scan_window_masked(idx, c, w0, w1, alive, touched, lane);
                    }
                }
            }
            for (wi, word) in self.touched.iter_mut().enumerate() {
                let mut w = std::mem::take(word);
                while w != 0 {
                    let off = wi * 64 + w.trailing_zeros() as usize;
                    w &= w - 1;
                    let mut score = 0.0f32;
                    for t in 0..nq {
                        score += std::mem::take(&mut self.lanes[t * WINDOW + off]);
                    }
                    self.last_evaluated += 1;
                    if self.top.push(Hit {
                        doc: w0 + off as u32,
                        score,
                    }) && self.top.is_full()
                    {
                        theta = self.top.threshold();
                    }
                }
            }
            w0 = w1;
        }
    }
}

/// Laeuft ueber die Postings von `c` im Fenster `[w0, w1)`, ab Block `c.hdr`,
/// und ruft `f(offset, beitrag)` fuer jedes Posting in einem lebenden
/// Teilfenster (`alive`). Bloecke ohne lebendes Teilfenster werden nicht dekodiert. Liefert
/// den ersten Block, der ueber `w1` hinausreicht (oder `end`).
#[inline]
fn scan_window(idx: &Bm25Index, c: &mut Cursor, w0: u32, w1: u32, alive: u64, mut f: impl FnMut(usize, f32)) -> u32 {
    let mut b = c.hdr;
    while b < c.end {
        let base = c.block_base(idx, b);
        if base >= w1 {
            break;
        }
        let last = idx.blk_last[b as usize];
        let lo = (base.max(w0) - w0) as usize / SUB;
        let hi = (last.min(w1 - 1) - w0) as usize / SUB;
        let span = ((2u64 << hi).wrapping_sub(1u64 << lo)) & alive;
        if span != 0 {
            if c.dec != b {
                c.load(idx, b);
            }
            let from = c.docs[..c.len].partition_point(|&x| x < w0);
            for j in from..c.len {
                let d = c.docs[j];
                if d >= w1 {
                    break;
                }
                let off = (d - w0) as usize;
                if alive >> (off / SUB) & 1 == 0 {
                    continue;
                }
                f(off, idx.score(c.idf, c.tfs[j], d));
            }
        }
        if last >= w1 {
            break;
        }
        b += 1;
    }
    b
}

/// Wie [`scan_window`], bewertet aber nur Postings, deren Bit in `cand` steht,
/// und schreibt den Beitrag nach `lane`.
#[inline]
fn scan_window_masked(
    idx: &Bm25Index,
    c: &mut Cursor,
    w0: u32,
    w1: u32,
    alive: u64,
    cand: &[u64; WINDOW / 64],
    lane: &mut [f32],
) -> u32 {
    let mut b = c.hdr;
    while b < c.end {
        let base = c.block_base(idx, b);
        if base >= w1 {
            break;
        }
        let last = idx.blk_last[b as usize];
        let lo = (base.max(w0) - w0) as usize / SUB;
        let hi = (last.min(w1 - 1) - w0) as usize / SUB;
        if ((2u64 << hi).wrapping_sub(1u64 << lo)) & alive != 0 {
            if c.dec != b {
                c.load(idx, b);
            }
            let from = c.docs[..c.len].partition_point(|&x| x < w0);
            for j in from..c.len {
                let d = c.docs[j];
                if d >= w1 {
                    break;
                }
                let off = (d - w0) as usize;
                if cand[off / 64] >> (off % 64) & 1 != 0 {
                    lane[off] = idx.score(c.idf, c.tfs[j], d);
                }
            }
        }
        if last >= w1 {
            break;
        }
        b += 1;
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth;

    fn build(docs: &[Vec<u32>]) -> Bm25Index {
        let mut b = Bm25Builder::new();
        for d in docs {
            b.add_doc(d);
        }
        b.build(Bm25Params::default())
    }

    #[test]
    fn postings_roundtrip_packed_and_bitmap() {
        // Term 0 in zufaellig ~60 % der Dokumente (dicht, unregelmaessige Luecken ->
        // Bitmap), Term 1 selten (gepackt), Term 5 in jedem Dokument (Lueckenbreite 0).
        let mut rng = synth::Rng::new(3);
        let mut want0 = Vec::new();
        let docs: Vec<Vec<u32>> = (0..1000u32)
            .map(|i| {
                let mut d = vec![5];
                if rng.below(5) < 3 {
                    let tf = 1 + rng.below(3) as u32;
                    want0.push((i, tf));
                    d.extend(std::iter::repeat_n(0, tf as usize));
                }
                if i % 97 == 0 {
                    d.extend([1, 1]);
                }
                d
            })
            .collect();
        let idx = build(&docs);
        assert!(idx.n_bitmap_blocks() > 0);
        assert_eq!(idx.postings(0), want0);
        let p5 = idx.postings(5);
        assert!(p5.len() == 1000 && p5.iter().enumerate().all(|(i, &(d, tf))| d == i as u32 && tf == 1));
        let p1 = idx.postings(1);
        assert_eq!(
            p1,
            (0..1000u32).filter(|i| i % 97 == 0).map(|i| (i, 2)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn find_block_matches_linear() {
        let last: Vec<u32> = (0..300u32).map(|i| i * 3 + 2).collect();
        for lo in [0usize, 1, 17, 299] {
            for d in 0..920u32 {
                let want = (lo..last.len()).find(|&i| last[i] >= d).unwrap_or(last.len());
                assert_eq!(find_block(&last, lo, last.len(), d), want, "lo={lo} d={d}");
            }
        }
    }

    #[test]
    fn wand_equals_exhaustive_small() {
        let docs = synth::corpus(1, 3000, 2000, 3, 40);
        let idx = build(&docs);
        let qs = synth::queries(2, &docs, 200, 6);
        let mut s = Bm25Searcher::new();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for strat in [Strategy::Auto, Strategy::Wand, Strategy::Windowed] {
            for k in [1, 10, 37] {
                for q in &qs {
                    s.search_with(&idx, q, k, strat, &mut a);
                    idx.exhaustive(q, k, &mut b);
                    assert_eq!(a, b, "q={q:?} k={k} {strat:?}");
                }
            }
        }
    }

    #[test]
    fn all_strategies_exact_on_dense_corpus() {
        // Kleines Vokabular: viele Terme stehen in fast jedem Dokument; mehrere
        // Fenster (25 000 Ids > 6 * WINDOW), MaxScore-Teilung und tote Teilfenster greifen.
        let docs = synth::corpus(5, 25_000, 400, 5, 80);
        let idx = build(&docs);
        let qs = synth::queries(6, &docs, 60, 5);
        let mut s = Bm25Searcher::new();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for q in &qs {
            idx.exhaustive(q, 10, &mut b);
            for strat in [Strategy::Wand, Strategy::Windowed] {
                s.search_with(&idx, q, 10, strat, &mut a);
                assert_eq!(a, b, "q={q:?} {strat:?}");
            }
        }
    }

    #[test]
    fn edge_cases() {
        let idx = build(&[vec![1, 2], vec![2, 3], vec![]]);
        let mut s = Bm25Searcher::new();
        let mut out = vec![Hit { doc: 9, score: 9.0 }];
        s.search(&idx, &[], 10, &mut out);
        assert!(out.is_empty());
        s.search(&idx, &[99, 0], 10, &mut out);
        assert!(out.is_empty());
        s.search(&idx, &[2], 0, &mut out);
        assert!(out.is_empty());
        s.search(&idx, &[2, 2, 2], 10, &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].doc, 0, "Gleichstand -> kleinere Id");
        let empty = Bm25Builder::new().build(Bm25Params::default());
        s.search(&empty, &[1], 10, &mut out);
        assert!(out.is_empty());
    }
}
