//! Spalten in gepackten Blöcken, gefiltert und summiert, ohne sie zu entpacken.
//!
//! Ein Block hat 1.024 Werte. Gespeichert ist der Abstand zum kleinsten, mit so vielen Bits, wie der größte braucht.
//! Die Bits liegen quer (nach FastLanes): 32 Spuren zu je 32 Werten, so dass ein Register acht oder sechzehn
//! Nachbarspuren auf einmal lädt und mit zwei Verschiebungen die Werte darin hat. Die werden dort gleich verglichen
//! oder addiert; in den Speicher kommt nie ein entpackter Wert, nur eine Bitmaske je Block.
//!
//! Minimum und Maximum je Block entscheiden vorher, ob er überhaupt gelesen wird: passt keiner oder passen alle Werte,
//! bleibt der Vergleich aus.

use std::ops::RangeInclusive;

/// Werte je Block.
pub const BLOCK_ROWS: usize = 1024;
const LANES: usize = 32;
/// Breite eines Blocks, dessen Abstände nicht in 32 Bit passen: rohe u64.
const RAW: u8 = 64;

/// Je Reihe ein Wort, je Spur ein Bit. Wert `i` steht in Reihe `i / 32`, Spur `i % 32`.
type Mask = [u32; 32];

#[derive(Clone, Debug)]
struct Block {
    min: u64,
    max: u64,
    width: u8,
    /// Beginn in `words`.
    at: usize,
    /// Platz in `masks`; `None`, wenn jede Zeile einen Wert hat.
    valid: Option<u32>,
}

/// Eine Spalte. Fehlende Werte erfüllen keinen Filter und zählen in keiner Summe.
#[derive(Clone, Debug, Default)]
pub struct Column {
    words: Vec<u32>,
    blocks: Vec<Block>,
    masks: Vec<Mask>,
    rows: usize,
}

impl Column {
    pub fn new(values: &[Option<u64>]) -> Column {
        let mut c = Column {
            rows: values.len(),
            ..Column::default()
        };
        for part in values.chunks(BLOCK_ROWS) {
            let present = || part.iter().flatten().copied();
            let (min, max) = (present().min().unwrap_or(0), present().max().unwrap_or(0));
            let mut valid = [0u32; 32];
            for (i, _) in part.iter().enumerate().filter(|(_, v)| v.is_some()) {
                valid[i / LANES] |= 1 << (i % LANES);
            }
            let at = c.words.len();
            let bits = (64 - (max - min).leading_zeros()) as usize;
            let value = |i: usize| part.get(i).copied().flatten().unwrap_or(min) - min;
            let width = if bits > 32 {
                for i in 0..BLOCK_ROWS {
                    let v = value(i);
                    c.words.extend([v as u32, (v >> 32) as u32]);
                }
                RAW
            } else {
                c.words.resize(at + bits * LANES, 0);
                for i in 0..BLOCK_ROWS {
                    let (v, bit, lane) = (value(i) as u32, i / LANES * bits, i % LANES);
                    if bits > 0 {
                        c.words[at + bit / 32 * LANES + lane] |= v << (bit % 32);
                        if bit % 32 + bits > 32 {
                            c.words[at + (bit / 32 + 1) * LANES + lane] |= v >> (32 - bit % 32);
                        }
                    }
                }
                bits as u8
            };
            let all = valid == [u32::MAX; 32];
            c.blocks.push(Block {
                min,
                max,
                width,
                at,
                valid: (!all).then_some(c.masks.len() as u32),
            });
            if !all {
                c.masks.push(valid);
            }
        }
        c
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Belegter Speicher.
    pub fn bytes(&self) -> usize {
        self.words.len() * 4 + self.masks.len() * 128 + self.blocks.len() * std::mem::size_of::<Block>()
    }

    fn valid(&self, b: &Block) -> Mask {
        b.valid.map_or([u32::MAX; 32], |i| self.masks[i as usize])
    }

    fn words(&self, b: &Block) -> &[u32] {
        let n = if b.width == RAW {
            2 * BLOCK_ROWS
        } else {
            usize::from(b.width) * LANES
        };
        &self.words[b.at..b.at + n]
    }
}

/// `ts_ms` als vorzeichenlose Zahl mit derselben Ordnung.
pub fn from_signed(v: i64) -> u64 {
    v as u64 ^ (1 << 63)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Total {
    /// Zeilen, die alle Filter erfüllen.
    pub rows: u64,
    /// Davon mit einem Wert in der summierten Spalte.
    pub count: u64,
    pub sum: u128,
    /// Blöcke, die allein nach Minimum und Maximum wegfielen.
    pub skipped: u64,
}

impl Total {
    pub fn merge(self, o: Total) -> Total {
        Total {
            rows: self.rows + o.rows,
            count: self.count + o.count,
            sum: self.sum + o.sum,
            skipped: self.skipped + o.skipped,
        }
    }
}

/// Befehlssatz der Rechenkerne.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Scalar,
    Avx2,
    Avx512,
}

impl Level {
    /// Der beste, den dieser Prozessor hat.
    pub fn best() -> Level {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") {
                return Level::Avx512;
            }
            if is_x86_feature_detected!("avx2") {
                return Level::Avx2;
            }
        }
        Level::Scalar
    }
}

/// `SELECT count(*), count(sum), sum(sum) WHERE jede Spalte in ihrem Bereich`. Alle Spalten müssen gleich lang sein.
pub fn scan(filters: &[(&Column, RangeInclusive<u64>)], sum: &Column) -> Total {
    scan_at(Level::best(), filters, sum)
}

/// Wie [`scan`] mit festem Befehlssatz, für Messungen. Mehr, als der Prozessor kann, wird nicht benutzt.
pub fn scan_at(level: Level, filters: &[(&Column, RangeInclusive<u64>)], sum: &Column) -> Total {
    let level = level.min(Level::best());
    assert!(
        filters.iter().all(|(c, _)| c.rows == sum.rows),
        "Spalten verschieden lang"
    );
    let mut total = Total::default();
    'blocks: for (i, s) in sum.blocks.iter().enumerate() {
        // Erst alle Minima und Maxima: was so wegfällt, kostet keinen Griff in die Daten.
        for (c, r) in filters {
            let b = &c.blocks[i];
            if r.is_empty() || b.max < *r.start() || b.min > *r.end() {
                total.skipped += 1;
                continue 'blocks;
            }
        }
        let rows = (sum.rows - i * BLOCK_ROWS).min(BLOCK_ROWS);
        let mut mask = first_rows(rows);
        for (c, r) in filters {
            let b = &c.blocks[i];
            if b.valid.is_some() {
                and(&mut mask, &c.valid(b));
            }
            if *r.start() > b.min || *r.end() < b.max {
                let (lo, hi) = (r.start().saturating_sub(b.min), r.end().min(&b.max) - b.min);
                filter(level, c.words(b), b.width, lo, hi, &mut mask);
            }
        }
        let rows = ones(&mask);
        if rows == 0 {
            continue;
        }
        total.rows += rows;
        let mut count = rows;
        if s.valid.is_some() {
            and(&mut mask, &sum.valid(s));
            count = ones(&mask);
        }
        total.count += count;
        total.sum += u128::from(s.min) * u128::from(count) + add(level, sum.words(s), s.width, &mask);
    }
    total
}

fn first_rows(n: usize) -> Mask {
    std::array::from_fn(|r| match n.saturating_sub(r * LANES) {
        k if k >= LANES => u32::MAX,
        k => (1u32 << k) - 1,
    })
}

fn and(m: &mut Mask, o: &Mask) {
    m.iter_mut().zip(o).for_each(|(m, o)| *m &= o);
}

fn ones(m: &Mask) -> u64 {
    m.iter().map(|m| u64::from(m.count_ones())).sum()
}

/// Ein Register voller u32.
///
/// # Safety
/// Aufrufen darf nur, wer in einer Funktion steht, die den Befehlssatz dazu einschaltet. `load` liest `N` Werte ab `p`.
trait Vector: Copy {
    const N: usize;
    unsafe fn load(p: *const u32) -> Self;
    unsafe fn splat(v: u32) -> Self;
    unsafe fn shr(self, n: u32) -> Self;
    unsafe fn shl(self, n: u32) -> Self;
    unsafe fn or(self, o: Self) -> Self;
    unsafe fn and(self, o: Self) -> Self;
    unsafe fn add(self, o: Self) -> Self;
    unsafe fn sub(self, o: Self) -> Self;
    /// Ein Bit je Wert, der ohne Vorzeichen höchstens so groß ist wie der in `o`.
    unsafe fn le(self, o: Self) -> u32;
    /// Null, wo in den unteren `N` Bits keine Eins steht.
    unsafe fn keep(self, bits: u32) -> Self;
    unsafe fn total(self) -> u64;
}

impl Vector for u32 {
    const N: usize = 1;
    #[inline(always)]
    unsafe fn load(p: *const u32) -> u32 {
        // SAFETY: siehe Trait.
        unsafe { p.read() }
    }
    #[inline(always)]
    unsafe fn splat(v: u32) -> u32 {
        v
    }
    #[inline(always)]
    unsafe fn shr(self, n: u32) -> u32 {
        self >> n
    }
    #[inline(always)]
    unsafe fn shl(self, n: u32) -> u32 {
        self << n
    }
    #[inline(always)]
    unsafe fn or(self, o: u32) -> u32 {
        self | o
    }
    #[inline(always)]
    unsafe fn and(self, o: u32) -> u32 {
        self & o
    }
    #[inline(always)]
    unsafe fn add(self, o: u32) -> u32 {
        self.wrapping_add(o)
    }
    #[inline(always)]
    unsafe fn sub(self, o: u32) -> u32 {
        self.wrapping_sub(o)
    }
    #[inline(always)]
    unsafe fn le(self, o: u32) -> u32 {
        u32::from(self <= o)
    }
    #[inline(always)]
    unsafe fn keep(self, bits: u32) -> u32 {
        self & (bits & 1).wrapping_neg()
    }
    #[inline(always)]
    unsafe fn total(self) -> u64 {
        u64::from(self)
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Vector;
    use std::arch::x86_64::*;

    // SAFETY für beide Blöcke: siehe `Vector`. Die Aufrufer unten schalten den Befehlssatz ein.
    macro_rules! vector {
        ($t:ty, $n:literal, $load:ident, $splat:ident, $shr:ident, $shl:ident, $or:ident, $and:ident, $add:ident, $sub:ident,
         |$a:ident, $b:ident| $le:expr, |$c:ident, $bits:ident| $keep:expr, |$d:ident| $total:expr) => {
            impl Vector for $t {
                const N: usize = $n;
                #[inline(always)]
                unsafe fn load(p: *const u32) -> Self {
                    unsafe { $load(p.cast()) }
                }
                #[inline(always)]
                unsafe fn splat(v: u32) -> Self {
                    unsafe { $splat(v as i32) }
                }
                #[inline(always)]
                unsafe fn shr(self, n: u32) -> Self {
                    unsafe { $shr(self, _mm_cvtsi32_si128(n as i32)) }
                }
                #[inline(always)]
                unsafe fn shl(self, n: u32) -> Self {
                    unsafe { $shl(self, _mm_cvtsi32_si128(n as i32)) }
                }
                #[inline(always)]
                unsafe fn or(self, o: Self) -> Self {
                    unsafe { $or(self, o) }
                }
                #[inline(always)]
                unsafe fn and(self, o: Self) -> Self {
                    unsafe { $and(self, o) }
                }
                #[inline(always)]
                unsafe fn add(self, o: Self) -> Self {
                    unsafe { $add(self, o) }
                }
                #[inline(always)]
                unsafe fn sub(self, o: Self) -> Self {
                    unsafe { $sub(self, o) }
                }
                #[inline(always)]
                unsafe fn le(self, o: Self) -> u32 {
                    let ($a, $b) = (self, o);
                    unsafe { $le }
                }
                #[inline(always)]
                unsafe fn keep(self, bits: u32) -> Self {
                    let ($c, $bits) = (self, bits);
                    unsafe { $keep }
                }
                #[inline(always)]
                unsafe fn total(self) -> u64 {
                    let $d = self;
                    unsafe { $total }
                }
            }
        };
    }

    vector!(
        __m512i,
        16,
        _mm512_loadu_si512,
        _mm512_set1_epi32,
        _mm512_srl_epi32,
        _mm512_sll_epi32,
        _mm512_or_si512,
        _mm512_and_si512,
        _mm512_add_epi32,
        _mm512_sub_epi32,
        |a, b| u32::from(_mm512_cmple_epu32_mask(a, b)),
        |v, bits| _mm512_maskz_mov_epi32(bits as u16, v),
        |v| {
            let low = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(v));
            let high = _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(v));
            _mm512_reduce_add_epi64(_mm512_add_epi64(low, high)) as u64
        }
    );
    vector!(
        __m256i,
        8,
        _mm256_loadu_si256,
        _mm256_set1_epi32,
        _mm256_srl_epi32,
        _mm256_sll_epi32,
        _mm256_or_si256,
        _mm256_and_si256,
        _mm256_add_epi32,
        _mm256_sub_epi32,
        |a, b| _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_min_epu32(a, b), a))) as u32,
        |v, bits| {
            let one = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            let set = _mm256_and_si256(_mm256_set1_epi32(bits as i32), one);
            _mm256_and_si256(v, _mm256_cmpeq_epi32(set, one))
        },
        |v| {
            let low = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(v));
            let high = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(v));
            let mut four = [0u64; 4];
            _mm256_storeu_si256(four.as_mut_ptr().cast(), _mm256_add_epi64(low, high));
            four.iter().sum()
        }
    );
}

/// Reihe `row` der Spuren ab `lane`, entpackt in ein Register.
///
/// # Safety
/// Wie [`Vector`], und `words` hat `W * 32` Werte, `row < 32`, `lane + N <= 32`.
#[inline(always)]
unsafe fn unpack<V: Vector, const W: usize>(words: *const u32, row: usize, lane: usize) -> V {
    let (word, shift) = (row * W / 32, (row * W % 32) as u32);
    // SAFETY: `row * W + W <= 32 * W`, also liegen beide Worte im Block. Das zweite wird nur gelesen, wenn der Wert
    // hineinreicht.
    unsafe {
        let mut v = V::load(words.add(word * LANES + lane)).shr(shift);
        if shift as usize + W > 32 {
            v = v.or(V::load(words.add((word + 1) * LANES + lane)).shl(32 - shift));
        }
        if W < 32 {
            v = v.and(V::splat((1u32 << (W % 32)) - 1));
        }
        v
    }
}

/// # Safety
/// Wie [`unpack`].
#[inline(always)]
unsafe fn filter_with<V: Vector, const W: usize>(words: *const u32, lo: u32, span: u32, mask: &mut Mask) {
    // SAFETY: siehe oben.
    unsafe {
        let (lo, span) = (V::splat(lo), V::splat(span));
        for (row, m) in mask.iter_mut().enumerate() {
            let mut bits = 0;
            for lane in (0..LANES).step_by(V::N) {
                // Ein Vergleich statt zwei: Werte unter `lo` laufen über und sind dann größer als `span`.
                bits |= unpack::<V, W>(words, row, lane).sub(lo).le(span) << lane;
            }
            *m &= bits;
        }
    }
}

/// # Safety
/// Wie [`unpack`].
#[inline(always)]
unsafe fn add_with<V: Vector, const W: usize>(words: *const u32, mask: &Mask) -> u64 {
    let mut total = 0;
    // SAFETY: siehe oben.
    unsafe {
        for lane in (0..LANES).step_by(V::N) {
            let mut sum = V::splat(0);
            for (row, m) in mask.iter().enumerate() {
                let v = unpack::<V, W>(words, row, lane).keep(m >> lane);
                if W <= 27 {
                    // 32 Werte zu 27 Bit passen in 32 Bit: erst am Ende verbreitern.
                    sum = sum.add(v);
                } else {
                    total += v.total();
                }
            }
            total += sum.total();
        }
    }
    total
}

macro_rules! widths {
    ($w:expr, $f:ident, $args:tt) => {
        widths!(@ $w, $f, $args, 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32)
    };
    (@ $w:expr, $f:ident, $args:tt, $($n:literal)*) => {
        match $w {
            $($n => widths!(! $f, $n, $args),)*
            w => unreachable!("Breite {w}"),
        }
    };
    (! $f:ident, $n:literal, ($($a:expr),*)) => {
        $f::<$n>($($a),*)
    };
}

macro_rules! kernels {
    ($filter:ident, $add:ident, $v:ty, $feature:literal) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feature)]
        fn $filter<const W: usize>(words: &[u32], lo: u32, span: u32, mask: &mut Mask) {
            assert_eq!(words.len(), W * LANES);
            // SAFETY: Der Befehlssatz ist eingeschaltet und die Länge geprüft.
            unsafe { filter_with::<$v, W>(words.as_ptr(), lo, span, mask) }
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feature)]
        fn $add<const W: usize>(words: &[u32], mask: &Mask) -> u64 {
            assert_eq!(words.len(), W * LANES);
            // SAFETY: wie oben.
            unsafe { add_with::<$v, W>(words.as_ptr(), mask) }
        }
    };
}
kernels!(filter_512, add_512, std::arch::x86_64::__m512i, "avx512f");
kernels!(filter_256, add_256, std::arch::x86_64::__m256i, "avx2");

fn filter_one<const W: usize>(words: &[u32], lo: u32, span: u32, mask: &mut Mask) {
    assert_eq!(words.len(), W * LANES);
    // SAFETY: `u32` braucht keinen Befehlssatz, die Länge ist geprüft.
    unsafe { filter_with::<u32, W>(words.as_ptr(), lo, span, mask) }
}

fn add_one<const W: usize>(words: &[u32], mask: &Mask) -> u64 {
    assert_eq!(words.len(), W * LANES);
    // SAFETY: wie oben.
    unsafe { add_with::<u32, W>(words.as_ptr(), mask) }
}

fn raw(words: &[u32]) -> impl Iterator<Item = (usize, u64)> + '_ {
    let value = |w: &[u32]| u64::from(w[0]) | u64::from(w[1]) << 32;
    words.chunks_exact(2).map(value).enumerate()
}

/// Behält in `mask` nur Zeilen mit einem Abstand von `lo` bis `hi`.
fn filter(level: Level, words: &[u32], width: u8, lo: u64, hi: u64, mask: &mut Mask) {
    if width == RAW {
        let mut m = [0u32; 32];
        for (i, v) in raw(words) {
            m[i / LANES] |= u32::from((lo..=hi).contains(&v)) << (i % LANES);
        }
        return and(mask, &m);
    }
    // Der Block überschneidet den Bereich, also gilt lo <= max - min, und das passt in 32 Bit.
    let (lo, span) = (lo as u32, (hi - lo) as u32);
    match level {
        // SAFETY: `scan_at` lässt nur zu, was der Prozessor kann.
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 => unsafe { widths!(width, filter_512, (words, lo, span, mask)) },
        // SAFETY: wie oben.
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 => unsafe { widths!(width, filter_256, (words, lo, span, mask)) },
        _ => widths!(width, filter_one, (words, lo, span, mask)),
    }
}

/// Summe der Abstände aller Zeilen in `mask`.
fn add(level: Level, words: &[u32], width: u8, mask: &Mask) -> u128 {
    if width == RAW {
        let on = |i: usize| mask[i / LANES] >> (i % LANES) & 1 == 1;
        return raw(words).filter(|(i, _)| on(*i)).map(|(_, v)| u128::from(v)).sum();
    }
    if width == 0 {
        return 0;
    }
    u128::from(match level {
        // SAFETY: wie in `filter`.
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 => unsafe { widths!(width, add_512, (words, mask)) },
        // SAFETY: wie in `filter`.
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 => unsafe { widths!(width, add_256, (words, mask)) },
        _ => widths!(width, add_one, (words, mask)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Jede Breite, mit und ohne Lücken, volle und halbe Blöcke, Bereiche an jeder Grenze: alle Befehlssätze liefern
    /// dasselbe wie eine Schleife über die rohen Werte.
    #[test]
    fn every_width_and_level_matches_a_plain_loop() {
        let mut x = 9u64;
        let mut rng = move || {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            x ^ (x >> 32)
        };
        eprintln!("bester Befehlssatz: {:?}", Level::best());
        for bits in (0..=34).chain([48, 64]) {
            for n in [1, 31, 1024, 1025, 3000] {
                for holes in [false, true] {
                    let base = if bits == 64 { 0 } else { rng() >> 1 };
                    let top = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
                    let mut column = |edge: bool| -> Vec<Option<u64>> {
                        (0..n)
                            .map(|i| {
                                // Beide Enden kommen vor, damit der Block wirklich so breit ist.
                                let v = [0, top].get(i).copied().filter(|_| edge).unwrap_or(rng() & top);
                                (!holes || rng() % 4 > 0).then_some(base + v)
                            })
                            .collect()
                    };
                    let (a, b) = (column(true), column(false));
                    let (pa, pb) = (Column::new(&a), Column::new(&b));
                    let cut = base + (rng() & top);
                    let ranges = [
                        0..=u64::MAX,
                        cut..=u64::MAX,
                        0..=cut,
                        cut..=cut,
                        base..=base,
                        base + top..=u64::MAX,
                    ];
                    for (i, ra) in ranges.iter().enumerate() {
                        let rb = &ranges[(i + 1) % ranges.len()];
                        let hit = |v: &Option<u64>, r: &RangeInclusive<u64>| v.is_some_and(|v| r.contains(&v));
                        let mut want = Total::default();
                        for (va, vb) in a.iter().zip(&b).filter(|(va, vb)| hit(va, ra) && hit(vb, rb)) {
                            want.rows += 1;
                            want.count += u64::from(va.is_some() && vb.is_some());
                            want.sum += u128::from(vb.unwrap_or(0));
                        }
                        for level in [Level::Scalar, Level::Avx2, Level::Avx512] {
                            let mut got = scan_at(level, &[(&pa, ra.clone()), (&pb, rb.clone())], &pb);
                            got.skipped = 0;
                            assert_eq!(
                                got, want,
                                "{bits} Bit, {n} Zeilen, Lücken {holes}, {ra:?} {rb:?} {level:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn missing_values_count_as_rows_but_not_in_the_sum() {
        let (time, cost) = (
            Column::new(&[Some(1), Some(2), Some(3)]),
            Column::new(&[Some(10), None, Some(30)]),
        );
        let t = scan(&[(&time, 2..=3)], &cost);
        assert_eq!((t.rows, t.count, t.sum), (2, 1, 30));
        assert_eq!(scan(&[(&time, 7..=9)], &cost).skipped, 1);
        #[allow(clippy::reversed_empty_ranges)]
        let none = scan(&[(&time, 3..=1)], &cost);
        assert_eq!(none.rows, 0);
        assert_eq!(scan(&[], &Column::new(&[])), Total::default());
        assert!(from_signed(-5) < from_signed(0) && from_signed(0) < from_signed(i64::MAX));
    }
}
