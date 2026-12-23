//! Skalarprodukte `Σ_i code_i · q_i` fuer EIN Dokument-Token gegen ALLE Token der Frage.
//!
//! `code` ist 0..=3 (u8), `q` ist i8. Die Frage liegt verschraenkt: je 4 Dimensionen stehen die Werte von [`LANES`]
//! Fragetoken hintereinander. Ein Dokument-Token wird einmal entpackt, dann traegt jeder Schritt 4 Dimensionen fuer
//! 16 Fragetoken bei. So entfaellt jede waagerechte Summe, und das Entpacken verteilt sich auf alle Fragetoken.
//!
//! Zaehlung je Dokument-Token und Block von 16 Fragetoken, D = 384: 96 `vpdpbusd` (AVX-512 VNNI). Das sind
//! 6 144 Multiplikationen in 96 Befehlen.
#![allow(unsafe_code)]

/// Dimensionen je Vektor.
pub const DIM: usize = 384;
/// Fragetoken je Block.
pub const LANES: usize = 16;
/// Bytes je Block der verschraenkten Frage.
pub const BLOCK: usize = DIM * LANES;
/// Bytes je Vektor bei 2 Bit.
pub const PACKED: usize = DIM / 4;

/// Eine auf dieser Maschine geprueft vorhandene Fassung. Von aussen nicht frei waehlbar, darum sind die `unsafe`-Aufrufe
/// unten sicher.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Simd(Kind);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Vnni,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl Simd {
    /// Alle auf dieser Maschine lauffaehigen Fassungen, die schnellste zuletzt.
    pub fn all() -> Vec<Simd> {
        #[allow(unused_mut)]
        let mut v = vec![Simd(Kind::Portable)];
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                v.push(Simd(Kind::Avx2));
            }
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vnni")
            {
                v.push(Simd(Kind::Vnni));
            }
        }
        #[cfg(target_arch = "aarch64")]
        v.push(Simd(Kind::Neon)); // Pflichtteil von aarch64
        v
    }

    pub fn best() -> Simd {
        Self::all().pop().expect("portabel geht immer")
    }

    pub fn name(self) -> &'static str {
        match self.0 {
            Kind::Portable => "portabel",
            #[cfg(target_arch = "x86_64")]
            Kind::Avx2 => "AVX2",
            #[cfg(target_arch = "x86_64")]
            Kind::Vnni => "AVX-512 VNNI",
            #[cfg(target_arch = "aarch64")]
            Kind::Neon => "NEON",
        }
    }

    /// `out[j] = Σ_i code_i · q_ji`. `query`: Bloecke zu [`BLOCK`] Byte, `out`: [`LANES`] Werte je Block.
    pub fn dots(self, code: &[u8; PACKED], query: &[i8], out: &mut [i32]) {
        assert!(
            query.len().is_multiple_of(BLOCK) && out.len() == query.len() / DIM,
            "Frage hat die falsche Laenge"
        );
        match self.0 {
            Kind::Portable => blocks(code, query, out, portable),
            // SAFETY: `Avx2` und `Vnni` entstehen nur in `all`, nach der Pruefung der Befehlssaetze.
            #[cfg(target_arch = "x86_64")]
            Kind::Avx2 => unsafe { avx2_all(code, query, out) },
            #[cfg(target_arch = "x86_64")]
            Kind::Vnni => unsafe { vnni_all(code, query, out) },
            // SAFETY: NEON gehoert zu jedem aarch64.
            #[cfg(target_arch = "aarch64")]
            Kind::Neon => blocks(code, query, out, |d, q, o| unsafe { neon(d, q, o) }),
        }
    }

    /// `Σ_i code_i · q_i` fuer EINEN Fragevektor in gewoehnlicher Folge; so sucht das Klick-Gedaechtnis.
    pub fn dot(self, code: &[u8; PACKED], q: &[i8; DIM]) -> i32 {
        match self.0 {
            // SAFETY: wie in `dots`.
            #[cfg(target_arch = "x86_64")]
            Kind::Vnni => unsafe { vnni_one(code, q) },
            #[cfg(target_arch = "x86_64")]
            Kind::Avx2 => unsafe { avx2_one(code, q) },
            _ => one(code, q),
        }
    }
}

/// Entpackt einmal und rechnet dann alle Bloecke. Wird in jeden Kern hineinkopiert, damit auch das Entpacken dessen
/// Befehlssatz nutzt.
#[inline(always)]
fn blocks(code: &[u8; PACKED], query: &[i8], out: &mut [i32], f: impl Fn(&[u8; DIM], &[i8; BLOCK], &mut [i32; LANES])) {
    let mut wide = [0u8; DIM];
    unpack(code, &mut wide);
    for (q, o) in query.chunks_exact(BLOCK).zip(out.chunks_exact_mut(LANES)) {
        f(
            &wide,
            q.try_into().expect("ein Block"),
            o.try_into().expect("ein Block"),
        );
    }
}

#[inline(always)]
fn one(code: &[u8; PACKED], q: &[i8; DIM]) -> i32 {
    let mut wide = [0u8; DIM];
    unpack(code, &mut wide);
    wide.iter().zip(q).map(|(&d, &q)| i32::from(d) * i32::from(q)).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_all(code: &[u8; PACKED], query: &[i8], out: &mut [i32]) {
    // SAFETY: gleicher Befehlssatz.
    blocks(code, query, out, |d, q, o| unsafe { avx2(d, q, o) });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_one(code: &[u8; PACKED], q: &[i8; DIM]) -> i32 {
    one(code, q)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn vnni_all(code: &[u8; PACKED], query: &[i8], out: &mut [i32]) {
    // SAFETY: gleicher Befehlssatz.
    blocks(code, query, out, |d, q, o| unsafe { vnni(d, q, o) });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn vnni_one(code: &[u8; PACKED], q: &[i8; DIM]) -> i32 {
    use std::arch::x86_64::*;
    let mut wide = [0u8; DIM];
    unpack(code, &mut wide);
    let mut acc = _mm512_setzero_si512();
    for (d, q) in wide.chunks_exact(64).zip(q.chunks_exact(64)) {
        // SAFETY: beide Stuecke haben 64 Byte.
        let (d, q) = unsafe {
            (
                _mm512_loadu_si512(d.as_ptr().cast()),
                _mm512_loadu_si512(q.as_ptr().cast()),
            )
        };
        acc = _mm512_dpbusd_epi32(acc, d, q);
    }
    _mm512_reduce_add_epi32(acc)
}

/// 4 Codes je Byte, der erste in den untersten Bits.
#[inline(always)]
fn unpack(code: &[u8; PACKED], wide: &mut [u8; DIM]) {
    for (w, &c) in wide.chunks_exact_mut(4).zip(code) {
        // Verteilt die vier Paare auf vier Bytes, ohne Schleife ueber Bits.
        let x = u32::from(c);
        let spread = (x | x << 6 | x << 12 | x << 18) & 0x0303_0303;
        w.copy_from_slice(&spread.to_le_bytes());
    }
}

fn portable(d: &[u8; DIM], q: &[i8; BLOCK], out: &mut [i32; LANES]) {
    out.fill(0);
    for (d, q) in d.chunks_exact(4).zip(q.chunks_exact(4 * LANES)) {
        for (o, q) in out.iter_mut().zip(q.chunks_exact(4)) {
            *o += (0..4).map(|i| i32::from(d[i]) * i32::from(q[i])).sum::<i32>();
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn vnni(d: &[u8; DIM], q: &[i8; BLOCK], out: &mut [i32; LANES]) {
    use std::arch::x86_64::*;
    // 8 Summen: `vpdpbusd` braucht 5 Takte bis zum Ergebnis, mit einer Summe staende die Kette still.
    let mut acc = [_mm512_setzero_si512(); 8];
    for g in 0..DIM / 32 {
        for (k, a) in acc.iter_mut().enumerate() {
            let at = 8 * g + k;
            // SAFETY: at < 96; 4·at + 4 <= DIM und 64·at + 64 <= BLOCK.
            let (dv, qv) = unsafe {
                (
                    _mm512_set1_epi32(d.as_ptr().add(4 * at).cast::<i32>().read_unaligned()),
                    _mm512_loadu_si512(q.as_ptr().add(64 * at).cast()),
                )
            };
            *a = _mm512_dpbusd_epi32(*a, dv, qv);
        }
    }
    let sum = acc.into_iter().reduce(|a, b| _mm512_add_epi32(a, b)).expect("8 Summen");
    // SAFETY: `out` hat 16 i32.
    unsafe { _mm512_storeu_si512(out.as_mut_ptr().cast(), sum) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2(d: &[u8; DIM], q: &[i8; BLOCK], out: &mut [i32; LANES]) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_si256(); 2];
    for g in 0..DIM / 4 / 32 {
        // Ein Schritt traegt hoechstens 2·3·128 = 768 je i16 bei; 32 Schritte bleiben mit 24 576 unter 32 767.
        let mut part = [_mm256_setzero_si256(); 2];
        for at in 32 * g..32 * (g + 1) {
            // SAFETY: at < 96, siehe `vnni`.
            unsafe {
                let dv = _mm256_set1_epi32(d.as_ptr().add(4 * at).cast::<i32>().read_unaligned());
                for (h, p) in part.iter_mut().enumerate() {
                    let qv = _mm256_loadu_si256(q.as_ptr().add(64 * at + 32 * h).cast());
                    *p = _mm256_add_epi16(*p, _mm256_maddubs_epi16(dv, qv));
                }
            }
        }
        for (a, p) in acc.iter_mut().zip(part) {
            *a = _mm256_add_epi32(*a, _mm256_madd_epi16(p, one));
        }
    }
    // SAFETY: `out` hat 16 i32, zweimal 8.
    unsafe {
        _mm256_storeu_si256(out.as_mut_ptr().cast(), acc[0]);
        _mm256_storeu_si256(out.as_mut_ptr().add(8).cast(), acc[1]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon(d: &[u8; DIM], q: &[i8; BLOCK], out: &mut [i32; LANES]) {
    use std::arch::aarch64::*;
    let mut acc = [vdupq_n_s32(0); 4];
    for g in 0..DIM / 4 / 32 {
        // Grenze der i16 wie in `avx2`.
        let mut part = [vdupq_n_s16(0); 4];
        for at in 32 * g..32 * (g + 1) {
            // SAFETY: at < 96, siehe `vnni`.
            unsafe {
                let dv = vdupq_n_s32(d.as_ptr().add(4 * at).cast::<i32>().read_unaligned());
                let dv = vreinterpretq_s8_s32(dv); // 0..=3, passt in i8
                for (h, p) in part.iter_mut().enumerate() {
                    let qv = vld1q_s8(q.as_ptr().add(64 * at + 16 * h));
                    let lo = vmull_s8(vget_low_s8(dv), vget_low_s8(qv));
                    *p = vaddq_s16(*p, vpaddq_s16(lo, vmull_high_s8(dv, qv)));
                }
            }
        }
        for (a, p) in acc.iter_mut().zip(part) {
            *a = vpadalq_s16(*a, p);
        }
    }
    for (h, a) in acc.into_iter().enumerate() {
        // SAFETY: `out` hat 16 i32, viermal 4.
        unsafe { vst1q_s32(out.as_mut_ptr().add(4 * h), a) }
    }
}
