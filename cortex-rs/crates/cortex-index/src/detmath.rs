//! Plattformfeste Logarithmus- und Exponentialfunktion für das mmap-Segment.
//!
//! `f64::ln`, `f64::exp` und `f64::powf` rufen die libm der Plattform. Die ist nicht
//! vorgeschrieben korrekt gerundet: glibc, musl, macOS und MSVC dürfen sich im letzten
//! Bit unterscheiden, und ein Bit genügt, damit eine Impact-Stufe des Segments kippt.
//! Dann wäre dieselbe Datei auf zwei Maschinen nicht dieselbe.
//!
//! Hier steht nur `+ - * /`, `floor`/`round` und Bitzugriff: IEEE-754 schreibt für diese
//! Operationen korrekte Rundung vor, Rust zieht ohne ausdrückliches `mul_add` nichts zu
//! FMA zusammen. Jede Funktion ist damit überall Bit für Bit dieselbe. Die Genauigkeit
//! (wenige ulp) prüfen die Tests gegen libm; bitgleich zu libm ist sie nicht und muss es
//! nicht sein.

const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000); // obere Bits von ln 2 (fdlibm)
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76); // Rest
const SQRT2: f64 = std::f64::consts::SQRT_2;
const INV_LN2: f64 = std::f64::consts::LOG2_E;

/// Natürlicher Logarithmus, deterministisch. `x <= 0` → NaN bzw. `-inf` wie libm.
pub fn det_ln(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let mut bits = x.to_bits();
    let mut e: i64 = ((bits >> 52) & 0x7ff) as i64;
    let mut bias_adj = 0i64;
    if e == 0 {
        // Subnormal: mit 2^54 skalieren (exakt), Exponent ausgleichen.
        bits = (x * f64::from_bits(0x4350_0000_0000_0000)).to_bits();
        e = ((bits >> 52) & 0x7ff) as i64;
        bias_adj = -54;
    }
    let mut k = e - 1023 + bias_adj;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > SQRT2 {
        m *= 0.5;
        k += 1;
    }
    // ln m = 2 atanh(s), s = (m-1)/(m+1), |s| <= 0.1716.
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    // Horner über 2·Σ z^i / (2i+1), i = 0..=12 (Restglied < 1e-19).
    let mut p = 1.0 / 25.0;
    let mut i = 11i32;
    while i >= 0 {
        p = p * z + 1.0 / (2 * i + 1) as f64;
        i -= 1;
    }
    let lnm = 2.0 * s * p;
    let kf = k as f64;
    kf * LN2_HI + (kf * LN2_LO + lnm)
}

/// `e^x`, deterministisch. Überlauf → `inf`, Unterlauf → `0`.
pub fn det_exp(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x > 709.78 {
        return f64::INFINITY;
    }
    if x < -745.2 {
        return 0.0;
    }
    let k = (x * INV_LN2).round();
    let r = (x - k * LN2_HI) - k * LN2_LO; // |r| <= 0.35
                                           // Taylor bis r^20/20! (Restglied < 1e-22), Horner.
    let mut p = 1.0;
    let mut n = 20i32;
    while n >= 1 {
        p = 1.0 + p * r / n as f64;
        n -= 1;
    }
    scale2(p, k as i64)
}

/// `x^p` für `x > 0`, deterministisch (`exp(p·ln x)`).
pub fn det_pow(x: f64, p: f64) -> f64 {
    if p == 1.0 {
        return x;
    }
    if x == 0.0 {
        return if p > 0.0 { 0.0 } else { f64::INFINITY };
    }
    det_exp(p * det_ln(x))
}

/// `v · 2^k` über den Exponenten (exakt, solange kein Unterlauf ins Subnormale).
fn scale2(mut v: f64, mut k: i64) -> f64 {
    while k > 1023 {
        v *= f64::from_bits(0x7fe0_0000_0000_0000); // 2^1023
        k -= 1023;
    }
    while k < -1022 {
        v *= f64::from_bits(0x0010_0000_0000_0000); // 2^-1022
        k += 1022;
    }
    v * f64::from_bits(((k + 1023) as u64) << 52)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulps(a: f64, b: f64) -> u64 {
        (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs()
    }

    #[test]
    fn ln_close_to_libm() {
        let mut x = 1e-300f64;
        let mut worst = 0;
        while x < 1e300 {
            for f in [1.0, 1.1, 1.414, 1.5, 1.999, 2.75] {
                let v = x * f;
                worst = worst.max(ulps(det_ln(v), v.ln()));
            }
            x *= 3.7;
        }
        assert!(worst <= 4, "det_ln worst {worst} ulp");
        assert_eq!(det_ln(1.0), 0.0);
        assert!(det_ln(0.0).is_infinite() && det_ln(-1.0).is_nan());
        assert!((det_ln(5e-324) - 5e-324f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn exp_and_pow_close_to_libm() {
        let mut worst = 0;
        let mut x = -700.0;
        while x < 700.0 {
            worst = worst.max(ulps(det_exp(x), x.exp()));
            x += 0.731;
        }
        assert!(worst <= 4, "det_exp worst {worst} ulp");
        for (b, p) in [(2.5, 0.7), (10.0, 1.3), (0.37, 2.0), (123.0, 0.5)] {
            let (a, r) = (det_pow(b, p), f64::powf(b, p));
            assert!(((a - r) / r).abs() < 1e-14, "{b}^{p}: {a} vs {r}");
        }
    }

    /// Festgenagelte Bitmuster: dieselben auf jeder Plattform (das ist der Zweck).
    #[test]
    fn pinned_bits() {
        let got: Vec<u64> = [0.5, 2.0, 10.0, 1234.5678, 1e-5]
            .iter()
            .map(|&x| det_ln(x).to_bits())
            .chain([0.25, 1.0, 3.3].iter().map(|&x| det_exp(x).to_bits()))
            .collect();
        assert_eq!(got, PINNED.to_vec(), "deterministic math changed: {got:#x?}");
    }

    const PINNED: [u64; 8] = [
        0xbfe62e42fefa39ef,
        0x3fe62e42fefa39ef,
        0x40026bb1bbb55516,
        0x401c7951d51791d7,
        0xc027069e2aa2aa5b,
        0x3ff48b5e3c3e8186,
        0x4005bf0a8b14576a,
        0x403b1cd5e7807b7b,
    ];
}
