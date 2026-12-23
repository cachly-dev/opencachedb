#![cfg(feature = "experimental-ben-physics")]
use cortex_ltr::physics::codec::Buffers;
use cortex_ltr::physics::simd::{BLOCK, DIM, LANES, PACKED};
use cortex_ltr::physics::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 32
    }
    /// Ungefaehr normalverteilt.
    fn gauss(&mut self) -> f32 {
        (0..12).map(|_| self.next() as f32 / u32::MAX as f32).sum::<f32>() - 6.0
    }
    fn unit(&mut self) -> Vec<f32> {
        norm((0..DIM).map(|_| self.gauss()).collect())
    }
}

fn norm(v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.into_iter().map(|x| x / n).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
fn every_kernel_returns_the_same_integers_also_at_the_extremes() {
    let mut r = Rng(7);
    for round in 0..200 {
        let code: [u8; PACKED] = std::array::from_fn(|_| if round == 0 { 0xff } else { r.next() as u8 });
        let blocks = 1 + round % 3;
        let q: Vec<i8> = (0..blocks * BLOCK)
            .map(|_| match round {
                0 => -128,
                1 => 127,
                _ => r.next() as i8,
            })
            .collect();
        // Von Hand, ohne den Code der Kerne.
        let want: Vec<i32> = (0..blocks * LANES)
            .map(|j| {
                (0..DIM)
                    .map(|i| {
                        let c = i32::from(code[i / 4] >> (2 * (i % 4)) & 3);
                        c * i32::from(q[j / LANES * BLOCK + i / 4 * 4 * LANES + 4 * (j % LANES) + i % 4])
                    })
                    .sum()
            })
            .collect();
        for s in Simd::all() {
            let mut out = vec![1; blocks * LANES];
            s.dots(&code, &q, &mut out);
            assert_eq!(out, want, "{}", s.name());
            // Der erste Fragevektor, zurueck in gewoehnlicher Folge.
            let first: [i8; DIM] = std::array::from_fn(|i| q[i / 4 * 4 * LANES + i % 4]);
            assert_eq!(s.dot(&code, &first), want[0], "{}", s.name());
        }
    }
}

/// Fehler des Schaetzers gegen die Theorie, auf Vektoren mit wenigen grossen Achsen (ohne Drehung der schlechte Fall).
#[test]
fn error_follows_theory_and_two_bits_halve_it() {
    let rms = |bits, rotate| {
        let mut r = Rng(3);
        let c = Codec::new(bits, rotate, &[]).unwrap();
        let mut e = 0.0f64;
        for _ in 0..400 {
            let spiky = |r: &mut Rng| {
                norm(
                    (0..DIM)
                        .map(|i| r.gauss() * if i % 16 == 0 { 6.0 } else { 0.5 })
                        .collect(),
                )
            };
            let (x, q) = (spiky(&mut r), spiky(&mut r));
            let mut t = TokenStore::default();
            t.push(&c, &x).unwrap();
            let got = t.maxsim(Simd::best(), &c.ask(&q).unwrap(), 0, &mut Buffers::default());
            e += f64::from(got - dot(&x, &q)).powi(2);
        }
        (e / 400.0).sqrt()
    };
    let (one, two) = (rms(Bits::One, true), rms(Bits::Two, true));
    assert!((0.030..0.045).contains(&one), "{one}");
    assert!((0.014..0.023).contains(&two), "{two}");
    assert!(
        rms(Bits::Two, false) > 1.5 * two,
        "auf achsenlastigen Daten muss die Drehung helfen"
    );
}

#[test]
fn maxsim_matches_floats_for_any_number_of_query_tokens() {
    let mut r = Rng(11);
    let c = Codec::new(Bits::Two, true, &[]).unwrap();
    let doc: Vec<Vec<f32>> = (0..40).map(|_| r.unit()).collect();
    let mut t = TokenStore::default();
    t.push(&c, &doc.concat()).unwrap();
    t.push(&c, &[]).unwrap();
    for n in [1, 15, 16, 17, 33] {
        // Fragetoken nahe an Dokument-Token, wie in echten Texten.
        let q: Vec<Vec<f32>> = (0..n)
            .map(|i| norm(doc[i].iter().map(|x| x + 0.03 * r.gauss()).collect()))
            .collect();
        let want: f32 = q
            .iter()
            .map(|q| doc.iter().map(|d| dot(q, d)).fold(f32::MIN, f32::max))
            .sum::<f32>()
            / n as f32;
        let a = c.ask(&q.concat()).unwrap();
        let got: Vec<f32> = Simd::all()
            .into_iter()
            .map(|s| t.maxsim(s, &a, 0, &mut Buffers::default()))
            .collect();
        assert!((got[0] - want).abs() < 0.03, "{n}: {} gegen {want}", got[0]);
        assert!(got.iter().all(|g| g.to_bits() == got[0].to_bits()));
        assert_eq!(t.maxsim(Simd::best(), &a, 1, &mut Buffers::default()), 0.0);
    }
}

#[test]
fn bad_input_is_refused_and_leaves_no_trace() {
    let c = Codec::new(Bits::Two, true, &[]).unwrap();
    let mut t = TokenStore::default();
    let mut bad = vec![0.1; DIM];
    bad[5] = f32::NAN;
    assert!(t.push(&c, &bad).is_none() && t.push(&c, &[0.0; 3]).is_none() && t.is_empty());
    assert!(c.ask(&bad).is_none() && Codec::new(Bits::Two, true, &[0.0; 3]).is_none());
    let mut m = Memory::new(Kernel::default()).unwrap();
    assert!(m.remember(&bad, 1, &[]).is_none() && m.remember(&[0.0; DIM], 1, &[]).is_none() && m.is_empty());
    assert!(m.remember(&[1.0; DIM], u32::MAX, &[]).is_none());
    assert!(Memory::new(Kernel {
        shrink: 0.0,
        ..Kernel::default()
    })
    .is_none());
}

#[test]
fn a_click_lifts_its_text_for_near_questions_and_nothing_else() {
    let mut r = Rng(5);
    let (q, other) = (r.unit(), r.unit());
    let near = norm(q.iter().map(|x| x + 0.01 * r.gauss()).collect());
    let p = Kernel::default();
    let mut m = Memory::new(p).unwrap();
    m.remember(&q, 7, &[3, 4, 7, 9]).unwrap();
    let units = [3, 4, 7, 9];
    let base = [4.0, 3.0, 2.0, 1.0];
    let mut s = base;
    assert!(m.add(Simd::best(), &near, &units, &mut s));
    assert!(s[2] > s[0] && s[2] - base[2] <= p.reach && s[0] < base[0] && s[3] == base[3]);
    let mut s = base;
    assert!(!m.add(Simd::best(), &other, &units, &mut s));
    assert_eq!(s, base, "fremde Fragen bleiben bitgleich");
    m.forget(7);
    assert!(!m.add(Simd::best(), &near, &units, &mut s));
}

#[test]
fn records_survive_a_restart_and_broken_ones_are_refused() {
    let mut r = Rng(9);
    let p = Kernel {
        capacity: 8,
        ..Kernel::default()
    };
    let (mut a, mut b) = (Memory::new(p).unwrap(), Memory::new(p).unwrap());
    let qs: Vec<Vec<f32>> = (0..20).map(|_| r.unit()).collect();
    for (i, q) in qs.iter().enumerate() {
        let rec = a.remember(q, i as u32, &[50, 51, i as u32]).unwrap();
        b.restore(&rec).unwrap();
        for at in 0..RECORD {
            let mut bad = rec;
            bad[at] ^= 1 << (i % 8);
            assert_eq!(b.restore(&bad), Err(RecordError::Broken));
        }
        assert_eq!(b.restore(&rec[1..]), Err(RecordError::Length));
    }
    assert_eq!((a.len(), b.len()), (8, 8));
    for (i, q) in qs.iter().enumerate() {
        let units = [i as u32, 50];
        let (mut x, mut y) = ([0.0; 2], [0.0; 2]);
        let hit = a.add(Simd::best(), q, &units, &mut x);
        assert_eq!(hit, i >= 12, "nur die juengsten acht bleiben");
        b.add(Simd::best(), q, &units, &mut y);
        assert_eq!(x, y);
    }
}
