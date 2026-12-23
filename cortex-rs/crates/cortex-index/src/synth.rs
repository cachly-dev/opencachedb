//! Reproduzierbare synthetische Daten fuer Tests und Messlaeufe (fester Seed,
//! plattformunabhaengig: nur Ganzzahl-Arithmetik und `f64`-Grundrechenarten).

/// SplitMix64 (Steele, Lea, Flood 2014): schnell, 64-Bit-Zustand, gut genug
/// fuer Testdaten. Kein Kryptozufall.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Gleichverteilt in `[0, n)` (Lemire-Multiplikation, ohne Division).
    #[inline]
    pub fn below(&mut self, n: u64) -> u64 {
        ((self.next_u64() as u128 * n as u128) >> 64) as u64
    }

    /// Gleichverteilt in `[0, 1)`.
    #[inline]
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Standardnormalverteilt (Box-Muller).
    pub fn gauss(&mut self) -> f64 {
        let u1 = 1.0 - self.unit(); // (0, 1]
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Zipf-Verteilung ueber `n` Raenge (Rang 0 = haeufigster Term).
pub struct Zipf {
    cdf: Vec<f64>,
}

impl Zipf {
    pub fn new(n: usize, s: f64) -> Self {
        let mut cdf = Vec::with_capacity(n);
        let mut acc = 0.0;
        for r in 0..n {
            acc += 1.0 / ((r + 1) as f64).powf(s);
            cdf.push(acc);
        }
        for c in cdf.iter_mut() {
            *c /= acc;
        }
        Zipf { cdf }
    }

    pub fn sample(&self, rng: &mut Rng) -> u32 {
        let u = rng.unit();
        self.cdf.partition_point(|&c| c < u).min(self.cdf.len() - 1) as u32
    }
}

/// Synthetisches Korpus: `n_docs` Dokumente mit Zipf-verteilten Term-Ids aus
/// einem Vokabular von `vocab` Termen und Laengen in `[min_len, max_len]`.
pub fn corpus(seed: u64, n_docs: usize, vocab: usize, min_len: usize, max_len: usize) -> Vec<Vec<u32>> {
    let mut rng = Rng::new(seed);
    let zipf = Zipf::new(vocab, 1.0);
    (0..n_docs)
        .map(|_| {
            let len = min_len + rng.below((max_len - min_len + 1) as u64) as usize;
            (0..len).map(|_| zipf.sample(&mut rng)).collect()
        })
        .collect()
}

/// Anfragen, wie sie in der Praxis vorkommen: 1 bis `max_terms` Terme aus einem
/// zufaelligen Dokument (sie treten also gemeinsam auf), haeufige wie seltene.
pub fn queries(seed: u64, docs: &[Vec<u32>], n: usize, max_terms: usize) -> Vec<Vec<u32>> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let d = &docs[rng.below(docs.len() as u64) as usize];
            let t = 1 + rng.below(max_terms as u64) as usize;
            (0..t).map(|_| d[rng.below(d.len() as u64) as usize]).collect()
        })
        .collect()
}

/// Geclusterte Einheitsvektoren (wie Satz-Embeddings): `clusters` Zentren,
/// jeder Vektor = Zentrum + Rauschen (`noise` je Komponente), normiert.
/// Zeilenweise, `n * dim` Werte.
pub fn clustered_vectors(seed: u64, n: usize, dim: usize, clusters: usize, noise: f64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let centers: Vec<f64> = (0..clusters * dim).map(|_| rng.gauss()).collect();
    let mut out = Vec::with_capacity(n * dim);
    let mut v = vec![0.0f64; dim];
    for _ in 0..n {
        let c = rng.below(clusters as u64) as usize;
        for (j, x) in v.iter_mut().enumerate() {
            *x = centers[c * dim + j] + noise * rng.gauss();
        }
        push_normalized(&mut out, &v);
    }
    out
}

/// Anfragen nahe an bestehenden Vektoren: Datenvektor + Rauschen, normiert.
pub fn perturbed_queries(seed: u64, data: &[f32], dim: usize, n: usize, noise: f64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let rows = data.len() / dim;
    let mut out = Vec::with_capacity(n * dim);
    let mut v = vec![0.0f64; dim];
    for _ in 0..n {
        let r = rng.below(rows as u64) as usize;
        for (j, x) in v.iter_mut().enumerate() {
            *x = data[r * dim + j] as f64 + noise * rng.gauss();
        }
        push_normalized(&mut out, &v);
    }
    out
}

fn push_normalized(out: &mut Vec<f32>, v: &[f64]) {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    out.extend(v.iter().map(|x| (x / norm) as f32));
}

/// Vektoren mit niedriger innerer Dimension, wie Satz-Embeddings sie haben:
/// `x = A z + noise * g`, `z` aus `N(0, I_latent)`, `A` fest (`dim x latent`,
/// Gauss), danach normiert. Die Nachbarschaft ist damit stetig (keine
/// Cluster-Plateaus mit fast gleichen Abstaenden). Zeilenweise, `n * dim` Werte.
pub fn latent_vectors(seed: u64, n: usize, dim: usize, latent: usize, noise: f64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let a: Vec<f64> = (0..dim * latent)
        .map(|_| rng.gauss() / (latent as f64).sqrt())
        .collect();
    let mut out = Vec::with_capacity(n * dim);
    let mut z = vec![0.0f64; latent];
    let mut v = vec![0.0f64; dim];
    for _ in 0..n {
        for x in z.iter_mut() {
            *x = rng.gauss();
        }
        for (j, x) in v.iter_mut().enumerate() {
            let row = &a[j * latent..(j + 1) * latent];
            *x = row.iter().zip(&z).map(|(p, q)| p * q).sum::<f64>() + noise * rng.gauss();
        }
        push_normalized(&mut out, &v);
    }
    out
}
