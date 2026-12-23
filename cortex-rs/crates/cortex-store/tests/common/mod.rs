//! Gemeinsame Testhilfen: Temp-Verzeichnis, fester Zufall, synthetische Daten.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Temp-Verzeichnis, das beim Fallenlassen gelöscht wird.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("cortex-store-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// SplitMix64: fester Seed, gleiche Folge auf jeder Maschine.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Gleichverteilt in [-1, 1).
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    /// Näherungsweise normalverteilt (Summe von vier Gleichverteilten).
    pub fn gauss(&mut self) -> f32 {
        (self.unit() + self.unit() + self.unit() + self.unit()) * 0.866
    }
}

pub fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

/// Deterministischer Vektor für Eintrag `id` (für Absturztests: aus der ID rekonstruierbar).
pub fn vector_for(id: u64, dim: usize) -> Vec<f32> {
    let mut r = Rng(id.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0x00C0_FFEE);
    let mut v: Vec<f32> = (0..dim).map(|_| r.gauss()).collect();
    normalize(&mut v);
    v
}

/// Synthetischer Korpus: `clusters` Zentren, Einträge = Zentrum + Rauschen.
pub struct Corpus {
    pub dim: usize,
    pub vectors: Vec<Vec<f32>>,
}

impl Corpus {
    pub fn new(seed: u64, n: usize, dim: usize, clusters: usize) -> Corpus {
        let mut r = Rng(seed);
        let centers: Vec<Vec<f32>> = (0..clusters)
            .map(|_| {
                let mut c: Vec<f32> = (0..dim).map(|_| r.gauss()).collect();
                normalize(&mut c);
                c
            })
            .collect();
        let vectors = (0..n)
            .map(|_| {
                let c = &centers[(r.next_u64() % clusters as u64) as usize];
                let mut v: Vec<f32> = c.iter().map(|x| x + 0.08 * r.gauss()).collect();
                normalize(&mut v);
                v
            })
            .collect();
        Corpus { dim, vectors }
    }
}

/// Synthetische Nutzlast; jede zehnte wiederholt eine frühere (Inhaltsadressierung).
pub fn payload_for(i: usize) -> Vec<u8> {
    let src = if i % 10 == 9 { i / 2 } else { i };
    format!(
        "lesson {src}: Wenn der Build mit Fehler E{} bricht, zuerst die Sperrdatei pruefen. \
         Befehl: cargo test -p modul-{} -- --nocapture. Ursache war ein veralteter Cache \
         im Verzeichnis target/{}; danach gruen.",
        src % 997,
        src % 31,
        src % 7
    )
    .into_bytes()
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
