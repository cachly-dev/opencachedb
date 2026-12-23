//! Ben v2.0: der Weg von einer Frage zu Punkten, wie er im Betrieb laeuft.
//!
//! 42 Merkmale: 32 aus [`crate::features`], 5 aus [`Corpus::fusion`], 5 aus [`crate::cosine`]. Gegenueber der ersten
//! Fassung fehlen die Merkmale aus Tokenvektoren. Gemittelte Modelle ([`crate::train_blend`]) holen deren Beitrag
//! wieder herein, und es entfallen rund 16 KB Tokenvektoren je langem Text und der groesste Teil der Rechenzeit.

use crate::features::{Candidate, Corpus, Scratch, N_FEATURES};
use crate::fusion::{cosine, FusionScratch, N_COSINE, N_FUSION};
use cortex_ben::Invalid;

/// Merkmale je Kandidat; so breit muss das Modell sein.
pub const N_BEN: usize = N_FEATURES + N_FUSION + N_COSINE;

/// Puffer, je Thread einer. Sie enthalten nach einem Aufruf keine Texte, aber Wortnummern: nicht zwischen Mandanten
/// mit verschiedenem [`Corpus`] teilen.
#[derive(Default)]
pub struct BenScratch {
    lex: Scratch,
    fusion: FusionScratch,
    row: Vec<f32>,
}

impl Corpus {
    /// [`N_BEN`] Werte je Kandidat nach `out`. `cands` absteigend nach `base`, `docs` in derselben Reihenfolge, alle
    /// Vektoren auf Laenge 1.
    pub fn ben(
        &self,
        query: &str,
        q: &[f32],
        docs: &[&[f32]],
        cands: &[Candidate],
        s: &mut BenScratch,
        out: &mut Vec<f32>,
    ) -> Result<(), Invalid> {
        out.clear();
        let near = cosine(q, docs, cands)?;
        let words = self.fusion(query, cands, &mut s.fusion)?;
        self.features(query, cands, &mut s.lex, &mut s.row);
        let rows = s.row.as_chunks::<N_FEATURES>().0.iter().zip(words.as_chunks::<N_FUSION>().0);
        for ((a, b), c) in rows.zip(near.as_chunks::<N_COSINE>().0) {
            out.extend(a.iter().chain(b).chain(c));
        }
        Ok(())
    }
}
