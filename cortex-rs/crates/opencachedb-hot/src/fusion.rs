//! **Versuch** (`experimental-storage-native-rerank`): Suchen und Ordnen im Speicher selbst.
//!
//! [`HotStore::search`] findet die besten Texte eines Mandanten nach BM25+ und ordnet sie mit Ben v1, unter einer
//! Lesesperre und direkt auf den abgelegten Wortnummern: kein Text wird kopiert, nichts kodiert, kein zweiter Prozess
//! gefragt, und mit warmem [`RerankScratch`] kein Speicher belegt. Aufbau der Ablage: `slab.rs`. Messung und Grenzen:
//! `bench/experimental-fusion-100x/REPORT.md`.
//!
//! **Texte leben nur im Speicher.** WAL und Parquet kennen sie nicht; nach dem Öffnen hängt der Aufrufer sie mit
//! [`HotStore::attach_text`] wieder an. Ein Text gehört genau einer Fassung einer Zeile: wird sie ersetzt oder gelöscht,
//! ist er weg. Dafür zählt, wie im Index, allein die `seq`.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};

use cortex_ltr::stored::{BenScratch, Doc, Words, MAX_POOL};

use crate::slab::{cut, Exact, Shortlist, Slab, Term, MAX_TERMS};
use crate::{check_key, codec, HotError, HotStore, Result, TenantId, UsageEvent};

/// So viele Texte gehen aus dem Abruf an Ben, und so viele liefert [`HotStore::search`] höchstens.
pub const POOL: usize = 50;
const _: () = assert!(POOL <= MAX_POOL);
/// Zeilen, die nach oberer Schranke nachgerechnet werden: im ersten Anlauf, und wenn der nicht reicht.
const LOOK: [usize; 2] = [512, 4096];
/// So viele Texte werden zusammen aus dem Hauptspeicher geholt.
const GROUP: usize = 16;

/// Die Slabs aller Mandanten, streng getrennt: Wortschatz, Häufigkeiten und Signaturen gehören je einem.
#[derive(Default)]
pub(crate) struct Texts(RwLock<HashMap<TenantId, Arc<RwLock<Slab>>>>);

fn read<T>(l: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(PoisonError::into_inner)
}
fn write<T>(l: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(PoisonError::into_inner)
}

/// Ein Treffer. `key` zeigt in den Speicher.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ranked<'a> {
    pub key: &'a str,
    /// Fassung der Zeile, zu der der Text gehört.
    pub seq: u64,
    /// Punkt von Ben v1. Er ordnet nur innerhalb einer Anfrage.
    pub score: f32,
    /// Punkt des Abrufs, BM25+.
    pub base: f32,
}

/// Wie eine Suche verlief.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    /// Gelieferte Treffer.
    pub hits: usize,
    /// Die Kandidaten für Ben sind beweisbar die besten [`POOL`] nach BM25+. `false` heißt: wahrscheinlich, aber die
    /// Obergrenze der nachgerechneten Zeilen hat vorher gegriffen.
    pub exact: bool,
    /// Texte, deren Punkte genau gerechnet wurden.
    pub scored: usize,
    /// Zeit für Signaturen, genaues Nachrechnen und Ben.
    pub stages: [Duration; 3],
}

/// Puffer eines Threads. Wächst nur, wenn der Bestand gewachsen ist.
pub struct RerankScratch {
    ben: BenScratch,
    list: Shortlist,
    /// Beste zuerst: Punkte, `seq`, Platz.
    best: Vec<(f32, u64, u32)>,
}

impl Default for RerankScratch {
    fn default() -> Self {
        RerankScratch {
            ben: BenScratch::new(),
            list: Shortlist::default(),
            best: Vec::with_capacity(POOL),
        }
    }
}

impl fmt::Debug for RerankScratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RerankScratch")
    }
}

impl HotStore {
    fn slab(&self, tenant: &TenantId) -> Option<Arc<RwLock<Slab>>> {
        read(&self.texts.0).get(tenant).cloned()
    }

    /// Nach jedem Schreiben in den Index: Texte älterer Fassungen verschwinden.
    pub(crate) fn forget_older_texts<'a>(&self, tenant: &TenantId, rows: impl Iterator<Item = (&'a str, u64)>) {
        let Some(slab) = self.slab(tenant) else { return };
        let mut slab = write(&slab);
        let before = slab.bytes();
        for (key, seq) in rows {
            if slab.seq_of(key).is_some_and(|s| s < seq) {
                slab.remove(key);
            }
        }
        self.index.charge(slab.bytes() as isize - before as isize);
    }

    /// Wie [`HotStore::put`], und `text` wird durchsuchbar. Dauerhaft ist nur die Zeile, nicht der Text.
    ///
    /// Der Text zählt in `max_index_bytes` mit; passt er nicht, scheitert der Aufruf mit [`HotError::IndexFull`], bevor
    /// etwas geschrieben ist. Über 16 384 Wörter sind [`HotError::TooLarge`]. Ersetzt der Aufruf eine Zeile mit Text,
    /// findet eine gleichzeitige Suche kurz keinen von beiden.
    pub fn put_document(&self, tenant: &TenantId, key: &str, event: &UsageEvent, text: &str) -> Result<()> {
        check_key(key)?;
        let value = codec::encode(event).ok_or(HotError::TooLarge)?;
        self.with_text(tenant, key, text, |words| {
            let seq = self.change(tenant, key, Some(&value), self.cfg.max_index_bytes)?;
            self.attach(tenant, key, seq, words);
            Ok(())
        })
    }

    /// Hängt `text` an die jetzige Fassung einer Zeile, etwa nach dem Öffnen. `false`, wenn es sie nicht gibt oder ein
    /// anderer sie gerade ersetzt hat. Grenzen wie bei [`HotStore::put_document`].
    pub fn attach_text(&self, tenant: &TenantId, key: &str, text: &str) -> Result<bool> {
        self.with_text(tenant, key, text, |words| {
            let seq = self.index.seq(tenant.as_str(), key);
            Ok(seq.is_some_and(|seq| self.attach(tenant, key, seq, words)))
        })
    }

    /// Zerlegt den Text und merkt seinen Speicher vor, solange `f` läuft.
    fn with_text<R>(&self, tenant: &TenantId, key: &str, text: &str, f: impl FnOnce(&Words) -> Result<R>) -> Result<R> {
        let words = Words::of(text).ok_or(HotError::TooLarge)?;
        let need = match self.slab(tenant) {
            Some(slab) => read(&slab).need(key.len(), &words),
            None => Slab::default().need(key.len(), &words),
        };
        if !self.index.reserve(need, self.cfg.max_index_bytes) {
            return Err(HotError::IndexFull);
        }
        let out = f(&words);
        self.index.release(need);
        out
    }

    fn attach(&self, tenant: &TenantId, key: &str, seq: u64, words: &Words) -> bool {
        let slab = self.slab(tenant).unwrap_or_else(|| {
            let mut all = write(&self.texts.0);
            all.entry(tenant.clone()).or_default().clone()
        });
        let mut slab = write(&slab);
        // Unter der Sperre des Slabs. Ein neuerer Schreiber ändert erst den Index und räumt danach hier auf: entweder
        // steht seine `seq` schon im Index, oder er wartet auf diese Sperre und nimmt den Text gleich wieder heraus.
        if self.index.seq(tenant.as_str(), key) != Some(seq) {
            return false;
        }
        let before = slab.bytes();
        slab.set(key, seq, words);
        self.index.charge(slab.bytes() as isize - before as isize);
        true
    }

    /// Texte des Mandanten und ihr Speicher in Byte, mit Signaturen und Wortschatz.
    pub fn text_stats(&self, tenant: &TenantId) -> (usize, usize) {
        self.slab(tenant).map_or((0, 0), |s| {
            let s = read(&s);
            (s.lex.docs() as usize, s.bytes())
        })
    }

    /// Die besten `k` Texte des Mandanten zur Frage, höchstens [`POOL`], beste zuerst an `f`.
    ///
    /// Während `f` läuft, ist der Slab des Mandanten lesend gesperrt: Schreiber warten, und wer in `f` selbst in diesen
    /// Mandanten schreibt, wartet für immer.
    pub fn search(
        &self,
        tenant: &TenantId,
        query: &str,
        k: usize,
        s: &mut RerankScratch,
        mut f: impl FnMut(Ranked),
    ) -> Outcome {
        let mut out = Outcome {
            exact: true,
            ..Outcome::default()
        };
        let Some(slab) = self.slab(tenant) else { return out };
        let slab = &*read(&slab);
        let start = Instant::now();

        s.ben.question(&slab.lex, query);
        let docs = slab.lex.docs() as f32;
        let (mut terms, mut n) = ([Term::default(); MAX_TERMS], 0);
        for (term, t) in terms.iter_mut().zip(s.ben.terms(&slab.lex)) {
            *term = Term {
                id: t.id,
                df: t.df,
                idf: ((docs + 1.0) / t.df as f32).ln(),
            };
            n += 1;
        }
        let terms = &terms[..n];
        slab.bounds(terms, &mut s.list);
        let bounded = Instant::now();

        retrieve(slab, terms, s, &mut out);
        let retrieved = Instant::now();

        let mut pool = [Doc::default(); MAX_POOL];
        for (d, &(base, seq, slot)) in pool.iter_mut().zip(&s.best) {
            let (b, r) = slab.at(slot);
            *d = Doc {
                seq: b.seq(r),
                set: b.set(r),
                shape: r.shape,
                base,
                place: slab.place(seq),
            };
        }
        let n = s.best.len();
        let mut score = [0.0; MAX_POOL];
        s.ben.score(&slab.lex, &pool[..n], &mut score);
        let mut order: [usize; MAX_POOL] = std::array::from_fn(|i| i);
        order[..n].sort_unstable_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
        out.stages = [bounded - start, retrieved - bounded, retrieved.elapsed()];
        out.hits = n.min(k);
        for &i in &order[..out.hits] {
            let (base, seq, slot) = s.best[i];
            let (b, r) = slab.at(slot);
            f(Ranked {
                key: b.key(r),
                seq,
                score: score[i],
                base,
            });
        }
        out
    }
}

/// Die besten [`POOL`] Zeilen nach BM25+ nach `s.best`, bei Gleichstand die ältere zuerst. Rechnet nach fallender
/// Schranke nach und hört auf, sobald keine übrige Zeile mehr hineinkommen kann.
fn retrieve(slab: &Slab, terms: &[Term], s: &mut RerankScratch, out: &mut Outcome) {
    let exact = Exact::new(terms, slab.lex.mean_words());
    let RerankScratch { list, best, .. } = s;
    best.clear();
    let mut done = u64::MAX;
    for want in LOOK {
        cut(want, list);
        // Darüber ist alles schon gerechnet; bei `done` selbst kann der erste Schnitt Zeilen ausgelassen haben.
        let from = list.rows.partition_point(|x| x >> 32 > done);
        for group in list.rows[from..].chunks(GROUP) {
            let rows: [_; GROUP] = std::array::from_fn(|i| group.get(i).map(|&x| slab.at(x as u32)));
            // Jede Cache-Zeile einmal lesen, ohne auf die vorige zu warten: so lädt der Prozessor sie nebeneinander.
            let near = rows.iter().flatten().flat_map(|(b, r)| b.seq(r).iter().step_by(16));
            std::hint::black_box(near.fold(0, |a, w| a ^ w));
            for (&x, (b, r)) in group.iter().zip(rows.iter().flatten()) {
                // Echt größer: bei Gleichstand könnte noch eine ältere Zeile kommen.
                if best.len() == POOL && best[POOL - 1].0 > list.bound(x) {
                    return;
                }
                let slot = x as u32;
                if x >> 32 == done && best.iter().any(|h| h.2 == slot) {
                    continue;
                }
                out.scored += 1;
                let score = exact.score(b.seq(r));
                let at = best.partition_point(|h| h.0 > score || h.0 == score && h.1 < r.seq);
                if score > 0.0 && at < POOL {
                    best.truncate(POOL - 1);
                    best.insert(at, (score, r.seq, slot));
                }
            }
        }
        if list.rows.len() < want {
            return;
        }
        done = list.rows.last().map_or(0, |x| x >> 32);
    }
    out.exact = false;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Config, EventKind};

    /// Ein langsamer Schreiber kommt mit seinem Text erst an, wenn die Zeile schon neuer oder gelöscht ist. Der Zeitpunkt
    /// ist mit Threads kaum zu treffen, deshalb hier Schritt für Schritt.
    #[test]
    fn a_text_that_arrives_late_is_refused() {
        let dir = std::env::temp_dir().join(format!("ocdb-hot-spaet-{}", std::process::id()));
        let s = HotStore::open(&dir, Config::default()).unwrap();
        let t = TenantId::new("a").unwrap();
        let event = UsageEvent {
            ts_ms: 1,
            event: EventKind::Query,
            query_hash: None,
            hit: None,
            latency_us: None,
            cost_tokens: None,
            lesson_row_id: None,
            injected_tokens: None,
            prevented_tokens: None,
            prevented_error: None,
        };
        let value = codec::encode(&event).unwrap();
        let words = Words::of("alter text").unwrap();
        let old = s.change(&t, "k", Some(&value), usize::MAX).unwrap();
        s.put_document(&t, "k", &event, "neuer text").unwrap();
        assert!(!s.attach(&t, "k", old, &words), "die Zeile ist schon neuer");
        let mut hits = Vec::new();
        let mut find = |q| {
            hits.clear();
            s.search(&t, q, 9, &mut RerankScratch::default(), |h| hits.push(h.seq));
            hits.clone()
        };
        assert_eq!((find("alter"), find("neuer")), (vec![], vec![old + 1]));
        s.delete(&t, "k").unwrap();
        assert!(!s.attach(&t, "k", old + 1, &words), "die Zeile ist gelöscht");
        s.compact(&t).unwrap();
        assert!(!s.attach(&t, "k", old + 1, &words), "auch der Tombstone ist weg");
        assert_eq!(s.text_stats(&t), (0, 0));
        drop(s);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
