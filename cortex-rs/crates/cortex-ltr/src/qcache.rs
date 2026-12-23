//! Zwischenspeicher fuer Anfrage-Vektoren, streng getrennt je Mandant.
//!
//! Dieselbe Frage wird oft mehrfach gestellt (Wiederholung, Nachfrage, Pruefschleife). Der Encoder rechnet
//! dann jedes Mal dasselbe. Der Speicher haelt je Mandant die zuletzt genutzten Vektoren und liefert sie
//! ohne Encoder-Aufruf zurueck.
//!
//! **Trennung.** Jeder Mandant hat seinen eigenen LRU-Speicher mit eigener Obergrenze. Es gibt keinen
//! gemeinsamen Schluessel aus Mandant und Frage, der sich durch Zusammenkleben verwechseln liesse
//! (`("a", "bc")` gegen `("ab", "c")`). Ein Mandant kann nur seine eigenen Eintraege verdraengen. Ist die
//! Obergrenze der Mandanten erreicht, wird ein weiterer Mandant *nicht* aufgenommen; kein anderer wird dafuer
//! entfernt (wie bei `Brains`). Der Aufrufer gibt einen Mandanten mit [`QueryCache::forget`] frei.
//!
//! **Schluessel.** Genau der Text der Frage, ohne Umformung. Ob der Encoder Gross und Klein unterscheidet,
//! weiss nur er; jede Gleichsetzung hier waere sonst ein stiller Fehler.
//!
//! **Grenzen, die immer gelten:** feste Vektorlaenge `dim`, nur endliche Werte, Frage hoechstens
//! [`MAX_QUERY_BYTES`] Byte, Mandantenname hoechstens [`MAX_TENANT_BYTES`] Byte, hoechstens `per_tenant` Eintraege je Mandant, hoechstens `max_tenants` Mandanten.
//! Der Speicher ist damit durch [`QueryCache::max_bytes`] nach oben begrenzt. Wechselt der Encoder, wird ein
//! neuer Speicher gebaut; Vektoren verschiedener Encoder werden nie gemischt.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Laengere Fragen werden berechnet, aber nicht gespeichert.
pub const MAX_QUERY_BYTES: usize = 4096;
/// Laengere Mandantennamen werden abgelehnt (der Name kommt vom Aufrufer und ist sonst unbegrenzt).
pub const MAX_TENANT_BYTES: usize = 256;
/// Groesste erlaubte Vektorlaenge.
pub const MAX_DIM: usize = 4096;

#[derive(Debug, Clone, PartialEq)]
pub enum CacheError {
    /// Einstellung ausserhalb des erlaubten Bereichs.
    Invalid(&'static str),
}

impl std::fmt::Display for CacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for CacheError {}

/// Treffer und Fehlgriffe seit dem Bau.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
}

struct Entry {
    vec: Arc<[f32]>,
    tick: u64,
}

/// LRU eines Mandanten: Tabelle nach Text, dazu die Reihenfolge nach Zeitmarke.
struct Lru {
    map: HashMap<Arc<str>, Entry>,
    order: BTreeMap<u64, Arc<str>>,
}

impl Lru {
    fn new() -> Self {
        Lru {
            map: HashMap::new(),
            order: BTreeMap::new(),
        }
    }
}

pub struct QueryCache {
    dim: usize,
    per_tenant: usize,
    max_tenants: usize,
    tick: u64,
    tenants: HashMap<Box<str>, Lru>,
    stats: CacheStats,
}

impl QueryCache {
    /// `dim` Vektorlaenge des Encoders, `per_tenant` Eintraege je Mandant, `max_tenants` Zahl der Mandanten.
    pub fn new(dim: usize, per_tenant: usize, max_tenants: usize) -> Result<Self, CacheError> {
        if dim == 0 || dim > MAX_DIM {
            return Err(CacheError::Invalid("dim muss in 1..=MAX_DIM liegen"));
        }
        if per_tenant == 0 {
            return Err(CacheError::Invalid("per_tenant muss mindestens 1 sein"));
        }
        if max_tenants == 0 {
            return Err(CacheError::Invalid("max_tenants muss mindestens 1 sein"));
        }
        Ok(QueryCache {
            dim,
            per_tenant,
            max_tenants,
            tick: 0,
            tenants: HashMap::new(),
            stats: CacheStats::default(),
        })
    }

    /// Obere Schranke fuer den Speicher der Nutzdaten (Vektoren, Fragetexte, Mandantennamen), ohne Verwaltung.
    pub fn max_bytes(&self) -> usize {
        let per_entry = self.dim * std::mem::size_of::<f32>() + MAX_QUERY_BYTES;
        self.max_tenants
            .saturating_mul(MAX_TENANT_BYTES.saturating_add(self.per_tenant.saturating_mul(per_entry)))
    }

    /// Zahl der Mandanten mit mindestens einem Eintrag.
    pub fn tenants(&self) -> usize {
        self.tenants.len()
    }

    /// Zahl der Eintraege eines Mandanten.
    pub fn len(&self, tenant: &str) -> usize {
        self.tenants.get(tenant).map_or(0, |l| l.map.len())
    }

    pub fn is_empty(&self) -> bool {
        self.tenants.is_empty()
    }

    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    /// Gibt alle Eintraege eines Mandanten frei und macht seinen Platz wieder verfuegbar.
    pub fn forget(&mut self, tenant: &str) -> bool {
        self.tenants.remove(tenant).is_some()
    }

    /// Liefert den Vektor einer frueheren Frage dieses Mandanten und merkt sich den Zugriff.
    pub fn get(&mut self, tenant: &str, query: &str) -> Option<Arc<[f32]>> {
        let hit = self.touch(tenant, query);
        match hit {
            Some(_) => self.stats.hits += 1,
            None => self.stats.misses += 1,
        }
        hit
    }

    /// Speichert den Vektor einer Frage. `false`, wenn er abgelehnt wurde: leerer Mandant, zu lange Frage,
    /// zu langer Mandantenname, falsche Laenge, nicht endliche Werte oder Mandantengrenze erreicht. Nichts wird dafuer verdraengt
    /// ausser dem aeltesten Eintrag desselben Mandanten.
    pub fn put(&mut self, tenant: &str, query: &str, vec: &[f32]) -> bool {
        self.put_shared(tenant, query, vec.into())
    }

    fn put_shared(&mut self, tenant: &str, query: &str, vec: Arc<[f32]>) -> bool {
        if tenant.is_empty()
            || tenant.len() > MAX_TENANT_BYTES
            || query.len() > MAX_QUERY_BYTES
            || vec.len() != self.dim
            || vec.iter().any(|x| !x.is_finite())
        {
            return false;
        }
        if !self.tenants.contains_key(tenant) {
            if self.tenants.len() >= self.max_tenants {
                return false;
            }
            self.tenants.insert(tenant.into(), Lru::new());
        }
        self.tick += 1;
        let tick = self.tick;
        let cap = self.per_tenant;
        let lru = self.tenants.get_mut(tenant).expect("eben angelegt");
        if let Some(e) = lru.map.get_mut(query) {
            lru.order.remove(&e.tick);
            e.tick = tick;
            e.vec = vec;
            lru.order
                .insert(tick, lru.map.get_key_value(query).expect("vorhanden").0.clone());
            return true;
        }
        if lru.map.len() >= cap {
            if let Some((_, oldest)) = lru.order.pop_first() {
                lru.map.remove(&oldest);
            }
        }
        let key: Arc<str> = query.into();
        lru.order.insert(tick, key.clone());
        lru.map.insert(key, Entry { vec, tick });
        true
    }

    /// Treffer aus dem Speicher, sonst `embed(query)`. Ein Vektor mit falscher Laenge oder nicht endlichen
    /// Werten ergibt `None` und wird nie gespeichert. Lehnt der Speicher einen guten Vektor ab, kommt er
    /// trotzdem zurueck, nur ungespeichert.
    pub fn get_or_embed<F>(&mut self, tenant: &str, query: &str, embed: F) -> Option<Arc<[f32]>>
    where
        F: FnOnce(&str) -> Option<Vec<f32>>,
    {
        if let Some(v) = self.get(tenant, query) {
            return Some(v);
        }
        let v = embed(query)?;
        if v.len() != self.dim || v.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let v: Arc<[f32]> = v.into();
        self.put_shared(tenant, query, v.clone());
        Some(v)
    }

    fn touch(&mut self, tenant: &str, query: &str) -> Option<Arc<[f32]>> {
        let lru = self.tenants.get_mut(tenant)?;
        let e = lru.map.get_mut(query)?;
        self.tick += 1;
        lru.order.remove(&e.tick);
        e.tick = self.tick;
        let vec = e.vec.clone();
        let key = lru.map.get_key_value(query).expect("vorhanden").0.clone();
        lru.order.insert(self.tick, key);
        Some(vec)
    }
}
