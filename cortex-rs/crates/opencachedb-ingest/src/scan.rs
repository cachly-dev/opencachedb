//! Gefiltertes Lesen im selben Prozess: Blöcke überspringen, entpackte Blöcke behalten.
//!
//! **Zone-Maps.** Ein Block ist eine Row-Group ([`crate::ROW_GROUP_ROWS`] Zeilen). Minimum und Maximum jeder Spalte
//! schreibt Parquet ohnehin in den Fuß der Datei; [`Zone`] ist der kompakte Auszug daraus im Speicher, 144 Byte je
//! Block. Ein eigenes Format daneben könnte nur davon abweichen.
//!
//! **Ohne Kopie.** Ein Block im Cache ist ein unveränderliches Arrow-Paket. Ein Zeitbereich daraus ist ein
//! Ausschnitt derselben Puffer. Kopiert wird nur, wenn nach einem Wert gefiltert wird oder ein Paket im Speicher
//! nicht nach Zeit sortiert ist. mmap bräuchte `unsafe` und spart hier nichts: gepackte Spalten müssen durch den
//! Dekompressor.
//!
//! **Mandanten.** Der Cache gehört dem Prozess, sein Schlüssel nennt den Mandanten. Beim Entpacken wird jede Zeile
//! gegen ihn geprüft. `erase` leert ihn für den Mandanten, und danach kommt nichts Altes mehr hinein.

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, UInt64Type};
use arrow_array::{BooleanArray, RecordBatch};
use arrow_select::filter::filter_record_batch;
use parquet::file::metadata::{ParquetMetaData, RowGroupMetaData};
use parquet::file::statistics::Statistics;

use crate::engine::{Slot, Snapshot};
use crate::{table, Result, TenantId};

/// Zahlenspalten, für die es außer `ts_ms` eine Zone-Map gibt. Der Wert ist die Spalte in [`crate::schema`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Metric {
    LatencyUs = 4,
    CostTokens = 5,
    LessonRowId = 6,
    InjectedTokens = 7,
    PreventedTokens = 8,
}

const FIRST_METRIC: usize = Metric::LatencyUs as usize;
const METRICS: usize = 5;

/// Kleinster und größter Wert je Spalte eines Blocks, beide eingeschlossen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Zone {
    pub rows: usize,
    pub ts_ms: (i64, i64),
    /// `None`: der Block hat in dieser Spalte keinen einzigen Wert.
    metrics: [Option<(u64, u64)>; METRICS],
}

impl Zone {
    /// Fehlt eine Angabe, gilt der ganze Wertebereich: ein Block zu viel gelesen, nie einer zu wenig.
    fn new(group: &RowGroupMetaData) -> Zone {
        // In der Datei steht `tenant_id` vor den Spalten aus `schema`.
        let stats = |column: usize| group.column(column + 1).statistics();
        let int = |s: Option<&Statistics>| match s {
            Some(Statistics::Int64(s)) => Some((*s.min_opt()?, *s.max_opt()?)),
            _ => None,
        };
        let metric = |i: usize| {
            let s = stats(FIRST_METRIC + i);
            if s.and_then(Statistics::null_count_opt) == Some(group.num_rows() as u64) {
                return None;
            }
            // Parquet legt u64 als i64 ab, ordnet aber ohne Vorzeichen.
            Some(int(s).map_or((0, u64::MAX), |(lo, hi)| (lo as u64, hi as u64)))
        };
        Zone {
            rows: group.num_rows() as usize,
            ts_ms: int(stats(0)).unwrap_or((i64::MIN, i64::MAX)),
            metrics: std::array::from_fn(metric),
        }
    }

    pub(crate) fn all(meta: &ParquetMetaData) -> Arc<[Zone]> {
        meta.row_groups().iter().map(Zone::new).collect()
    }

    pub fn metric(&self, m: Metric) -> Option<(u64, u64)> {
        self.metrics[m as usize - FIRST_METRIC]
    }

    fn may_match(&self, f: &Filter) -> bool {
        self.ts_ms.0 < f.ts_ms.end
            && self.ts_ms.1 >= f.ts_ms.start
            && f.at_least
                .is_none_or(|(m, least)| self.metric(m).is_some_and(|(_, hi)| hi >= least))
    }
}

/// Welche Zeilen gebraucht werden. Beide Bedingungen gelten zusammen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Filter {
    pub ts_ms: Range<i64>,
    /// Nur Zeilen, deren Wert mindestens so groß ist. Zeilen ohne Wert fallen weg.
    pub at_least: Option<(Metric, u64)>,
}

/// Ergebnis von [`crate::Ingestor::scan`]: genau die passenden Zeilen, Spalten wie [`crate::schema`].
#[derive(Debug, Default)]
pub struct Scan {
    /// Innerhalb einer Datei nach Zeit geordnet, darüber hinaus nicht.
    pub batches: Vec<RecordBatch>,
    /// Blöcke in den Dateien des Mandanten.
    pub blocks: usize,
    /// Davon allein nach der Zone-Map übersprungen.
    pub skipped: usize,
    /// Davon gelesen und entpackt. Der Rest kam aus dem Cache.
    pub decoded: usize,
}

impl Scan {
    pub fn rows(&self) -> usize {
        self.batches.iter().map(RecordBatch::num_rows).sum()
    }

    fn keep(&mut self, rows: &RecordBatch, f: &Filter, whole: bool) -> Result<()> {
        let mut part = if whole { rows.clone() } else { in_time(rows, &f.ts_ms)? };
        if let Some((m, least)) = f.at_least {
            let values = part.column(m as usize).as_primitive::<UInt64Type>();
            let hit = BooleanArray::from_unary(values, |v| v >= least);
            part = filter_record_batch(&part, &hit)?; // Fehlt der Wert, zählt die Zeile als nicht passend.
        }
        if part.num_rows() > 0 {
            self.batches.push(part);
        }
        Ok(())
    }
}

fn in_time(rows: &RecordBatch, range: &Range<i64>) -> Result<RecordBatch> {
    let ts = rows.column(0).as_primitive::<Int64Type>();
    if ts.values().is_sorted() {
        let from = ts.values().partition_point(|t| *t < range.start);
        let to = ts.values().partition_point(|t| *t < range.end);
        return Ok(rows.slice(from, to.saturating_sub(from)));
    }
    Ok(filter_record_batch(
        rows,
        &BooleanArray::from_unary(ts, |t| range.contains(&t)),
    )?)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Key {
    tenant: TenantId,
    file: Arc<Path>,
    block: usize,
}

#[derive(Debug, Default)]
struct Blocks {
    map: HashMap<Key, (RecordBatch, u64)>,
    bytes: usize,
    clock: u64,
}

/// Zuletzt gebrauchte Blöcke, entpackt. Die Sperre hält nur für einen Zugriff auf die Tabelle, nie über E/A.
#[derive(Debug)]
pub(crate) struct Cache {
    budget: usize,
    blocks: Mutex<Blocks>,
}

impl Cache {
    pub fn new(budget: usize) -> Cache {
        Cache {
            budget,
            blocks: Mutex::default(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Blocks> {
        self.blocks.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn get(&self, key: &Key) -> Option<RecordBatch> {
        let mut b = self.lock();
        b.clock += 1;
        let now = b.clock;
        let (rows, used) = b.map.get_mut(key)?;
        *used = now;
        Some(rows.clone())
    }

    fn put(&self, key: Key, rows: &RecordBatch, slot: &Slot) {
        let size = rows.get_array_memory_size();
        if size > self.budget {
            return;
        }
        let mut b = self.lock();
        // Unter der Sperre prüfen: `erase` leert erst den Stand und dann den Cache. Entweder sehen wir den
        // leeren Stand, oder `forget` kommt nach uns.
        if !slot.load().files.iter().any(|f| f.path == key.file) {
            return;
        }
        b.clock += 1;
        let now = b.clock;
        b.bytes += size;
        if let Some((old, _)) = b.map.insert(key, (rows.clone(), now)) {
            b.bytes -= old.get_array_memory_size(); // Zwei Leser haben denselben Block entpackt.
        }
        while b.bytes > self.budget {
            // Ein Block ist rund 1 MiB groß, es sind also wenige.
            let Some(oldest) = b.map.iter().min_by_key(|(_, (_, used))| *used).map(|(k, _)| k.clone()) else {
                break;
            };
            let gone = b.map.remove(&oldest).map_or(0, |(r, _)| r.get_array_memory_size());
            b.bytes -= gone;
        }
    }

    /// Vergisst alles von diesem Mandanten.
    pub fn forget(&self, tenant: &TenantId) {
        let mut b = self.lock();
        b.map.retain(|k, _| k.tenant != *tenant);
        b.bytes = b.map.values().map(|(r, _)| r.get_array_memory_size()).sum();
    }

    #[cfg(test)]
    fn holds(&self, tenant: &TenantId) -> bool {
        self.lock().map.keys().any(|k| k.tenant == *tenant)
    }
}

pub(crate) fn scan(tenant: &TenantId, slot: &Slot, now: &Snapshot, cache: &Cache, f: &Filter) -> Result<Scan> {
    let mut out = Scan::default();
    for file in &now.files {
        out.blocks += file.zones.len();
        let wanted: Vec<usize> = (0..file.zones.len()).filter(|&i| file.zones[i].may_match(f)).collect();
        out.skipped += file.zones.len() - wanted.len();
        let key = |block: usize| Key {
            tenant: tenant.clone(),
            file: file.path.clone(),
            block,
        };
        let mut found: Vec<Option<RecordBatch>> = wanted.iter().map(|&i| cache.get(&key(i))).collect();
        let missing: Vec<usize> = (0..wanted.len()).filter(|&n| found[n].is_none()).collect();
        if !missing.is_empty() {
            out.decoded += missing.len();
            let blocks: Vec<usize> = missing.iter().map(|&n| wanted[n]).collect();
            for (&n, rows) in missing
                .iter()
                .zip(table::read_blocks(&file.path, tenant.as_str(), &blocks)?)
            {
                cache.put(key(wanted[n]), &rows, slot);
                found[n] = Some(rows);
            }
        }
        for (i, rows) in wanted.into_iter().zip(found.into_iter().flatten()) {
            let (lo, hi) = file.zones[i].ts_ms;
            out.keep(&rows, f, f.ts_ms.contains(&lo) && f.ts_ms.contains(&hi))?;
        }
    }
    for h in &now.hot {
        out.keep(&h.rows, f, false)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::DataFile;

    fn slot(files: &[&str]) -> Slot {
        let file = |p: &&str| DataFile {
            lo: 1,
            hi: 1,
            rows: 1,
            span: (0, 0),
            path: Path::new(p).into(),
            zones: Arc::new([]),
        };
        let files = files.iter().map(file).collect();
        Arc::new(arc_swap::ArcSwap::from_pointee(Snapshot { hot: vec![], files }))
    }

    fn key(tenant: &str, file: &str, block: usize) -> Key {
        Key {
            tenant: TenantId::new(tenant).unwrap(),
            file: Path::new(file).into(),
            block,
        }
    }

    #[test]
    fn the_cache_stays_in_budget_and_drops_the_least_used() {
        let rows = crate::table::batch(&[]).unwrap();
        let size = rows.get_array_memory_size();
        let (cache, slot) = (Cache::new(2 * size), slot(&["f"]));
        cache.put(key("a", "f", 0), &rows, &slot);
        cache.put(key("a", "f", 1), &rows, &slot);
        assert!(cache.get(&key("a", "f", 0)).is_some());
        cache.put(key("a", "f", 2), &rows, &slot);
        cache.put(key("a", "f", 2), &rows, &slot);
        let there = |b| cache.get(&key("a", "f", b)).is_some();
        assert_eq!([0, 1, 2].map(there), [true, false, true]);
        assert_eq!(cache.lock().bytes, 2 * size);
    }

    /// Ein Leser, der vor `erase` begonnen hat, darf danach nichts mehr ablegen.
    #[test]
    fn nothing_erased_gets_back_into_the_cache() {
        let rows = crate::table::batch(&[]).unwrap();
        let (cache, slot) = (Cache::new(usize::MAX), slot(&["f"]));
        cache.put(key("a", "f", 0), &rows, &slot);
        cache.put(key("b", "f", 0), &rows, &slot);
        slot.store(Arc::default());
        cache.forget(&TenantId::new("a").unwrap());
        cache.put(key("a", "f", 0), &rows, &slot);
        assert!(!cache.holds(&TenantId::new("a").unwrap()));
        assert!(cache.get(&key("b", "f", 0)).is_some(), "Nachbar getroffen");
        assert_eq!(cache.lock().bytes, rows.get_array_memory_size());
    }
}
