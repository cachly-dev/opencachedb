//! Parquet-Dateien der Tabelle `records`: die Spalten von `usage_events` plus `record_id`, `seq` und
//! `deleted`.

use std::fs::{self, File};
use std::io;
use std::iter::repeat_n;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, UInt64Type};
use arrow_array::{Array, ArrayRef, BooleanArray, Int64Array, RecordBatch, StringArray, UInt64Array};
use opencachedb_ingest::{EventKind, TenantId, UsageEvent};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, Encoding};
use parquet::file::properties::WriterProperties;

use crate::{HotError, Result, TABLE_DIR};

/// Eine Zeile mit Schlüssel. `event = None` ist ein Tombstone.
pub struct Row<'a> {
    pub key: &'a str,
    pub seq: u64,
    pub event: Option<&'a UsageEvent>,
}

fn batch(tenant: &str, rows: &[Row]) -> Result<RecordBatch> {
    let num = |f: fn(&UsageEvent) -> Option<u64>| {
        Arc::new(UInt64Array::from_iter(rows.iter().map(|r| r.event.and_then(f)))) as ArrayRef
    };
    let flag = |f: fn(&UsageEvent) -> Option<bool>| {
        Arc::new(BooleanArray::from_iter(rows.iter().map(|r| r.event.and_then(f)))) as ArrayRef
    };
    let text = |f: fn(&UsageEvent) -> Option<&str>| {
        Arc::new(StringArray::from_iter(rows.iter().map(|r| r.event.and_then(f)))) as ArrayRef
    };
    let tenants = StringArray::from_iter_values(repeat_n(tenant, rows.len()));
    let keys = StringArray::from_iter_values(rows.iter().map(|r| r.key));
    let seqs = UInt64Array::from_iter_values(rows.iter().map(|r| r.seq));
    let deleted = BooleanArray::from_iter(rows.iter().map(|r| Some(r.event.is_none())));
    let ts = Int64Array::from_iter(rows.iter().map(|r| r.event.map(|e| e.ts_ms)));
    Ok(RecordBatch::try_from_iter_with_nullable([
        ("tenant_id", Arc::new(tenants) as ArrayRef, false),
        ("record_id", Arc::new(keys), false),
        ("seq", Arc::new(seqs), false),
        ("deleted", Arc::new(deleted), false),
        ("ts_ms", Arc::new(ts), true),
        ("event", text(|e| Some(e.event.as_str())), true),
        ("query_hash", text(|e| e.query_hash.as_deref()), true),
        ("hit", flag(|e| e.hit), true),
        ("latency_us", num(|e| e.latency_us), true),
        ("cost_tokens", num(|e| e.cost_tokens), true),
        ("lesson_row_id", num(|e| e.lesson_row_id), true),
        ("injected_tokens", num(|e| e.injected_tokens), true),
        ("prevented_tokens", num(|e| e.prevented_tokens), true),
        ("prevented_error", flag(|e| e.prevented_error), true),
    ])?)
}

/// Legt `<root>/<tenant>/records` dauerhaft an. Ein Symlink auf dem Weg ist ein Fehler: er könnte zu
/// einem fremden Mandanten führen.
pub fn prepare(root: &Path, tenant: &str) -> Result<PathBuf> {
    let home = root.join(tenant);
    let dir = home.join(TABLE_DIR);
    for (d, above) in [(&home, root), (&dir, home.as_path())] {
        match fs::create_dir(d) {
            Err(e) if e.kind() != io::ErrorKind::AlreadyExists => return Err(e.into()),
            _ => {}
        }
        if !fs::symlink_metadata(d)?.is_dir() {
            return Err(HotError::Symlink(d.clone()));
        }
        File::open(above)?.sync_all()?;
    }
    Ok(dir)
}

/// Ob es die Tabelle des Mandanten gibt. Ein Link auf dem Weg dorthin ist ein Fehler. Vor jedem Schreiben und Löschen
/// nötig, nicht nur beim Anlegen: Dateien verschiedener Mandanten heißen ähnlich.
pub fn exists(root: &Path, tenant: &str) -> Result<bool> {
    let home = root.join(tenant);
    for d in [home.join(TABLE_DIR), home] {
        match fs::symlink_metadata(&d) {
            Ok(m) if m.is_dir() => {}
            Ok(_) => return Err(HotError::Symlink(d)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e.into()),
        }
    }
    Ok(true)
}

/// Prüft, dass unter `path` selbst eine normale Datei liegt: kein Link zu einer fremden, keine Pipe, an der das Öffnen
/// hängen bliebe.
pub fn regular(path: &Path) -> Result<()> {
    if fs::symlink_metadata(path)?.is_file() {
        return Ok(());
    }
    Err(HotError::Symlink(path.to_owned()))
}

/// Halbfertige Datei; verschwindet bei jedem Fehler. Nach dem Umbenennen geht das Löschen ins Leere.
struct Staging(PathBuf);

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Schreiben, fsync, umbenennen, Verzeichnis-fsync: unter `dir/name` steht alles oder nichts.
pub fn write(dir: &Path, name: &str, tenant: &str, rows: &[Row]) -> Result<()> {
    let path = dir.join(name);
    let tmp = Staging(path.with_extension("parquet.tmp"));
    let b = batch(tenant, rows)?;
    let mut props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_max_row_group_row_count(Some(122_880))
        // Ungekürzt: der Leser prüft den Mandanten an Minimum und Maximum der Spalte.
        .set_statistics_truncate_length(None);
    // Fast jeder Wert ist anders: ein Wörterbuch kostet hier nur.
    for (column, encoding) in [
        ("record_id", Encoding::DELTA_BYTE_ARRAY),
        ("seq", Encoding::DELTA_BINARY_PACKED),
        ("ts_ms", Encoding::DELTA_BINARY_PACKED),
    ] {
        props = props
            .set_column_dictionary_enabled(column.into(), false)
            .set_column_encoding(column.into(), encoding);
    }
    let mut w = ArrowWriter::try_new(File::create_new(&tmp.0)?, b.schema(), Some(props.build()))?;
    w.write(&b)?;
    w.into_inner()?.sync_all()?;
    fs::rename(&tmp.0, &path)?;
    File::open(dir)?.sync_all()?;
    Ok(())
}

/// Liest eine Datei und prüft, dass jede Zeile dem Mandanten gehört.
pub fn read(path: &Path, tenant: &TenantId, mut f: impl FnMut(Row) -> Result<()>) -> Result<()> {
    let corrupt = || HotError::Corrupt(path.to_owned());
    regular(path)?;
    for b in ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()? {
        let b = b?;
        let column = |c: &str| b.column_by_name(c).ok_or_else(corrupt);
        let text = |c: &str| column(c)?.as_string_opt::<i32>().ok_or_else(corrupt);
        let num = |c: &str| column(c)?.as_primitive_opt::<UInt64Type>().ok_or_else(corrupt);
        let flag = |c: &str| column(c)?.as_boolean_opt().ok_or_else(corrupt);
        let (tenants, keys, seqs, deleted) = (text("tenant_id")?, text("record_id")?, num("seq")?, flag("deleted")?);
        let ts = column("ts_ms")?.as_primitive_opt::<Int64Type>().ok_or_else(corrupt)?;
        let (events, hashes) = (text("event")?, text("query_hash")?);
        let (hits, errors) = (flag("hit")?, flag("prevented_error")?);
        let (latency, cost, lesson) = (num("latency_us")?, num("cost_tokens")?, num("lesson_row_id")?);
        let (injected, prevented) = (num("injected_tokens")?, num("prevented_tokens")?);
        let n = |a: &UInt64Array, i| a.is_valid(i).then(|| a.value(i));
        let bit = |a: &BooleanArray, i| a.is_valid(i).then(|| a.value(i));
        for i in 0..b.num_rows() {
            if tenants.is_null(i) || tenants.value(i) != tenant.as_str() {
                return Err(HotError::ForeignRow(path.to_owned()));
            }
            let event = if deleted.value(i) {
                None
            } else {
                if events.is_null(i) || ts.is_null(i) {
                    return Err(corrupt());
                }
                Some(UsageEvent {
                    ts_ms: ts.value(i),
                    event: match events.value(i) {
                        "query" => EventKind::Query,
                        "recall" => EventKind::Recall,
                        "credit" => EventKind::Credit,
                        _ => return Err(corrupt()),
                    },
                    query_hash: hashes.is_valid(i).then(|| hashes.value(i).to_owned()),
                    hit: bit(hits, i),
                    latency_us: n(latency, i),
                    cost_tokens: n(cost, i),
                    lesson_row_id: n(lesson, i),
                    injected_tokens: n(injected, i),
                    prevented_tokens: n(prevented, i),
                    prevented_error: bit(errors, i),
                })
            };
            f(Row {
                key: keys.value(i),
                seq: seqs.value(i),
                event: event.as_ref(),
            })?;
        }
    }
    Ok(())
}
