//! Spalten von `usage_events`: im Speicher und im WAL ohne Mandant (der steht am Paket), in den
//! Parquet-Dateien mit `tenant_id` als erster Spalte.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;
use std::sync::{Arc, LazyLock};

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{Array, ArrayRef, BooleanArray, Int64Array, RecordBatch, StringArray, UInt32Array, UInt64Array};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use arrow_select::concat::concat_batches;
use arrow_select::take::take_record_batch;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::metadata::SortingColumn;
use parquet::file::properties::WriterProperties;
use parquet::schema::types::ColumnPath;

use crate::scan::Zone;
use crate::{files, IngestError, Result};

/// Längster erlaubter `query_hash`; begrenzt mit `max_rows` den Speicher im Puffer.
pub const MAX_HASH_BYTES: usize = 128;

/// Zeilen je Row-Group. Klein genug, dass Minimum und Maximum von `ts_ms` einen einzelnen Tag
/// eingrenzen, groß genug für die Kompression.
pub const ROW_GROUP_ROWS: usize = 16_384;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    Query,
    Recall,
    Credit,
}

impl EventKind {
    pub fn as_str(self) -> &'static str {
        match self {
            EventKind::Query => "query",
            EventKind::Recall => "recall",
            EventKind::Credit => "credit",
        }
    }
}

/// Eine Zeile. Der Mandant steht mit Absicht nicht hier, sondern am Paket.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsageEvent {
    pub ts_ms: i64,
    pub event: EventKind,
    pub query_hash: Option<String>,
    pub hit: Option<bool>,
    pub latency_us: Option<u64>,
    pub cost_tokens: Option<u64>,
    pub lesson_row_id: Option<u64>,
    pub injected_tokens: Option<u64>,
    pub prevented_tokens: Option<u64>,
    pub prevented_error: Option<bool>,
}

/// Schema im Speicher und im WAL.
pub(crate) static SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    Arc::new(Schema::new(vec![
        Field::new("ts_ms", DataType::Int64, false),
        Field::new("event", DataType::Utf8, false),
        Field::new("query_hash", DataType::Utf8, true),
        Field::new("hit", DataType::Boolean, true),
        Field::new("latency_us", DataType::UInt64, true),
        Field::new("cost_tokens", DataType::UInt64, true),
        Field::new("lesson_row_id", DataType::UInt64, true),
        Field::new("injected_tokens", DataType::UInt64, true),
        Field::new("prevented_tokens", DataType::UInt64, true),
        Field::new("prevented_error", DataType::Boolean, true),
    ]))
});

/// Schema in den Parquet-Dateien.
static FILE_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    let mut fields = vec![Arc::new(Field::new("tenant_id", DataType::Utf8, false))];
    fields.extend(SCHEMA.fields().iter().cloned());
    Arc::new(Schema::new(fields))
});

/// `None`, wenn nichts fehlt. `collect_bool` packt 64 Bits auf einmal, ohne Verzweigung je Zeile.
fn nulls(r: &[UsageEvent], some: impl Fn(&UsageEvent) -> bool) -> Option<NullBuffer> {
    let n = NullBuffer::new(BooleanBuffer::collect_bool(r.len(), |i| some(&r[i])));
    (n.null_count() > 0).then_some(n)
}

fn num(r: &[UsageEvent], f: impl Fn(&UsageEvent) -> Option<u64>) -> ArrayRef {
    let values: Vec<u64> = r.iter().map(|e| f(e).unwrap_or(0)).collect();
    Arc::new(UInt64Array::new(values.into(), nulls(r, |e| f(e).is_some())))
}

fn flag(r: &[UsageEvent], f: impl Fn(&UsageEvent) -> Option<bool>) -> ArrayRef {
    let values = BooleanBuffer::collect_bool(r.len(), |i| f(&r[i]) == Some(true));
    Arc::new(BooleanArray::new(values, nulls(r, |e| f(e).is_some())))
}

/// Ein Durchlauf für die Längen, einer für die Bytes: jeder Puffer wird genau einmal angelegt.
fn text<'a>(r: &'a [UsageEvent], f: impl Fn(&'a UsageEvent) -> Option<&'a str>) -> Result<ArrayRef> {
    let offsets = OffsetBuffer::<i32>::from_lengths(r.iter().map(|e| f(e).map_or(0, str::len)));
    let mut bytes = Vec::with_capacity(offsets.last() as usize);
    for s in r.iter().filter_map(&f) {
        bytes.extend_from_slice(s.as_bytes());
    }
    let missing = NullBuffer::new(r.iter().map(|e| f(e).is_some()).collect());
    let nulls = (missing.null_count() > 0).then_some(missing);
    Ok(Arc::new(StringArray::try_new(offsets, Buffer::from_vec(bytes), nulls)?))
}

/// Zeilen zu Spalten: die einzige Kopie auf dem Schreibweg.
pub(crate) fn batch(r: &[UsageEvent]) -> Result<RecordBatch> {
    let ts: Vec<i64> = r.iter().map(|e| e.ts_ms).collect();
    Ok(RecordBatch::try_new(
        SCHEMA.clone(),
        vec![
            Arc::new(Int64Array::from(ts)),
            text(r, |e| Some(e.event.as_str()))?,
            text(r, |e| e.query_hash.as_deref())?,
            flag(r, |e| e.hit),
            num(r, |e| e.latency_us),
            num(r, |e| e.cost_tokens),
            num(r, |e| e.lesson_row_id),
            num(r, |e| e.injected_tokens),
            num(r, |e| e.prevented_tokens),
            flag(r, |e| e.prevented_error),
        ],
    )?)
}

/// Prüft fremde Spalten und gibt sie mit genau [`SCHEMA`] zurück. Kopiert nur, wenn die Puffer viel größer
/// sind als die Zeilen: sonst hielte ein kleiner Ausschnitt den ganzen Ursprung im Speicher.
pub(crate) fn admit(rows: &RecordBatch, max_rows: usize) -> Result<RecordBatch> {
    if rows.schema().fields() != SCHEMA.fields() {
        return Err(IngestError::Schema);
    }
    if rows.num_rows() == 0 {
        return Err(IngestError::EmptyBatch);
    }
    let hashes = rows.column(2).as_string::<i32>();
    let long = |i| hashes.value_length(i) as usize > MAX_HASH_BYTES;
    if rows.num_rows() > max_rows || (0..hashes.len()).any(long) {
        return Err(IngestError::TooLarge);
    }
    let known = |e: Option<&str>| matches!(e, Some("query" | "recall" | "credit"));
    if !rows.column(1).as_string::<i32>().iter().all(known) {
        return Err(IngestError::Schema);
    }
    // Ohne Metadaten des Aufrufers.
    let rows = RecordBatch::try_new(SCHEMA.clone(), rows.columns().to_vec())?;
    let (held, used) = memory(&rows)?;
    if held <= 2 * used + 4096 {
        return Ok(rows);
    }
    let all = UInt32Array::from_iter_values(0..rows.num_rows() as u32);
    Ok(take_record_batch(&rows, &all)?)
}

/// Bytes, die ein Paket am Leben hält, und Bytes, die seine Zeilen brauchen. Mehrere Spalten dürfen sich
/// eine Belegung teilen; sie zählt einmal.
fn memory(rows: &RecordBatch) -> Result<(usize, usize)> {
    let (mut held, mut used) = (BTreeMap::new(), 0);
    for c in rows.columns() {
        let data = c.to_data();
        used += data.get_slice_memory_size()?;
        for b in data.buffers().iter().chain(data.nulls().map(|n| n.buffer())) {
            held.insert(b.data_ptr(), b.capacity());
        }
    }
    Ok((held.values().sum(), used))
}

/// Fügt Pakete zusammen und sortiert stabil nach `ts_ms`. Schon sortierte Daten werden nicht kopiert.
pub(crate) fn merge<'a>(parts: impl IntoIterator<Item = &'a RecordBatch>) -> Result<RecordBatch> {
    let all = concat_batches(&SCHEMA, parts)?;
    let ts = all.column(0).as_primitive::<Int64Type>().values();
    if ts.is_sorted() {
        return Ok(all);
    }
    let mut order: Vec<u32> = (0..ts.len() as u32).collect();
    order.sort_by_key(|&i| ts[i as usize]); // stabil, und schnell bei schon sortierten Abschnitten
    Ok(take_record_batch(&all, &UInt32Array::from(order))?)
}

fn properties() -> WriterProperties {
    WriterProperties::builder()
        // Wörterbuch ist Vorgabe des Writers; er fällt je Spalte selbst zurück, wenn es sich nicht lohnt.
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_max_row_group_row_count(Some(ROW_GROUP_ROWS))
        // Zeitstempel sind sortiert: nur die Abstände speichern.
        .set_column_dictionary_enabled(ColumnPath::from("ts_ms"), false)
        .set_column_encoding(ColumnPath::from("ts_ms"), Encoding::DELTA_BINARY_PACKED)
        .set_sorting_columns(Some(vec![
            SortingColumn {
                column_idx: 0,
                descending: false,
                nulls_first: false,
            },
            SortingColumn {
                column_idx: 1,
                descending: false,
                nulls_first: false,
            },
        ]))
        // Ungekürzt: der Leser prüft den Mandanten an Minimum und Maximum der Spalte.
        .set_statistics_truncate_length(None)
        .build()
}

/// Schreibt eine ganze, nach `ts_ms` sortierte Datei. Syncen muss der Aufrufer.
pub(crate) fn write(file: &File, tenant: &str, rows: &RecordBatch) -> Result<Arc<[Zone]>> {
    let mut w = ArrowWriter::try_new(file, FILE_SCHEMA.clone(), Some(properties()))?;
    // In Scheiben, damit die Mandantenspalte nie größer wird als eine Row-Group.
    for from in (0..rows.num_rows()).step_by(ROW_GROUP_ROWS) {
        let part = rows.slice(from, ROW_GROUP_ROWS.min(rows.num_rows() - from));
        let tenants = StringArray::from_iter_values(std::iter::repeat_n(tenant, part.num_rows()));
        let mut columns: Vec<ArrayRef> = vec![Arc::new(tenants)];
        columns.extend(part.columns().iter().cloned());
        w.write(&RecordBatch::try_new(FILE_SCHEMA.clone(), columns)?)?;
    }
    Ok(Zone::all(&w.close()?))
}

fn open(path: &Path) -> Result<ParquetRecordBatchReaderBuilder<File>> {
    files::regular(path)?;
    Ok(ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?)
}

/// Liest eine Datei ohne die Spalte `tenant_id` und weist fremde Zeilen ab.
pub(crate) fn read(path: &Path, tenant: &str) -> Result<Vec<RecordBatch>> {
    own_rows(open(path)?, path, tenant)
}

/// Wie [`read`], aber nur diese Row-Groups, je eine als Paket.
pub(crate) fn read_blocks(path: &Path, tenant: &str, blocks: &[usize]) -> Result<Vec<RecordBatch>> {
    files::regular(path)?;
    let file = File::open(path)?;
    let meta = ArrowReaderMetadata::load(&file, Default::default())?;
    let mut out = Vec::with_capacity(blocks.len());
    for &i in blocks {
        let one = ParquetRecordBatchReaderBuilder::new_with_metadata(file.try_clone()?, meta.clone());
        let rows = own_rows(one.with_row_groups(vec![i]), path, tenant)?;
        out.push(concat_batches(&SCHEMA, &rows)?);
    }
    Ok(out)
}

fn own_rows(file: ParquetRecordBatchReaderBuilder<File>, path: &Path, tenant: &str) -> Result<Vec<RecordBatch>> {
    let mut out = Vec::new();
    for b in file.with_batch_size(ROW_GROUP_ROWS).build()? {
        let b = b?;
        let own = |t: &StringArray| t.null_count() == 0 && t.iter().all(|t| t == Some(tenant));
        if b.schema().fields() != FILE_SCHEMA.fields() || !own(b.column(0).as_string()) {
            return Err(IngestError::Corrupt(path.to_owned()));
        }
        out.push(b.project(&(1..b.num_columns()).collect::<Vec<_>>())?);
    }
    Ok(out)
}

/// Zone-Maps aus dem Fuß der Datei.
pub(crate) fn zones(path: &Path) -> Result<Arc<[Zone]>> {
    let r = open(path)?;
    // Vor dem Auszug prüfen: er greift Spalten über ihren Platz.
    if r.schema().fields() != FILE_SCHEMA.fields() {
        return Err(IngestError::Corrupt(path.to_owned()));
    }
    Ok(Zone::all(r.metadata()))
}
