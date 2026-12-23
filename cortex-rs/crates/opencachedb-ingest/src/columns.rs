//! Spalten eines Pakets als Bytes im WAL, ohne Arrow-IPC: dieselben Puffer wie im Speicher, davor 16 Byte.
//!
//! ```text
//! masken u32 | bytes in event u32 | bytes in query_hash u32 | 0 u32
//! je Spalte wie in LAYOUT:  [Maske, wenn Bit i in `masken` steht: 1 Bit je Zeile, 0 heißt fehlt]
//!     i64, u64: 8 Byte je Zeile     bool: 1 Bit je Zeile     str: zeilen + 1 Enden als i32, dann die Bytes
//! ```
//!
//! Little-endian, Bits ab dem niedrigsten, jeder Puffer mit Nullen auf 8 Byte aufgefüllt. Alle Längen folgen aus der
//! Zeilenzahl im Rahmen und den 16 Byte davor. Arrow-IPC schickte stattdessen je Paket einen Flatbuffer mit, der jede
//! Spalte neu beschreibt: rund 1 KiB, auch für eine einzige Zeile.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, UInt64Type};
use arrow_array::{Array, ArrayRef, BooleanArray, Int64Array, RecordBatch, StringArray, UInt64Array};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::DataType;

use crate::table::SCHEMA;

/// Steht im Kopf jedes Segments. Ein Segment mit anderen Spalten wird so erkannt statt falsch gelesen.
pub(crate) const LAYOUT: &[u8] = b"ts_ms i64,event str,query_hash str?,hit bool?,latency_us u64?,cost_tokens u64?,\
lesson_row_id u64?,injected_tokens u64?,prevented_tokens u64?,prevented_error bool?";

const HEAD: usize = 16;
/// Bis hierhin ist eine Kopie am Stück billiger als viele winzige Stücke in `writev`.
const COPY_BELOW: usize = 8 << 10;

fn padding(len: usize) -> usize {
    len.next_multiple_of(8) - len
}

/// Die Puffer von `rows` (Spalten wie [`SCHEMA`]), ohne Kopie, solange sie nicht klein oder krumm ausgeschnitten sind.
/// Zusammen ein Vielfaches von 8 Byte. `None`: eine Textspalte passt nicht in das Format.
pub(crate) fn encode(rows: &RecordBatch) -> Option<Vec<Buffer>> {
    let (mut masks, mut sizes, mut body) = (0u32, Vec::with_capacity(2), Vec::with_capacity(32));
    for (i, c) in rows.columns().iter().enumerate() {
        if let Some(n) = c.nulls().filter(|n| n.null_count() > 0) {
            masks |= 1 << i;
            body.push(n.inner().sliced());
        }
        match c.data_type() {
            DataType::Int64 => body.push(c.as_primitive::<Int64Type>().values().inner().clone()),
            DataType::UInt64 => body.push(c.as_primitive::<UInt64Type>().values().inner().clone()),
            DataType::Boolean => body.push(c.as_boolean().values().sliced()),
            DataType::Utf8 => {
                let c = c.as_string::<i32>();
                let ends = c.offsets();
                let (first, last) = (ends[0], ends[ends.len() - 1]);
                // Ein Ausschnitt beginnt nicht bei 0. Auf der Platte tut er es immer.
                body.push(if first == 0 {
                    ends.inner().inner().clone()
                } else {
                    Buffer::from_vec(ends.iter().map(|e| e - first).collect::<Vec<i32>>())
                });
                let len = (last - first) as usize;
                sizes.push(u32::try_from(len).ok()?);
                body.push(c.values().slice_with_length(first as usize, len));
            }
            _ => return None,
        }
    }
    let [event, hash] = sizes[..] else { return None };
    let head: Vec<u8> = [masks, event, hash, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let len: usize = body.iter().map(|b| b.len().next_multiple_of(8)).sum();
    if len < COPY_BELOW {
        let mut all = Vec::with_capacity(HEAD + len);
        all.extend_from_slice(&head);
        for b in &body {
            all.extend_from_slice(b);
            all.resize(all.len().next_multiple_of(8), 0);
        }
        return Some(vec![Buffer::from_vec(all)]);
    }
    let zeros = Buffer::from_vec(vec![0u8; 8]);
    let mut out = Vec::with_capacity(1 + 2 * body.len());
    out.push(Buffer::from_vec(head));
    for b in body {
        let pad = padding(b.len());
        out.push(b);
        if pad > 0 {
            out.push(zeros.slice_with_length(0, pad));
        }
    }
    Some(out)
}

struct Reader<'a> {
    all: &'a Buffer,
    at: usize,
}

impl Reader<'_> {
    /// Die nächsten `len` Byte als Ausschnitt desselben Speichers.
    fn take(&mut self, len: usize) -> Option<Buffer> {
        let end = self.at.checked_add(len)?;
        let next = end.checked_next_multiple_of(8)?;
        if next > self.all.len() {
            return None;
        }
        let b = self.all.slice_with_length(self.at, len);
        self.at = next;
        Some(b)
    }
    fn bits(&mut self, rows: usize) -> Option<BooleanBuffer> {
        Some(BooleanBuffer::new(self.take(rows.div_ceil(8))?, 0, rows))
    }
}

/// Die Umkehrung von [`encode`]. `all` muss im Speicher auf 8 Byte ausgerichtet sein. `None`: die Bytes sind kein
/// Paket mit `rows` Zeilen; geprüft wird alles, worauf sich Arrow später verlässt.
pub(crate) fn decode(all: &Buffer, rows: usize) -> Option<RecordBatch> {
    if all.as_ptr().align_offset(8) != 0 {
        return None;
    }
    let head = all.get(..HEAD)?;
    let word = |i: usize| u32::from_le_bytes(head[4 * i..4 * i + 4].try_into().expect("vier Bytes"));
    if word(3) != 0 || word(0) >> SCHEMA.fields().len() != 0 {
        return None;
    }
    let mut texts = [word(1) as usize, word(2) as usize].into_iter();
    let mut r = Reader { all, at: HEAD };
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(SCHEMA.fields().len());
    for (i, f) in SCHEMA.fields().iter().enumerate() {
        let nulls = match word(0) >> i & 1 {
            0 => None,
            _ => Some(NullBuffer::new(r.bits(rows)?)),
        };
        columns.push(match f.data_type() {
            DataType::Int64 => {
                let v = ScalarBuffer::new(r.take(rows.checked_mul(8)?)?, 0, rows);
                Arc::new(Int64Array::try_new(v, nulls).ok()?)
            }
            DataType::UInt64 => {
                let v = ScalarBuffer::new(r.take(rows.checked_mul(8)?)?, 0, rows);
                Arc::new(UInt64Array::try_new(v, nulls).ok()?)
            }
            DataType::Boolean => Arc::new(BooleanArray::new(r.bits(rows)?, nulls)),
            _ => {
                let n = rows.checked_add(1)?;
                let ends = ScalarBuffer::<i32>::new(r.take(n.checked_mul(4)?)?, 0, n);
                let len = texts.next()?;
                // `OffsetBuffer::new` bräche bei falschen Enden ab, statt sie zu melden.
                let whole = ends[0] == 0 && ends[rows] as usize == len && ends.is_sorted();
                let bytes = whole.then(|| r.take(len))??;
                Arc::new(StringArray::try_new(OffsetBuffer::new(ends), bytes, nulls).ok()?)
            }
        });
    }
    // Weist auch Lücken in Spalten ab, die keine haben dürfen.
    let batch = RecordBatch::try_new(SCHEMA.clone(), columns).ok()?;
    (r.at == all.len()).then_some(batch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table;
    use crate::{EventKind, UsageEvent};

    fn events(n: usize) -> Vec<UsageEvent> {
        (0..n)
            .map(|i| UsageEvent {
                ts_ms: i as i64 - 5,
                event: [EventKind::Query, EventKind::Recall, EventKind::Credit][i % 3],
                query_hash: (i % 4 != 0).then(|| "ä".repeat(i % 7)),
                hit: (i % 5 != 0).then_some(i % 2 == 0),
                latency_us: Some(i as u64),
                cost_tokens: None,
                lesson_row_id: (i % 9 == 0).then_some(u64::MAX),
                injected_tokens: Some(0),
                prevented_tokens: (i > 3).then_some(7),
                prevented_error: Some(i % 3 == 0),
            })
            .collect()
    }

    /// Alles am Stück und auf 8 Byte ausgerichtet, wie es aus der Datei kommt.
    fn joined(parts: &[Buffer]) -> Buffer {
        let mut all = arrow_buffer::MutableBuffer::new(0);
        parts.iter().for_each(|p| all.extend_from_slice(p));
        all.into()
    }

    #[test]
    fn the_layout_names_the_columns_of_the_schema() {
        let columns: Vec<String> = SCHEMA
            .fields()
            .iter()
            .map(|f| {
                let kind = match f.data_type() {
                    DataType::Int64 => "i64",
                    DataType::UInt64 => "u64",
                    DataType::Boolean => "bool",
                    DataType::Utf8 => "str",
                    other => panic!("{other} kennt das Format nicht"),
                };
                format!("{} {kind}{}", f.name(), if f.is_nullable() { "?" } else { "" })
            })
            .collect();
        assert_eq!(columns.join(",").as_bytes(), LAYOUT);
    }

    /// Auch krumme Ausschnitte, deren Bits und Textenden nicht am Anfang eines Puffers beginnen.
    #[test]
    fn every_slice_survives() {
        let whole = table::batch(&events(3000)).unwrap();
        for (from, n) in [
            (0, 0),
            (0, 1),
            (7, 1),
            (0, 63),
            (3, 64),
            (8, 65),
            (0, 3000),
            (1, 2999),
            (16, 2500),
        ] {
            let rows = whole.slice(from, n);
            let parts = encode(&rows).unwrap();
            let all = joined(&parts);
            assert_eq!(all.len() % 8, 0);
            assert_eq!(decode(&all, n).unwrap(), rows, "{from}..+{n}");
            assert!(decode(&all, n + 64).is_none());
        }
    }

    #[test]
    fn large_columns_are_written_from_where_they_are() {
        let rows = table::batch(&events(3000)).unwrap();
        let ts = rows.column(0).as_primitive::<Int64Type>().values().inner().as_ptr();
        assert!(encode(&rows).unwrap().iter().any(|b| b.as_ptr() == ts));
    }

    #[test]
    fn a_single_row_costs_no_more_than_its_columns() {
        let rows = table::batch(&events(1)).unwrap();
        let bytes: usize = encode(&rows).unwrap().iter().map(Buffer::len).sum();
        assert!(bytes <= 200, "{bytes}");
    }

    #[test]
    fn bytes_that_are_no_batch_are_none() {
        let n = 40;
        let good = joined(&encode(&table::batch(&events(n)).unwrap()).unwrap()).to_vec();
        let read = |b: &[u8]| decode(&Buffer::from_slice_ref(b), n);
        assert!(read(&good).is_some());
        let set = |at: usize, v: u32| {
            let mut b = good.clone();
            b[at..at + 4].copy_from_slice(&v.to_le_bytes());
            read(&b)
        };
        assert!((0..good.len()).step_by(8).all(|len| read(&good[..len]).is_none()));
        assert!(read(&[&good[..], &[0; 8]].concat()).is_none(), "Rest dahinter");
        assert!(set(12, 1).is_none(), "das vierte Wort ist 0");
        assert!(set(0, 1 << 10).is_none(), "Maske ohne Spalte");
        assert!(
            set(4, u32::MAX).is_none() && set(8, u32::MAX).is_none(),
            "Länge über das Ende"
        );
        let ends = HEAD + 8 * n; // `ts_ms` hat keine Maske, danach kommen die Enden von `event`.
        assert!(set(ends, 1).is_none(), "beginnt nicht bei 0");
        assert!(
            set(ends + 4, u32::MAX).is_none() && set(ends + 4, 1000).is_none(),
            "nicht aufsteigend"
        );
        let mut b = good.clone();
        b[ends + (4 * (n + 1)).next_multiple_of(8)] = 0xff;
        assert!(read(&b).is_none(), "kein UTF-8");
    }
}
