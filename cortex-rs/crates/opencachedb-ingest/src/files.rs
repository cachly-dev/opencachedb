//! Parquet-Dateien eines Mandanten: Namen, Bestand, Schreiben.
//!
//! `s<lo>-<hi>.parquet` enthält alle Zeilen des Mandanten aus den WAL-Segmenten `lo` bis `hi`. Eine
//! Datei mit weiterem Bereich ersetzt jede, die darin liegt. Der Name ist damit das ganze
//! Verzeichnis: es gibt keine Manifest-Datei, die nach einem Absturz abweichen könnte.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::RecordBatch;

use crate::scan::Zone;
use crate::wal::sync_dir;
use crate::{table, IngestError, Result, TenantId, TABLE_DIR};

/// Kleinster und größter `ts_ms` aller Blöcke. Fehlt im Fuß eine Angabe, gilt der Block als beliebig alt und
/// beliebig neu: seine Datei läuft nie ab.
fn span_of(zones: &[Zone]) -> (i64, i64) {
    zones
        .iter()
        .fold((i64::MAX, i64::MIN), |a, z| (a.0.min(z.ts_ms.0), a.1.max(z.ts_ms.1)))
}

/// Eine fertige Datei. Unveränderlich.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataFile {
    /// Erstes und letztes WAL-Segment, dessen Zeilen darin stehen.
    pub lo: u64,
    pub hi: u64,
    pub rows: usize,
    /// Kleinster und größter `ts_ms` darin.
    pub span: (i64, i64),
    pub path: Arc<Path>,
    /// Minimum und Maximum je Block, in der Reihenfolge der Datei.
    pub zones: Arc<[Zone]>,
}

pub(crate) fn range(name: &str) -> Option<(u64, u64)> {
    let (lo, hi) = name.strip_prefix('s')?.strip_suffix(".parquet")?.split_once('-')?;
    let nr = |s: &str| (s.len() == 16).then(|| u64::from_str_radix(s, 16).ok()).flatten();
    Some((nr(lo)?, nr(hi)?))
}

pub(crate) fn dir(root: &Path, tenant: &TenantId) -> PathBuf {
    root.join(tenant.as_str()).join(TABLE_DIR)
}

/// Legt die Verzeichnisse an und weist Symlinks ab, die zu einem fremden Mandanten führen könnten.
fn prepare(root: &Path, tenant: &TenantId) -> Result<PathBuf> {
    let parent = root.join(tenant.as_str());
    let dir = dir(root, tenant);
    for (d, above) in [(parent.as_path(), root), (dir.as_path(), parent.as_path())] {
        match fs::create_dir(d) {
            Ok(()) => sync_dir(above)?,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.into()),
        }
    }
    refuse_symlinks(root, tenant)?;
    Ok(dir)
}

/// Fehlende Verzeichnisse sind in Ordnung, alles andere als ein echtes Verzeichnis nicht.
pub(crate) fn refuse_symlinks(root: &Path, tenant: &TenantId) -> Result<()> {
    for d in [root.join(tenant.as_str()), dir(root, tenant)] {
        match fs::symlink_metadata(&d) {
            Ok(m) if m.is_dir() => {}
            Ok(_) => return Err(IngestError::Symlink(d)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

/// Prüft, dass unter `path` selbst eine normale Datei liegt: kein Link zu einer fremden, keine Pipe, an der
/// das Öffnen hängen bliebe.
pub(crate) fn regular(path: &Path) -> Result<()> {
    if fs::symlink_metadata(path)?.is_file() {
        return Ok(());
    }
    Err(IngestError::Symlink(path.to_owned()))
}

/// Legt eine Datei neu an. Was unter dem Namen lag, verschwindet; einem Link wird nicht gefolgt.
pub(crate) fn create(path: &Path) -> io::Result<File> {
    remove(path)?;
    OpenOptions::new().write(true).create_new(true).open(path)
}

/// Schreiben, fsync, umbenennen, Verzeichnis-fsync: unter ihrem Namen ist eine Datei immer ganz.
pub(crate) fn write(root: &Path, tenant: &TenantId, lo: u64, hi: u64, rows: &RecordBatch) -> Result<DataFile> {
    let dir = prepare(root, tenant)?;
    let path = dir.join(format!("s{lo:016x}-{hi:016x}.parquet"));
    let tmp = Staging(path.with_extension("parquet.tmp"));
    let out = create(&tmp.0)?;
    let zones = table::write(&out, tenant.as_str(), rows)?;
    out.sync_all()?;
    fs::rename(&tmp.0, &path)?;
    sync_dir(&dir)?;
    Ok(DataFile {
        lo,
        hi,
        rows: rows.num_rows(),
        span: span_of(&zones),
        path: path.into(),
        zones,
    })
}

/// Halbfertige Datei; verschwindet bei jedem Fehler. Nach dem Umbenennen gibt es den Namen nicht
/// mehr, das Löschen geht dann ins Leere.
struct Staging(PathBuf);

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Löscht eine Datei; schon weg ist auch gut.
pub(crate) fn remove(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Löscht eine Datendatei, aber nicht durch einen Link hindurch: Dateien verschiedener Mandanten heißen gleich.
pub(crate) fn remove_data(path: &Path) -> Result<()> {
    for d in path.ancestors().skip(1).take(2) {
        match fs::symlink_metadata(d) {
            Ok(m) if m.is_dir() => {}
            Ok(_) => return Err(IngestError::Symlink(d.to_owned())),
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e.into()),
        }
    }
    Ok(remove(path)?)
}

/// Bestand eines Mandanten beim Öffnen: gültige Dateien und die, die eine größere schon ersetzt.
pub(crate) fn scan(root: &Path, tenant: &TenantId) -> Result<(Vec<DataFile>, Vec<PathBuf>)> {
    let dir = dir(root, tenant);
    let list = match fs::read_dir(&dir) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Default::default()),
        r => r?,
    };
    let (mut found, mut replaced) = (Vec::new(), Vec::new());
    for e in list {
        let path = e?.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if let Some((lo, hi)) = range(name) {
            regular(&path)?;
            found.push((lo, hi, path));
        } else if name.strip_suffix(".tmp").and_then(range).is_some() {
            remove(&path)?; // Rest eines Absturzes; die Sperre gehört uns.
        }
    }
    found.sort_by_key(|(lo, hi, _)| (*lo, std::cmp::Reverse(*hi)));
    let mut files: Vec<DataFile> = Vec::new();
    for (lo, hi, path) in found {
        if files.last().is_some_and(|f| hi <= f.hi) {
            replaced.push(path);
        } else {
            let zones = table::zones(&path)?;
            files.push(DataFile {
                lo,
                hi,
                rows: zones.iter().map(|z| z.rows).sum(),
                span: span_of(&zones),
                path: path.into(),
                zones,
            });
        }
    }
    Ok((files, replaced))
}

/// Löscht alles von diesem Mandanten, was vor Segment `before` geschrieben wurde.
pub(crate) fn purge(root: &Path, tenant: &TenantId, before: u64) -> Result<()> {
    refuse_symlinks(root, tenant)?;
    let dir = dir(root, tenant);
    let list = match fs::read_dir(&dir) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        r => r?,
    };
    for e in list {
        let path = e?.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        // Namen ohne Bereich stammen von der alten Ingestion und sind immer älter.
        if range(name.strip_suffix(".tmp").unwrap_or(name)).is_none_or(|(lo, _)| lo < before) {
            remove(&path)?;
        }
    }
    sync_dir(&dir)?;
    Ok(())
}

/// Welche der jüngsten Dateien zusammengehören. Eine ältere kommt dazu, solange sie höchstens doppelt
/// so groß ist wie alle jüngeren zusammen; so wird jede Zeile nur etwa log(n)-mal neu geschrieben.
/// Zusammen überspannen sie höchstens `max_span` Millisekunden: sonst läge jede alte Zeile eines ruhigen
/// Mandanten immer in derselben Datei wie die jüngste und liefe nie ab ([`crate::Ingestor::expire`]).
pub(crate) fn plan(files: &[DataFile], at_least: usize, max_rows: usize, max_span: u64, all: bool) -> Option<usize> {
    let (mut start, mut rows) = (files.len(), 0);
    let (mut lo, mut hi) = (i64::MAX, i64::MIN);
    for (i, f) in files.iter().enumerate().rev() {
        (lo, hi) = (lo.min(f.span.0), hi.max(f.span.1));
        let wide = rows > 0 && hi.abs_diff(lo) > max_span;
        if wide || rows + f.rows > max_rows || (!all && rows > 0 && f.rows > 2 * rows) {
            break;
        }
        rows += f.rows;
        start = i;
    }
    // Eine einzelne Datei würde sich selbst ersetzen und danach als "ersetzt" gelöscht.
    let least = if all { 2 } else { at_least.max(2) };
    (files.len() - start >= least).then_some(start)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files(rows: &[usize]) -> Vec<DataFile> {
        let file = |(i, &rows): (usize, &usize)| DataFile {
            lo: i as u64,
            hi: i as u64,
            rows,
            span: (i as i64, i as i64),
            path: Path::new("x").into(),
            zones: Arc::new([]),
        };
        rows.iter().enumerate().map(file).collect()
    }

    #[test]
    fn small_neighbours_merge_and_large_files_stay() {
        let start = |rows: &[usize]| plan(&files(rows), 4, 1000, u64::MAX, false);
        assert_eq!(start(&[10, 10, 10]), None);
        assert_eq!(start(&[10, 10, 10, 10]), Some(0));
        assert_eq!(start(&[500, 10, 10, 10, 10]), Some(1));
        assert_eq!(start(&[60, 10, 10, 10, 10]), Some(0));
        assert_eq!(start(&[990, 10, 10, 10, 10]), Some(1), "über der Höchstgröße");
        assert_eq!(plan(&files(&[10]), 1, 1000, u64::MAX, false), None, "mit sich selbst");
        assert_eq!(plan(&files(&[500, 10]), 4, 1000, u64::MAX, true), Some(0));
        assert_eq!(plan(&files(&[500]), 4, 1000, u64::MAX, true), None);
        // Zeiten 0 bis 4: mehr als 2 ms Spanne kommen nicht zusammen, auch nicht auf Verlangen.
        assert_eq!(plan(&files(&[10; 5]), 2, 1000, 2, false), Some(2));
        assert_eq!(plan(&files(&[10; 5]), 2, 1000, 0, true), None);
    }

    /// Jede Zeile wird höchstens etwa log2(n)-mal neu geschrieben.
    #[test]
    fn write_amplification_stays_logarithmic() {
        let (mut now, mut written) = (Vec::new(), 0);
        for i in 0..1024u64 {
            now.push(DataFile {
                lo: i,
                hi: i,
                rows: 1,
                span: (0, 0),
                path: Path::new("x").into(),
                zones: Arc::new([]),
            });
            while let Some(s) = plan(&now, 4, usize::MAX, u64::MAX, false) {
                let rows = now[s..].iter().map(|f| f.rows).sum();
                written += rows;
                now.truncate(s);
                now.push(DataFile {
                    lo: 0,
                    hi: i,
                    rows,
                    span: (0, 0),
                    path: Path::new("x").into(),
                    zones: Arc::new([]),
                });
            }
            assert!(now.len() <= 14, "{} Dateien", now.len());
        }
        assert!(written < 1024 * 11, "{written} Zeilen neu geschrieben");
    }

    #[test]
    fn only_exact_names_carry_a_range() {
        assert_eq!(range("s0000000000000001-00000000000000ff.parquet"), Some((1, 255)));
        for bad in [
            "s1-2.parquet",
            "s0000000000000001.parquet",
            "1766000000000-00aa-00000001.parquet",
        ] {
            assert_eq!(range(bad), None);
        }
    }
}
