//! Angriffe aus dem Audit vom Dezember 2026 (`docs/internal/opencachedb-security-audit-2026-12.md`).
#![cfg(unix)]

mod common;

use std::os::unix::fs::symlink;
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

use common::{vector_for, TempDir};
use cortex_store::{tenant_dir, BrainDescriptor, BrainTable, Options, Store, StoreError, StoreSnapshot, WriteBatch};
use redb::{Database, ReadableTable, TableDefinition};

const DIM: u32 = 64;

fn opts() -> Options {
    Options {
        chunk_rows: 64,
        ..Options::new(DIM)
    }
}

fn brain(root: &Path, tenant: &str, payload: &[u8]) {
    let mut s = Store::open_tenant(root, tenant, opts()).unwrap();
    let mut b = WriteBatch::new();
    b.put("k", payload, &vector_for(1, DIM as usize), 0, 0);
    s.apply(&b).unwrap();
    s.close().unwrap();
}

/// Ändert den einzigen Eintrag und seinen Blob, wie es jemand mit Schreibrecht auf die Datei könnte.
fn tamper(root: &Path, edit: impl Fn(&mut Vec<u8>, &mut Vec<u8>)) {
    const ENTRIES: TableDefinition<u64, &[u8]> = TableDefinition::new("entries");
    const BLOBS: TableDefinition<[u8; 32], &[u8]> = TableDefinition::new("blobs");
    let db = Database::open(root.join("a/meta.redb")).unwrap();
    let w = db.begin_write().unwrap();
    {
        let mut entries = w.open_table(ENTRIES).unwrap();
        let mut blobs = w.open_table(BLOBS).unwrap();
        let mut rec = entries.get(0).unwrap().unwrap().value().to_vec();
        let hash: [u8; 32] = rec[32..64].try_into().unwrap();
        let mut blob = blobs.get(hash).unwrap().unwrap().value().to_vec();
        edit(&mut rec, &mut blob);
        entries.insert(0, rec.as_slice()).unwrap();
        blobs.insert(hash, blob.as_slice()).unwrap();
    }
    w.commit().unwrap();
}

fn all_readers_refuse(root: &Path, what: &str) {
    let corrupt = |r: Result<(), StoreError>, by: &str| {
        assert!(matches!(r, Err(StoreError::Corrupt(_))), "{what}, {by}: {r:?}");
    };
    let s = Store::open_tenant(root, "a", opts()).unwrap();
    corrupt(s.payload(0).map(drop), "payload");
    corrupt(s.verify().map(drop), "verify");
    let snapshot: StoreSnapshot = s.snapshot().unwrap();
    corrupt(snapshot.for_each(|_, _| Ok(())), "snapshot");
}

/// Ein Rahmen von wenigen Kilobytes entpackte sich ohne Grenze, egal welche Länge der Eintrag nennt.
#[test]
fn a_zstd_bomb_is_not_unpacked() {
    let t = TempDir::new("bomb");
    brain(t.path(), "a", b"kurz");
    let zeros = std::io::repeat(0);
    let bomb = {
        use std::io::Read;
        let level = ruzstd::encoding::CompressionLevel::Fastest;
        let mut out = vec![1u8];
        ruzstd::encoding::compress(zeros.take(256 << 20), &mut out, level);
        out
    };
    assert!(bomb.len() < 64 << 10, "{} Bytes", bomb.len());
    tamper(t.path(), |_, blob| *blob = bomb.clone());
    all_readers_refuse(t.path(), "Bombe");
}

/// Die Länge aus dem Eintrag bestimmte, wie viel Speicher vorab belegt wird, und wurde danach nie geprüft.
#[test]
fn a_length_that_does_not_match_is_an_error() {
    for (what, payload) in [("roh", b"kurz".to_vec()), ("zstd", vec![7; 10_000])] {
        for len in [0, 3, u32::MAX] {
            let t = TempDir::new("length");
            brain(t.path(), "a", &payload);
            tamper(t.path(), |rec, _| rec[64..68].copy_from_slice(&len.to_le_bytes()));
            all_readers_refuse(t.path(), what);
        }
    }
}

/// `a` als Link auf `b`: jeder Weg zum Öffnen hätte die Daten von `b` als die von `a` ausgegeben.
#[test]
fn a_tenant_folder_that_is_a_link_is_refused() {
    let t = TempDir::new("link");
    brain(t.path(), "b", b"von b");
    symlink("b", t.path().join("a")).unwrap();
    let is_link = |r: Result<(), StoreError>| assert!(matches!(r, Err(StoreError::Symlink(_))), "{r:?}");
    is_link(Store::open_tenant(t.path(), "a", opts()).map(drop));
    is_link(BrainDescriptor::from_dir(t.path(), "a").map(drop));
    let (mut table, _) = BrainTable::open(t.path()).unwrap();
    is_link(table.wake("a").map(drop));
    let report = table.recover().unwrap();
    assert_eq!(report.failed.len(), 1);
    assert_eq!(table.iter().map(|d| d.tenant).collect::<Vec<_>>(), ["b"]);
}

/// Echter Ordner, aber einzelne Dateien zeigen zum Nachbarn oder sind Pipes, an denen `open` hängen bliebe.
#[test]
fn files_that_are_links_or_pipes_are_refused() {
    for name in ["vectors.slab", "meta.redb", ".brains.cxd"] {
        for pipe in [false, true] {
            let t = TempDir::new("file");
            brain(t.path(), "a", b"von a");
            brain(t.path(), "b", b"von b");
            let of = |tenant: &str| match name {
                ".brains.cxd" => t.path().join(name),
                _ => t.path().join(tenant).join(name),
            };
            let _ = std::fs::remove_file(of("a"));
            if pipe {
                let made = std::process::Command::new("mkfifo").arg(of("a")).status();
                assert!(made.unwrap().success());
            } else {
                let target = match name {
                    ".brains.cxd" => t.path().join("fremd"),
                    _ => of("b"),
                };
                symlink(target, of("a")).unwrap();
            }
            let (tx, rx) = mpsc::channel();
            let root = t.path().to_owned();
            std::thread::spawn(move || {
                tx.send(match name {
                    ".brains.cxd" => BrainTable::open(&root).map(drop),
                    _ => Store::open_tenant(&root, "a", opts()).map(drop),
                })
            });
            let r = rx.recv_timeout(Duration::from_secs(20)).expect("open hängt");
            assert!(matches!(r, Err(StoreError::Symlink(_))), "{name}, Pipe {pipe}: {r:?}");
        }
    }
}

/// Der Index wird unter einem vorhersagbaren Namen gebaut; ein Link dort leerte eine fremde Datei.
#[test]
fn building_the_index_does_not_write_through_a_link() {
    let t = TempDir::new("rbq");
    brain(t.path(), "a", b"von a");
    let victim = t.path().join("opfer");
    std::fs::write(&victim, b"wichtig").unwrap();
    let mut s = Store::open_tenant(t.path(), "a", opts()).unwrap();
    symlink(&victim, t.path().join("a/vectors.rbq.tmp")).unwrap();
    s.build_rabitq().unwrap();
    assert_eq!(std::fs::read(&victim).unwrap(), b"wichtig");
    assert_eq!(s.rabitq_rows(), 1);
    drop(s);
    // Der fertige Index ist abgeleitet: ein Link an seiner Stelle verschwindet, sein Ziel bleibt.
    let index = t.path().join("a/vectors.rbq");
    std::fs::remove_file(&index).unwrap();
    symlink(&victim, &index).unwrap();
    let s = Store::open_tenant(t.path(), "a", opts()).unwrap();
    assert_eq!(s.rabitq_rows(), 0);
    assert!(!index.exists());
    assert_eq!(std::fs::read(&victim).unwrap(), b"wichtig");
}

#[test]
fn no_spelling_of_a_path_is_a_tenant() {
    for bad in [
        "",
        ".",
        "..",
        "../b",
        "a/../b",
        "/b",
        "b/",
        "..\\b",
        "C:b",
        "%2e%2e%2fb",
        "b%00",
        "b\0",
        "b\n",
        " b",
        "b ",
        "‥",
        "．．／b",
        "a∕b",
        "a⁄b",
        "a＼b",
        "b\u{200b}",
        "\u{202e}b",
        "b\u{301}",
        "ｂ",
        "а",
        "~",
        "$HOME",
        "b*",
        "b?",
    ] {
        assert!(
            matches!(tenant_dir(Path::new("/x"), bad), Err(StoreError::InvalidTenant)),
            "{bad:?}"
        );
    }
    assert!(tenant_dir(Path::new("/x"), &"a".repeat(129)).is_err());
}
