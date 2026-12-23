//! Eine warme Suche belegt keinen Speicher. Eigene Datei: der zählende Allokator gilt für den ganzen Prozess.
#![cfg(feature = "experimental-storage-native-rerank")]

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use common::*;
use opencachedb_hot::fusion::RerankScratch;

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);

// SAFETY: reicht jeden Aufruf unverändert an `System` weiter und zählt nur mit. `realloc` läuft über `alloc`.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Vertrag des Aufrufers, unverändert weitergereicht.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: wie oben.
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static A: Counting = Counting;

#[test]
fn a_warm_search_allocates_nothing() {
    let dir = TempDir::new();
    let s = dir.open();
    let a = t("a");
    let keys = records(0..3_000, 1);
    s.put_batch(&a, &keys).unwrap();
    for (i, r) in keys.iter().enumerate() {
        let text = format!("fall w{} w{} {}", i % 50, i, "lang ".repeat(i % 300));
        assert!(s.attach_text(&a, &r.id, &text).unwrap());
    }
    let mut scratch = RerankScratch::default();
    s.search(&a, "fall", 20, &mut scratch, |_| {});
    // Auch Fragen, die der Puffer noch nie gesehen hat, auch lange und leere.
    let long: String = (0..300).map(|i| format!("w{i} Größe{i} ")).collect();
    let before = ALLOCS.load(Ordering::Relaxed);
    let mut hits = 0;
    for q in [
        "fall w7",
        "lang lang w2999",
        "",
        "unbekannt",
        "w1 w2 w3 w4 w5 w6 fall lang",
        &long,
    ] {
        hits += s.search(&a, q, 20, &mut scratch, |h| assert!(h.score.is_finite())).hits;
    }
    let after = ALLOCS.load(Ordering::Relaxed);
    assert_eq!(after - before, 0);
    assert_eq!(hits, 80);
}
