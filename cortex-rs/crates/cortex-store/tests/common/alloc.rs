//! Zählender Global-Allocator für Heap-Messungen in Tests.
//!
//! Hier steht das einzige `unsafe` außerhalb von `slab::map_file`: `GlobalAlloc`
//! ist ein unsicheres Trait. Es liegt nur in Test-Binaries, nicht in der Bibliothek.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

pub struct Counting;

pub static LIVE: AtomicUsize = AtomicUsize::new(0);
pub static PEAK: AtomicUsize = AtomicUsize::new(0);
pub static ALLOCS: AtomicU64 = AtomicU64::new(0);

// SAFETY: Jede Methode reicht unverändert an `System` weiter, mit demselben
// `layout` und Zeiger, und zählt nur nebenher atomar mit. Damit gelten die
// Zusagen von `System` (Ausrichtung, Größe, Gültigkeit) unverändert.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Vertrag von `GlobalAlloc::alloc` wird vom Aufrufer erfüllt und weitergereicht.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            let now = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` stammt aus `alloc`/`realloc` oben mit genau diesem `layout`.
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: wie oben; `System.realloc` erhält dieselben Argumente.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
            let now = LIVE.fetch_add(new_size, Ordering::Relaxed) + new_size;
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
}

pub fn live() -> usize {
    LIVE.load(Ordering::Relaxed)
}

pub fn allocs() -> u64 {
    ALLOCS.load(Ordering::Relaxed)
}
