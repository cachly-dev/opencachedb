//! Beweis fuer "keine Heap-Allokation im Suchpfad": ein zaehlender globaler
//! Allokator. Nach dem Aufwaermen darf keine Suche mehr allozieren.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use cortex_index::{synth, Bm25Builder, Bm25Params, Bm25Searcher, GraphBuilder, KindMask, Traversal};
use cortex_index::{TwoStageSearcher, VectorSet, Xor8};

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);

// SAFETY: reicht jeden Aufruf unveraendert an den System-Allokator weiter und
// zaehlt nur mit; dessen Vertrag bleibt damit erhalten.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Vertrag von GlobalAlloc::alloc, vom Aufrufer eingehalten.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` stammt aus `alloc`/`realloc` oben, also von `System`.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: wie `dealloc`; `n` ist vom Aufrufer gepruefte Groesse.
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocs() -> u64 {
    ALLOCS.load(Ordering::Relaxed)
}

// Ein einziger Test: parallele Tests im selben Prozess wuerden mitzaehlen.
#[test]
fn search_paths_do_not_allocate() {
    // BM25+
    let docs = synth::corpus(1, 5000, 3000, 5, 60);
    let mut b = Bm25Builder::new();
    for d in &docs {
        b.add_doc(d);
    }
    let idx = b.build(Bm25Params::default());
    let qs = synth::queries(2, &docs, 300, 5);
    let mut s = Bm25Searcher::new();
    let mut out = Vec::new();
    s.search(&idx, &qs[0], 10, &mut out);
    out.reserve(10);
    let before = allocs();
    for q in &qs {
        s.search(&idx, q, 10, &mut out);
    }
    assert_eq!(allocs() - before, 0, "BM25+-Suche alloziert");

    // Zwei-Stufen-Vektor
    let dim = 128;
    let data = synth::clustered_vectors(3, 4000, dim, 40, 0.5);
    let vq = synth::perturbed_queries(4, &data, dim, 100, 0.1);
    let set = VectorSet::build(dim, &data);
    let view = set.view();
    let mut vs = TwoStageSearcher::new(&view, 256);
    let mut vout = Vec::with_capacity(10);
    vs.search(&view, &vq[..dim], 10, &mut vout);
    let before = allocs();
    for q in vq.chunks_exact(dim) {
        vs.search(&view, q, 10, &mut vout);
    }
    assert_eq!(allocs() - before, 0, "Vektorsuche alloziert");

    // Graph
    let mut gb = GraphBuilder::new(10_000);
    let mut rng = synth::Rng::new(5);
    for _ in 0..30_000 {
        let (a, c) = (rng.below(10_000) as u32, rng.below(10_000) as u32);
        match rng.below(3) {
            0 => gb.add_supersedes(a, c, 1.0),
            1 => gb.add_contradicts(a, c, 0.5),
            _ => gb.add_related(a, c, 0.7),
        }
    }
    let g = gb.build();
    let mut t = Traversal::new(&g);
    let mut reached = Vec::with_capacity(10_000);
    let mut marks = Vec::with_capacity(64);
    let seeds: Vec<u32> = (0..10).collect();
    let before = allocs();
    for _ in 0..100 {
        t.two_hop(&g, &seeds, KindMask::ALL, &mut reached);
        t.invalidate(&g, &seeds, &mut marks);
    }
    assert_eq!(allocs() - before, 0, "Graph-Pfad alloziert");

    // Filter
    let keys: Vec<u64> = (0..10_000u64).collect();
    let f = Xor8::build(&keys);
    let before = allocs();
    let mut c = 0;
    for k in 0..100_000u64 {
        c += f.contains(k) as u32;
    }
    assert!(c >= 10_000);
    assert_eq!(allocs() - before, 0, "Filter alloziert");
}
