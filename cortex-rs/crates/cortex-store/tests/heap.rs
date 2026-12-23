//! Heap-Beweis im normalen Testlauf (klein, schnell): ein geöffneter Mandant
//! hält seine Vektoren nicht im Heap, und die Suche allokiert nichts.
//! Eine einzige Testfunktion, damit kein paralleler Test die Zähler stört.

#[path = "common/alloc.rs"]
mod alloc;
mod common;

use common::{payload_for, Corpus, TempDir};
use cortex_store::{Filter, Options, Query, RabitqParams, RabitqScratch, Store, TopK, WriteBatch};

#[global_allocator]
static A: alloc::Counting = alloc::Counting;

#[test]
fn resting_heap_is_independent_of_size_and_search_allocates_nothing() {
    let dim = 384usize;
    let mut resident = Vec::new();
    for n in [1_000usize, 4_000] {
        let t = TempDir::new("heap");
        let c = Corpus::new(1, n, dim, 16);
        {
            let mut s = Store::open(t.path(), Options::new(dim as u32)).unwrap();
            for start in (0..n).step_by(4096) {
                let mut b = WriteBatch::new();
                for (i, v) in c.vectors.iter().enumerate().skip(start).take(4096) {
                    b.put(&format!("k{i}"), &payload_for(i), v, i as i64, 0);
                }
                s.apply(&b).unwrap();
            }
            s.build_rabitq().unwrap();
            s.close().unwrap();
        }
        let before = alloc::live();
        let s = Store::open(t.path(), Options::new(dim as u32)).unwrap();
        let held = alloc::live().saturating_sub(before);
        resident.push(held);

        let q = Query::new(&c.vectors[n / 3]);
        let mut cand = TopK::new(100);
        let mut out = TopK::new(10);
        s.search(&q, Filter::Current, &mut cand, &mut out).unwrap(); // Aufwärmen
        let a0 = alloc::allocs();
        for _ in 0..20 {
            s.search(&q, Filter::Current, &mut cand, &mut out).unwrap();
        }
        assert_eq!(alloc::allocs() - a0, 0, "Suche darf nicht allokieren");
        assert_eq!(out.hits()[0].id, (n / 3) as u64);

        // Dasselbe über den RaBitQ-Index, nach einem Lauf zum Einlaufen der Puffer.
        assert_eq!(s.rabitq_rows(), n as u64);
        let rq = s.rabitq_query(&c.vectors[n / 3]).unwrap();
        let mut scratch = RabitqScratch::default();
        let p = RabitqParams::default();
        s.search_rabitq(&rq, Filter::Current, p, &mut scratch, &mut out)
            .unwrap();
        let a0 = alloc::allocs();
        for _ in 0..20 {
            s.search_rabitq(&rq, Filter::Current, p, &mut scratch, &mut out)
                .unwrap();
        }
        assert_eq!(alloc::allocs() - a0, 0, "RaBitQ-Suche darf nicht allokieren");
        assert_eq!(out.hits()[0].id, (n / 3) as u64);
        drop(s);
    }
    // Vektoren allein wären 1 000 x 384 x 4 B = 1,5 MB bzw. 6 MB als f32.
    // Der Heap des offenen Mandanten bleibt klein und wächst nicht mit n.
    println!("Heap nach dem Öffnen: {resident:?} Bytes für 1 000 / 4 000 Einträge");
    for &h in &resident {
        assert!(h < 256 * 1024, "Heap nach dem Öffnen {h} B");
    }
    let (small, big) = (resident[0] as i64, resident[1] as i64);
    assert!(
        (big - small).abs() < 64 * 1024,
        "Heap darf nicht mit n wachsen: {resident:?}"
    );
}
