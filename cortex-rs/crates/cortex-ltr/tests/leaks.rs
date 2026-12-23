//! Belegter Speicher im Dauerbetrieb. Eigene Datei, weil der Zaehler fuer den ganzen Prozess gilt.

use cortex_ltr::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};

struct Counting;
static LIVE: AtomicIsize = AtomicIsize::new(0);

// SAFETY: reicht jeden Aufruf unveraendert an `System` weiter und zaehlt nur mit.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        LIVE.fetch_add(l.size() as isize, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static A: Counting = Counting;

#[test]
fn steady_use_does_not_grow() {
    let mut c = Corpus::new();
    for i in 0..40 {
        c.push(&format!("unit {i} says cat {}", i % 7), UnitMeta::default());
    }
    let k: Vec<Candidate> = (0..20)
        .map(|unit| Candidate {
            unit,
            base: 20.0 - unit as f32,
        })
        .collect();
    let mut b = Brains::with_ben(OnlineParams::default()).unwrap();
    let mut cache = QueryCache::new(8, 4, 3).unwrap();
    let (mut s, mut fs) = (Scratch::default(), FusionScratch::default());
    let (mut x, mut words, mut out) = (Vec::new(), Associations::default(), Vec::new());
    let mut round = |i: usize| {
        let q = format!("which cat {} says unit {}", i % 7, i % 11);
        c.features(&q, &k, &mut s, &mut x);
        let f = c.fusion(&q, &k, &mut fs).unwrap();
        let rows = x.chunks(N_FEATURES).zip(f.chunks(N_FUSION));
        let full: Vec<f32> = rows.flat_map(|(a, b)| [a, b].concat()).collect();
        c.associations(&q, &k, &mut words);
        let pool = Pool {
            x: &full,
            words: &words,
        };
        // Mandanten kommen und gehen.
        let who = format!("brain-{:04}", i % 1000);
        let (helped, shown) = ([i % 20], [0, 1, 2, 3]);
        let fb = Feedback {
            helped: &helped,
            shown: &shown,
        };
        let _ = b.update(&who, &pool, &fb);
        b.score(&who, &pool, &mut out).unwrap();
        cache.put(&who, &q, &[0.5; 8]);
        assert!(cache.get(&who, &q).is_some());
        assert!(b.forget(&who) || i % 20 < 4);
        assert!(cache.forget(&who));
    };
    (0..1000).for_each(&mut round);
    let before = LIVE.load(Ordering::Relaxed);
    (1000..2500).for_each(&mut round);
    let grown = LIVE.load(Ordering::Relaxed) - before;
    // Etwas Spiel fuer den Testlaeufer; ein Leck von einem Byte je Runde faellt auf.
    assert!(grown < 1024, "{grown} Byte in 1500 Runden");
}
