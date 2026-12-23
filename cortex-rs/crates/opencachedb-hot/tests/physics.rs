//! Das Klick-Gedaechtnis (`cortex_ltr::physics::Memory`) liegt dauerhaft in openCacheDB und ordnet nach einem Neustart
//! bitgleich. Das Schema bleibt unveraendert: 128 Byte je Klick sind 256 Hex-Zeichen, also zwei Ereignisse zu je
//! [`MAX_HASH_BYTES`] Zeichen in `query_hash`, geschrieben als EIN Paket.
#![cfg(feature = "experimental-ben-physics")]
use cortex_ltr::physics::{simd::DIM, Kernel, Memory, Simd, RECORD};
use opencachedb_hot::{Config, EventKind, HotStore, Record, TenantId, UsageEvent, MAX_HASH_BYTES};
use std::time::Instant;

fn event(n: usize, text: String) -> UsageEvent {
    UsageEvent {
        ts_ms: n as i64,
        event: EventKind::Credit,
        query_hash: Some(text),
        hit: Some(true),
        latency_us: None,
        cost_tokens: None,
        lesson_row_id: None,
        injected_tokens: None,
        prevented_tokens: None,
        prevented_error: None,
    }
}

fn key(n: usize, half: usize) -> String {
    format!("klick-{n:08}-{half}")
}

fn save(s: &HotStore, t: &TenantId, n: usize, record: &[u8; RECORD]) {
    let hex: String = record.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex.len(), 2 * MAX_HASH_BYTES);
    let two: Vec<Record> = (0..2)
        .map(|h| Record {
            id: key(n, h),
            event: event(n, hex[h * MAX_HASH_BYTES..][..MAX_HASH_BYTES].to_string()),
        })
        .collect();
    s.put_batch(t, &two).unwrap();
}

fn load(s: &HotStore, t: &TenantId, m: &mut Memory) -> usize {
    for n in 0.. {
        let Some(a) = s.get(t, &key(n, 0)) else { return n };
        let b = s.get(t, &key(n, 1)).expect("ein Paket ist ganz da oder gar nicht");
        let hex = a.query_hash.unwrap() + &b.query_hash.unwrap();
        let raw: Vec<u8> = (0..RECORD)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
            .collect();
        m.restore(&raw).unwrap();
    }
    unreachable!()
}

#[test]
fn clicks_survive_a_restart_and_tenants_stay_apart() {
    let dir = std::env::temp_dir().join(format!("ocdb-physics-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut z = 1u64;
    let mut vector = || -> Vec<f32> {
        (0..DIM)
            .map(|_| {
                z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (z >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    };
    let tenants = [TenantId::new("brain-a").unwrap(), TenantId::new("brain-b").unwrap()];
    let asks: Vec<Vec<f32>> = (0..60).map(|_| vector()).collect();
    let live = |mine: usize| asks.iter().enumerate().filter(move |(i, _)| i % 2 == mine);
    let mut before = Vec::new();
    let mut ns = Vec::new();
    {
        let store = HotStore::open(&dir, Config::default()).unwrap();
        for (k, t) in tenants.iter().enumerate() {
            let mut m = Memory::new(Kernel::default()).unwrap();
            for (n, (i, q)) in live(k).enumerate() {
                let r = m.remember(q, i as u32, &[90, i as u32]).unwrap();
                let at = Instant::now();
                save(&store, t, n, &r);
                ns.push(at.elapsed().as_nanos());
            }
            before.push(m);
        }
    }
    ns.sort_unstable();
    println!("dauerhaft schreiben, p50 {:.3} ms", ns[ns.len() / 2] as f64 / 1e6);
    let store = HotStore::open(&dir, Config::default()).unwrap();
    for (k, t) in tenants.iter().enumerate() {
        let mut m = Memory::new(Kernel::default()).unwrap();
        assert_eq!(load(&store, t, &mut m), 30);
        for (i, q) in asks.iter().enumerate() {
            let (units, mut x, mut y) = ([i as u32, 90], [0.0f32; 2], [0.0f32; 2]);
            assert_eq!(before[k].add(Simd::best(), q, &units, &mut x), i % 2 == k);
            m.add(Simd::best(), q, &units, &mut y);
            assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits));
        }
    }
    drop(store);
    std::fs::remove_dir_all(&dir).unwrap();
}
