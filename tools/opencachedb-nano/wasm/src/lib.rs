//! WebAssembly interface of `opencachedb-nano` for the NPC demo on openben.dev (`tools/openben-npc-demo`).
//!
//! One brain per module instance. Texts and numbers go through one fixed buffer, so the page never allocates in here.
//! Nothing is reimplemented: ranking, learning and the write-ahead log are the core that runs on the watch.
#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

use core::cell::UnsafeCell;
use opencachedb_nano::ben::{FEATURES, MAX_CANDIDATES};
use opencachedb_nano::{Ben, Candidate, Db, DbMem, Pool, RamLog, Sketch, Update, Workspace, TASK_STACK_BYTES};

#[cfg(not(target_arch = "wasm32"))]
extern crate std;

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}

const TEXT: usize = 2048;
const SEED: u32 = 0x6265_6e21;
const BAD: i32 = -1;

/// What the page writes before a call and reads after it.
#[repr(C)]
struct Io {
    /// End of each candidate's text in `text`; the query comes first and ends at `query_end`.
    ends: [u32; MAX_CANDIDATES],
    base: [f32; MAX_CANDIDATES],
    recency: [f32; MAX_CANDIDATES],
    text: [u8; TEXT],
}

struct State {
    io: Io,
    ws: Workspace,
    last: Update,
}

struct Cell(UnsafeCell<State>);

// SAFETY: a WebAssembly instance of this module has exactly one thread, and no function here calls back into the page.
unsafe impl Sync for Cell {}

static STATE: Cell = Cell(UnsafeCell::new(State {
    io: Io {
        ends: [0; MAX_CANDIDATES],
        base: [0.0; MAX_CANDIDATES],
        recency: [0.0; MAX_CANDIDATES],
        text: [0; TEXT],
    },
    ws: Workspace::new(),
    last: Update {
        confidence: 0.0,
        trust: 0.0,
        rolled_back: false,
    },
}));

fn state() -> &'static mut State {
    // SAFETY: single thread (see `Cell`), and every exported function takes this reference once and drops it on return.
    unsafe { &mut *STATE.0.get() }
}

/// Opens the store from its log, as after a restart: the index in `mem` is rebuilt from the frames.
fn open<'a>(mem: &'a mut DbMem, log: &'a mut [u8]) -> Option<Db<'a, RamLog<'a>>> {
    Db::open(mem, RamLog(log), SEED).ok()
}

/// Address of the exchange buffer: 20 ends, 20 bases, 20 recencies, then the text.
#[no_mangle]
pub extern "C" fn io() -> *const u8 {
    (&raw const state().io).cast()
}

#[no_mangle]
pub extern "C" fn text_capacity() -> usize {
    TEXT
}

/// Memory plan of the engine: store, log, Ben, one pool, stack. Without the exchange buffer of this page.
#[no_mangle]
pub extern "C" fn engine_bytes() -> usize {
    size_of::<Workspace>() + TASK_STACK_BYTES
}

#[no_mangle]
pub extern "C" fn io_bytes() -> usize {
    size_of::<Io>()
}

/// Erases log, store and everything Ben learned. Returns 0, or -1.
#[no_mangle]
pub extern "C" fn wipe() -> i32 {
    let ws = &mut state().ws;
    ws.ben.clear();
    Db::format(&mut ws.db, RamLog(&mut ws.log), SEED).map_or(BAD, |_| 0)
}

/// A power cut: Ben's learned state and the index are lost, only the log stays. Returns the rows recovered from it.
#[no_mangle]
pub extern "C" fn power_cut() -> i32 {
    let ws = &mut state().ws;
    ws.ben = const { Ben::new() };
    ws.pool = const { Pool::new() };
    open(&mut ws.db, &mut ws.log).map_or(BAD, |db| db.len() as i32)
}

/// Commits one row. The buffer holds the key, then the value. Returns the number of rows, or -1.
#[no_mangle]
pub extern "C" fn put(key: usize, value: usize) -> i32 {
    let State { io, ws, .. } = state();
    let Some((k, v)) = io.text.get(..key.saturating_add(value)).map(|t| t.split_at(key)) else {
        return BAD;
    };
    let Some(mut db) = open(&mut ws.db, &mut ws.log) else {
        return BAD;
    };
    db.put(1, k, v).map_or(BAD, |()| db.len() as i32)
}

/// Looks up the key in the buffer and puts the value there. Returns its length, or -1 if there is no such row.
#[no_mangle]
pub extern "C" fn get(key: usize) -> i32 {
    let State { io, ws, .. } = state();
    let Some(k) = io.text.get(..key) else { return BAD };
    let Some(db) = open(&mut ws.db, &mut ws.log) else {
        return BAD;
    };
    let mut value = [0u8; 255];
    let n = match db.get(1, k) {
        Some(v) => {
            value[..v.len()].copy_from_slice(v);
            v.len()
        }
        None => return BAD,
    };
    io.text[..n].copy_from_slice(&value[..n]);
    n as i32
}

/// Counts the words of the text in the buffer, so that rare words weigh more.
#[no_mangle]
pub extern "C" fn observe(len: usize) -> i32 {
    let State { io, ws, .. } = state();
    let Some(Ok(t)) = io.text.get(..len).map(core::str::from_utf8) else {
        return BAD;
    };
    ws.ben.observe(t);
    0
}

/// Ranks `n` candidates. Returns the position of the best one, or -1.
#[no_mangle]
pub extern "C" fn rerank(query_end: usize, n: usize) -> i32 {
    let State { io, ws, .. } = state();
    let Ok(text) = core::str::from_utf8(&io.text) else {
        return BAD;
    };
    let (Some(query), true) = (text.get(..query_end), (1..=MAX_CANDIDATES).contains(&n)) else {
        return BAD;
    };
    let mut cands = [const { None::<Candidate<'_>> }; MAX_CANDIDATES];
    let mut from = query_end;
    for (i, c) in cands.iter_mut().take(n).enumerate() {
        let end = io.ends[i] as usize;
        let Some(t) = text.get(from..end) else { return BAD };
        *c = Some(Candidate {
            text: t,
            base: io.base[i],
            recency: io.recency[i],
            sketch: Sketch::new(t),
        });
        from = end;
    }
    let Some(first) = cands[0] else { return BAD };
    let cands = cands.map(|c| c.unwrap_or(first));
    match ws.ben.rerank(query, &cands[..n], &mut ws.pool) {
        Ok(order) => i32::from(order[0]),
        Err(_) => BAD,
    }
}

/// Feedback on the last ranking, as bit masks over the candidates. Returns 1 if the guard rolled back, 0, or -1.
#[no_mangle]
pub extern "C" fn learn(helped: u32, shown: u32) -> i32 {
    let State { ws, last, .. } = state();
    let list = |mask: u32| {
        let (mut l, mut n) = ([0usize; MAX_CANDIDATES], 0);
        for i in (0..MAX_CANDIDATES).filter(|i| mask >> i & 1 == 1) {
            l[n] = i;
            n += 1;
        }
        (l, n)
    };
    let ((h, hn), (s, sn)) = (list(helped), list(shown));
    match ws.ben.update(&ws.pool, &h[..hn], &s[..sn]) {
        Ok(u) => {
            *last = u;
            u.rolled_back.into()
        }
        Err(_) => BAD,
    }
}

/// Score of a candidate in the last ranking.
#[no_mangle]
pub extern "C" fn score(i: usize) -> f32 {
    state().ws.pool.scores().get(i).copied().unwrap_or(f32::NAN)
}

/// The part of that score that comes from the fixed weights. The rest is learned.
#[no_mangle]
pub extern "C" fn fixed(i: usize) -> f32 {
    let pool = &state().ws.pool;
    if i >= pool.scores().len() {
        return f32::NAN;
    }
    pool.features(i).iter().zip(&FEATURES).map(|(x, f)| x * f.1).sum()
}

#[no_mangle]
pub extern "C" fn updates() -> u32 {
    state().ws.ben.updates()
}

/// The learned part moves no score further than this.
#[no_mangle]
pub extern "C" fn reach() -> f32 {
    state().ws.ben.reach()
}

/// Probability the model gave the right answer before the last feedback.
#[no_mangle]
pub extern "C" fn confidence() -> f32 {
    state().last.confidence
}
