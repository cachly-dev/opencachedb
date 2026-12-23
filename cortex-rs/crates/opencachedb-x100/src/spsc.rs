//! Ring zwischen genau zwei Threads. Die einzige Stelle, an der zwei Kerne denselben Speicher anfassen: je Paket ein
//! `store` und ein `load`, kein `lock`-Befehl. Jede Seite merkt sich den letzten bekannten Stand der anderen und liest
//! ihn erst neu, wenn der Ring danach voll oder leer aussieht.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const SIZE: usize = 64;

/// Zwei Zeilen: der Prozessor lädt Nachbarzeilen paarweise.
#[repr(align(128))]
struct Padded(AtomicUsize);

struct Ring<T> {
    head: Padded,
    tail: Padded,
    slots: [UnsafeCell<MaybeUninit<T>>; SIZE],
}

// SAFETY: Ein Platz gehört immer nur einer Seite; `head` und `tail` übergeben ihn mit Release/Acquire. Es gibt genau
// einen `Producer` und einen `Consumer`, und ihre Methoden verlangen `&mut self`.
unsafe impl<T: Send> Sync for Ring<T> {}

pub(crate) struct Producer<T> {
    ring: Arc<Ring<T>>,
    tail: usize,
    head: usize,
}

pub(crate) struct Consumer<T> {
    ring: Arc<Ring<T>>,
    head: usize,
    tail: usize,
}

pub(crate) fn ring<T>() -> (Producer<T>, Consumer<T>) {
    let ring = Arc::new(Ring {
        head: Padded(AtomicUsize::new(0)),
        tail: Padded(AtomicUsize::new(0)),
        slots: std::array::from_fn(|_| UnsafeCell::new(MaybeUninit::uninit())),
    });
    let p = Producer {
        ring: Arc::clone(&ring),
        tail: 0,
        head: 0,
    };
    (p, Consumer { ring, head: 0, tail: 0 })
}

impl<T> Producer<T> {
    /// Gibt `v` zurück, wenn der Ring voll ist.
    pub fn push(&mut self, v: T) -> Result<(), T> {
        if self.tail.wrapping_sub(self.head) == SIZE {
            self.head = self.ring.head.0.load(Ordering::Acquire);
            if self.tail.wrapping_sub(self.head) == SIZE {
                return Err(v);
            }
        }
        // SAFETY: Zwischen `head` und `tail` liegen weniger als `SIZE` Plätze, dieser ist also frei und gehört uns.
        unsafe { (*self.ring.slots[self.tail % SIZE].get()).write(v) };
        self.tail = self.tail.wrapping_add(1);
        self.ring.tail.0.store(self.tail, Ordering::Release);
        Ok(())
    }
}

impl<T> Consumer<T> {
    pub fn pop(&mut self) -> Option<T> {
        if self.head == self.tail {
            self.tail = self.ring.tail.0.load(Ordering::Acquire);
            if self.head == self.tail {
                return None;
            }
        }
        // SAFETY: `head < tail`: der Platz ist beschrieben und wird genau einmal gelesen.
        let v = unsafe { (*self.ring.slots[self.head % SIZE].get()).assume_init_read() };
        self.head = self.head.wrapping_add(1);
        self.ring.head.0.store(self.head, Ordering::Release);
        Some(v)
    }
}

impl<T> Drop for Ring<T> {
    fn drop(&mut self) {
        let (mut at, end) = (*self.head.0.get_mut(), *self.tail.0.get_mut());
        while at != end {
            // SAFETY: Beide Seiten sind weg, und dieser Platz ist beschrieben und ungelesen.
            unsafe { self.slots[at % SIZE].get_mut().assume_init_drop() };
            at = at.wrapping_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everything_arrives_once_in_order_and_nothing_leaks() {
        let (mut p, mut c) = ring::<Box<u64>>();
        std::thread::scope(|s| {
            s.spawn(move || {
                for i in 0..200_000 {
                    let mut v = Box::new(i);
                    while let Err(back) = p.push(v) {
                        v = back;
                        std::thread::yield_now();
                    }
                }
            });
            for i in 0..200_000 {
                let v = loop {
                    match c.pop() {
                        Some(v) => break v,
                        None => std::thread::yield_now(),
                    }
                };
                assert_eq!(*v, i);
            }
            assert!(c.pop().is_none());
        });
        let (mut p, _c) = ring();
        let shared = Arc::new(());
        for _ in 0..SIZE {
            p.push(Arc::clone(&shared)).unwrap();
        }
        assert!(p.push(Arc::clone(&shared)).is_err());
        drop((p, _c));
        assert_eq!(Arc::strong_count(&shared), 1);
    }
}
