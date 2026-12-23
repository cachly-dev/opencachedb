//! Schreiben am Seiten-Cache vorbei, mit io_uring oder, wenn der Kern es verbietet, mit `pwrite`.
//!
//! Beide Wege öffnen das Segment mit `O_DIRECT` und schreiben jeden Rahmen als `RWF_DSYNC`: fertig heißt dasselbe
//! wie nach `fdatasync`. Das ist mehr als `O_DIRECT` allein, denn das leert den Schreibcache der Platte nicht.

use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::ptr::NonNull;

use io_uring::{opcode, squeue, types, IoUring};

use crate::frame::BLOCK;

/// Wie eine Scherbe schreibt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// [`Backend::Uring`], wenn der Kern es zulässt, sonst [`Backend::Direct`].
    Auto,
    /// Angemeldete Puffer und Dateien. `sqpoll`: ein Kern-Thread holt die Aufträge ab, ohne Systemaufruf. Er
    /// belegt dafür einen Kern, solange geschrieben wird.
    Uring { sqpoll: bool },
    /// `pwritev2` mit `RWF_DSYNC`. Der Thread der Scherbe wartet auf die Platte.
    Direct,
}

/// Was der Kern erlaubt. Der Fehler ist der des Systemaufrufs, etwa `EPERM` oder `ENOSYS`.
#[derive(Debug)]
pub struct Probe {
    pub uring: io::Result<()>,
    pub sqpoll: io::Result<()>,
}

pub fn probe() -> Probe {
    let mut page = Buffers::new(1, BLOCK);
    let mut check = |sqpoll| Uring::new(sqpoll, &mut page).map(drop);
    Probe {
        uring: check(false),
        sqpoll: check(true),
    }
}

/// Gleich große Puffer in einem Stück, an `BLOCK` ausgerichtet und genullt.
#[derive(Debug)]
pub(crate) struct Buffers {
    ptr: NonNull<u8>,
    n: usize,
    size: usize,
}

// SAFETY: Der Speicher gehört allein diesem Wert; er zeigt auf nichts, was an einen Thread gebunden ist.
unsafe impl Send for Buffers {}

impl Buffers {
    fn layout(n: usize, size: usize) -> std::alloc::Layout {
        std::alloc::Layout::from_size_align(n * size, BLOCK).expect("Puffergröße")
    }
    pub fn new(n: usize, size: usize) -> Buffers {
        assert!(n > 0 && size > 0 && size.is_multiple_of(BLOCK));
        let layout = Self::layout(n, size);
        // SAFETY: Die Größe ist nicht null.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(ptr).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        Buffers { ptr, n, size }
    }
    fn at(&self, i: usize) -> *mut u8 {
        assert!(i < self.n);
        // SAFETY: `i < n`, die Stelle liegt also im Stück.
        unsafe { self.ptr.as_ptr().add(i * self.size) }
    }
    pub fn get(&self, i: usize) -> &[u8] {
        // SAFETY: gültig, genullt, und geändert wird nur über `&mut self`. Der Kern liest höchstens mit.
        unsafe { std::slice::from_raw_parts(self.at(i), self.size) }
    }
    pub fn get_mut(&mut self, i: usize) -> &mut [u8] {
        // SAFETY: wie `get`, und `&mut self` schließt andere Zugriffe aus diesem Prozess aus.
        unsafe { std::slice::from_raw_parts_mut(self.at(i), self.size) }
    }
}

impl Drop for Buffers {
    fn drop(&mut self) {
        // SAFETY: mit genau diesem Layout belegt.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), Self::layout(self.n, self.size)) }
    }
}

pub(crate) struct Uring {
    ring: IoUring,
    sqpoll: bool,
}

impl Uring {
    pub fn new(sqpoll: bool, bufs: &mut Buffers) -> io::Result<Uring> {
        let mut b = IoUring::builder();
        // Kein `SINGLE_ISSUER`: eine Scherbe darf den Thread wechseln, etwa vom Laden ins Mesh.
        if sqpoll {
            b.setup_sqpoll(50);
        } else {
            b.setup_coop_taskrun().setup_taskrun_flag();
        }
        let ring = b.build(64)?;
        let list: Vec<_> = (0..bufs.n)
            .map(|i| libc::iovec {
                iov_base: bufs.at(i).cast(),
                iov_len: bufs.size,
            })
            .collect();
        // SAFETY: Die Puffer leben länger als jeder Auftrag: `Shard` wartet beim Abbau, bis keiner mehr läuft.
        unsafe { ring.submitter().register_buffers(&list)? };
        ring.submitter().register_files(&[-1])?;
        Ok(Uring { ring, sqpoll })
    }

    fn write(&mut self, i: usize, buf: &[u8], at: u64) -> io::Result<()> {
        let e = opcode::WriteFixed::new(types::Fixed(0), buf.as_ptr(), buf.len() as u32, i as u16)
            .offset(at)
            .rw_flags(libc::RWF_DSYNC)
            .build()
            .flags(squeue::Flags::empty())
            .user_data(i as u64);
        // SAFETY: `buf` liegt im angemeldeten Puffer `i`, und der bleibt bis zur Antwort unangetastet.
        unsafe { self.ring.submission().push(&e) }.map_err(io::Error::other)?;
        self.ring.submit()?;
        Ok(())
    }

    /// Wartet, bis mindestens eine Antwort da ist.
    fn wait(&mut self) -> io::Result<()> {
        match self.ring.submit_and_wait(1) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => Ok(()),
            r => r.map(drop),
        }
    }
}

/// Testkern: schreibt nichts, sondern merkt sich alles. Der Test entscheidet, was in welcher Reihenfolge fertig wird
/// und was ein Stromausfall davon übrig lässt.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct Sim {
    /// Segment, Stelle, Bytes, Puffer, fertig.
    pub writes: Vec<(u64, u64, Vec<u8>, usize, bool)>,
    pub file: u64,
    pub finished: Vec<(usize, i32)>,
}

pub(crate) enum Io {
    Uring(Box<Uring>),
    Direct {
        file: File,
        finished: Vec<(usize, i32)>,
    },
    #[cfg(test)]
    Sim(Sim),
}

impl std::fmt::Debug for Io {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

fn pwrite(file: &File, mut buf: &[u8], mut at: u64) -> io::Result<()> {
    while !buf.is_empty() {
        let iov = libc::iovec {
            iov_base: buf.as_ptr().cast_mut().cast(),
            iov_len: buf.len(),
        };
        // SAFETY: `iov` beschreibt `buf`, und der Aufruf liest nur daraus.
        let n = unsafe { libc::pwritev2(file.as_raw_fd(), &iov, 1, at as libc::off_t, libc::RWF_DSYNC) };
        match n {
            0 => return Err(io::ErrorKind::WriteZero.into()),
            n if n < 0 => {
                let e = io::Error::last_os_error();
                if e.kind() != io::ErrorKind::Interrupted {
                    return Err(e);
                }
            }
            n => {
                buf = &buf[n as usize..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

impl Io {
    pub fn new(want: Backend, file: File, bufs: &mut Buffers) -> io::Result<Io> {
        let mut uring = |sqpoll| -> io::Result<Io> {
            let r = Uring::new(sqpoll, bufs)?;
            r.ring.submitter().register_files_update(0, &[file.as_raw_fd()])?;
            Ok(Io::Uring(Box::new(r)))
        };
        let made = match want {
            Backend::Direct => None,
            Backend::Uring { sqpoll } => Some(uring(sqpoll)?),
            Backend::Auto => uring(false).ok(),
        };
        Ok(made.unwrap_or(Io::Direct {
            file,
            finished: Vec::new(),
        }))
    }

    pub fn name(&self) -> &'static str {
        match self {
            Io::Uring(u) if u.sqpoll => "io_uring+sqpoll",
            Io::Uring(_) => "io_uring",
            Io::Direct { .. } => "direct",
            #[cfg(test)]
            Io::Sim(_) => "sim",
        }
    }

    /// Ab jetzt in eine andere Datei. Es darf kein Auftrag mehr unterwegs sein, siehe `Shard::rotate`.
    pub fn switch(&mut self, new: File) -> io::Result<()> {
        match self {
            Io::Uring(u) => {
                u.ring.submitter().register_files_update(0, &[new.as_raw_fd()])?;
            }
            Io::Direct { file, .. } => *file = new,
            #[cfg(test)]
            Io::Sim(s) => s.file += 1,
        }
        Ok(())
    }

    /// Schreibt die ersten `len` Bytes des Puffers `i`. Bis [`Io::reap`] ihn meldet, gehört er dem Kern.
    pub fn write(&mut self, bufs: &Buffers, i: usize, len: usize, at: u64) -> io::Result<()> {
        let buf = &bufs.get(i)[..len];
        match self {
            Io::Uring(u) => u.write(i, buf, at),
            Io::Direct { file, finished } => {
                pwrite(file, buf, at)?;
                finished.push((i, len as i32));
                Ok(())
            }
            #[cfg(test)]
            Io::Sim(s) => {
                s.writes.push((s.file, at, buf.to_vec(), i, false));
                Ok(())
            }
        }
    }

    /// Meldet fertige Puffer mit der Zahl geschriebener Bytes oder dem negativen Fehler.
    pub fn reap(&mut self, mut f: impl FnMut(usize, i32)) {
        match self {
            Io::Uring(u) => {
                // Der Kern unterbricht diesen Thread nicht (`COOP_TASKRUN`), er hinterlässt nur einen Merker. Abgeholt
                // wird die Antwort dann mit einem Aufruf, der nichts einreicht und auf nichts wartet.
                if u.ring.submission().taskrun() {
                    // SAFETY: 1 ist `IORING_ENTER_GETEVENTS`, und Zeiger gibt es keine; ein Fehler heißt nur, dass die Antwort später kommt.
                    let _ = unsafe { u.ring.submitter().enter::<libc::sigset_t>(0, 0, 1, None) };
                }
                for c in u.ring.completion() {
                    f(c.user_data() as usize, c.result());
                }
            }
            Io::Direct { finished, .. } => finished.drain(..).for_each(|(i, r)| f(i, r)),
            #[cfg(test)]
            Io::Sim(s) => s.finished.drain(..).for_each(|(i, r)| f(i, r)),
        }
    }

    pub fn wait(&mut self) -> io::Result<()> {
        match self {
            Io::Uring(u) => u.wait(),
            Io::Direct { .. } => Ok(()),
            #[cfg(test)]
            Io::Sim(s) => {
                s.finish_all();
                Ok(())
            }
        }
    }
}

#[cfg(test)]
impl Sim {
    /// Der `n`-te offene Auftrag wird fertig.
    pub fn finish(&mut self, n: usize) {
        if let Some(w) = self.writes.iter_mut().filter(|w| !w.4).nth(n) {
            w.4 = true;
            self.finished.push((w.3, w.2.len() as i32));
        }
    }
    pub fn finish_all(&mut self) {
        while self.writes.iter().any(|w| !w.4) {
            self.finish(0);
        }
    }
}
