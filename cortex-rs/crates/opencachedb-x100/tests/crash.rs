//! Abstürze auf echten Dateien. Ein eigenes Programm, weil der Kindprozess mitten im Schreiben stirbt.
//!
//! * `kill_9_…`: SIGKILL. Der Prozess ist weg, der Kern und sein Seiten-Cache leben weiter.
//! * `power_loss_…`: ein eigenes ext4 auf einem Loop-Gerät, das mitten im Schreiben abgeschaltet wird
//!   (`EXT4_IOC_SHUTDOWN` ohne Rückschreiben, wie `godown` in xfstests). Alles, was nur im Seiten-Cache oder im
//!   Journal im Speicher stand, ist danach verloren. Braucht root: `cargo test … -- --ignored power_loss`.
//!
//! In beiden Fällen schreibt jeder Kern Zeile für Zeile mit, was bestätigt ist, in eine Pipe an den Elternprozess.

#![cfg(all(feature = "experimental-ocdb-100x", target_os = "linux"))]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use opencachedb_x100::*;

const CORES: usize = 4;
/// Je Kern so viele Clients. Jeder ändert der Reihe nach nur seine eigenen Schlüssel.
const CLIENTS: usize = 64;
const KEYS: u64 = 5;

fn config(backend: Backend) -> Config {
    Config {
        shards: CORES,
        backend,
        depth: 4,
        frame_bytes: 64 << 10,
        segment_bytes: 256 << 10,
        checkpoint_bytes: 1 << 20,
        ..Config::default()
    }
}

fn backend(name: &str) -> Backend {
    match name {
        "uring" => Backend::Uring { sqpoll: false },
        "sqpoll" => Backend::Uring { sqpoll: true },
        _ => Backend::Direct,
    }
}

/// Fassung `n` eines Clients. Jede siebte löscht. Die Länge schwankt, damit Zeilen ihren Platz wechseln.
fn value(client: usize, n: u64) -> Option<Vec<u8>> {
    (!n.is_multiple_of(7)).then(|| format!("{client}:{n}:{}", "x".repeat((n * 37 % 300) as usize)).into_bytes())
}

/// Der Kindprozess: schreibt, bis er stirbt oder das Dateisystem weg ist.
#[test]
#[ignore = "Kindprozess"]
fn crash_child() {
    let Some(root) = std::env::var_os("OCDB_X100_ROOT") else {
        return;
    };
    let backend = backend(&std::env::var("OCDB_X100_BACKEND").unwrap());
    let mut e = Engine::open(Path::new(&root), config(backend)).unwrap();
    println!("ACK start .");
    Mesh::run(&mut e, |core| {
        let id = |c: usize, n: u64| format!("c{c}-{}", n % KEYS);
        let first = core.id() * CLIENTS;
        let mut n = vec![1u64; CLIENTS];
        let mut log = String::new();
        for c in 0..CLIENTS {
            let (id, v) = (id(first + c, 1), value(first + c, 1));
            core.out().put(c as u32, Key::new("t", &id).unwrap(), v.as_deref());
        }
        loop {
            log.clear();
            core.poll(|out, c, reply| {
                let c = c as usize;
                match reply {
                    Reply::Durable => log += &format!("ACK {} {} .\n", first + c, n[c]),
                    // Das Dateisystem ist weg. Ab hier wird nichts mehr bestätigt.
                    r => {
                        eprintln!("Ende: {r:?}");
                        std::process::exit(3);
                    }
                }
                n[c] += 1;
                let (id, v) = (id(first + c, n[c]), value(first + c, n[c]));
                out.put(c as u32, Key::new("t", &id).unwrap(), v.as_deref());
            });
            if !log.is_empty() {
                // Ein `write` je Paket und unter 64 KiB: Zeilen verschiedener Kerne mischen sich nicht.
                let mut out = std::io::stdout().lock();
                out.write_all(log.as_bytes()).unwrap();
                out.flush().unwrap();
            }
        }
    });
}

fn spawn(root: &Path, backend: &str) -> Child {
    Command::new(std::env::current_exe().unwrap())
        .args(["crash_child", "--exact", "--ignored", "--nocapture"])
        .env("OCDB_X100_ROOT", root)
        .env("OCDB_X100_BACKEND", backend)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap()
}

/// Liest Bestätigungen und löst nach `after` Stück den Absturz aus. Gibt je Client die letzte Bestätigung zurück.
fn follow(child: &mut Child, after: u64, crash: impl FnOnce(&mut Child)) -> (Vec<u64>, u64) {
    let (mut acked, mut total, mut crash) = (vec![0u64; CORES * CLIENTS], 0, Some(crash));
    let out = BufReader::new(child.stdout.take().unwrap());
    // Die letzte Zeile kann abgerissen sein; ohne den Punkt am Ende zählt sie nicht.
    let mut handle = |line: String, crash_now: &mut dyn FnMut()| {
        let Some((_, l)) = line
            .split_once("ACK ")
            .filter(|(_, l)| l.ends_with(" .") && !l.starts_with("start"))
        else {
            return;
        };
        let v: Vec<u64> = l.split(' ').take(2).map(|x| x.parse().unwrap()).collect();
        assert_eq!(v[1], acked[v[0] as usize] + 1, "Bestätigung übersprungen");
        acked[v[0] as usize] = v[1];
        total += 1;
        if total == after {
            crash_now();
        }
    };
    let mut lines = out.lines();
    let mut fire = false;
    while let Some(Ok(line)) = lines.next() {
        handle(line, &mut || fire = true);
        if std::mem::take(&mut fire) {
            if let Some(c) = crash.take() {
                c(child);
            }
        }
    }
    child.wait().unwrap();
    (acked, total)
}

/// Jeder Schlüssel zeigt die letzte bestätigte Fassung oder die eine, die noch unterwegs war. Fremdes gibt es nicht.
fn check(root: &Path, backend_name: &str, acked: &[u64]) {
    let read = |e: &Engine| {
        let mut m = BTreeMap::new();
        for s in e.shards() {
            s.each(|k, v| {
                assert!(m
                    .insert(String::from_utf8(k.id.to_vec()).unwrap(), v.to_vec())
                    .is_none())
            });
        }
        m
    };
    let e = Engine::open(root, config(backend(backend_name))).unwrap();
    let mut got = read(&e);
    let all = got.clone();
    for (c, last) in acked.iter().enumerate() {
        for k in 0..KEYS {
            let newest = |upto: u64| (1..=upto).rev().find(|n| n % KEYS == k).and_then(|n| value(c, n));
            let have = got.remove(&format!("c{c}-{k}"));
            assert!(
                have == newest(*last) || have == newest(last + 1),
                "Client {c}, Schlüssel {k}: bestätigt bis {last}, da ist {:?}",
                have.map(|v| String::from_utf8_lossy(&v[..v.len().min(20)]).into_owned())
            );
        }
    }
    assert!(got.is_empty(), "Zeilen, die niemand geschrieben hat: {:?}", got.keys());
    drop(e);
    let e = Engine::open(root, config(backend(backend_name))).unwrap();
    assert_eq!(read(&e), all, "nach dem zweiten Öffnen");
}

fn allowed(backend: &str) -> bool {
    let p = probe();
    let ok = match backend {
        "uring" => p.uring.is_ok(),
        "sqpoll" => p.sqpoll.is_ok(),
        _ => true,
    };
    if !ok {
        eprintln!("{backend} übersprungen: vom Kern verboten");
    }
    ok
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ocdb-x100-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn kill_9_loses_and_invents_nothing() {
    for backend in ["uring", "direct", "sqpoll"] {
        for round in 0..6u64 {
            if !allowed(backend) {
                continue;
            }
            let d = scratch("kill");
            let mut child = spawn(&d, backend);
            let (acked, n) = follow(&mut child, 3_000 + round * 17_777, |c| c.kill().unwrap());
            assert!(
                n >= 3_000 + round * 17_777,
                "{backend}: Kind zu früh beendet, {n} bestätigt"
            );
            check(&d, backend, &acked);
            eprintln!("{backend}, Runde {round}: {n} bestätigt, 0 verloren");
            fs::remove_dir_all(d).unwrap();
        }
    }
}

/// Ein ext4 in einer Datei. `Drop` hängt es aus.
struct Disk {
    dir: PathBuf,
}

fn run(cmd: &str, args: &[&Path]) {
    let mut words = cmd.split(' ');
    let s = Command::new(words.next().unwrap())
        .args(words)
        .args(args)
        .status()
        .unwrap();
    assert!(s.success(), "{cmd} {args:?}");
}

impl Disk {
    fn new(name: &str) -> Disk {
        let d = Disk { dir: scratch(name) };
        fs::create_dir(d.mnt()).unwrap();
        File::create(d.img()).unwrap().set_len(512 << 20).unwrap();
        run("mkfs.ext4 -q", &[&d.img()]);
        d.mount();
        d
    }
    fn img(&self) -> PathBuf {
        self.dir.join("img")
    }
    fn mnt(&self) -> PathBuf {
        self.dir.join("mnt")
    }
    fn mount(&self) {
        run("mount -o loop", &[&self.img(), &self.mnt()]);
    }
    fn power_off(&self) {
        // _IOR('X', 125, u32) mit EXT4_GOING_FLAGS_NOLOGFLUSH: weder Daten noch Journal werden noch geschrieben.
        let flags: u32 = 2;
        let f = File::open(self.mnt()).unwrap();
        // SAFETY: Der Aufruf liest genau ein u32.
        let r = unsafe { libc::ioctl(f.as_raw_fd(), 0x8004_587d, &flags) };
        assert_eq!(r, 0, "{}", std::io::Error::last_os_error());
    }
    fn power_on(&self) {
        assert!(self.unmount(), "Dateisystem bleibt belegt");
        self.mount();
    }
    /// Der Kern baut die Ringe eines toten Prozesses erst nach dessen Ende ab und hält die Dateien so lange offen.
    fn unmount(&self) -> bool {
        (0..200).any(|_| {
            let r = Command::new("umount").arg(self.mnt()).stderr(Stdio::null()).status();
            r.is_ok_and(|s| s.success()) || {
                std::thread::sleep(std::time::Duration::from_millis(50));
                false
            }
        })
    }
}

impl Drop for Disk {
    fn drop(&mut self) {
        if self.unmount() {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}

#[test]
#[ignore = "braucht root, mkfs.ext4 und ein Loop-Gerät"]
fn power_loss_loses_and_invents_nothing() {
    // Gegenprobe: Dieser Stromausfall verliert wirklich, was niemand gesynct hat. Sonst bewiese der Rest nichts.
    let disk = Disk::new("control");
    fs::write(disk.mnt().join("ungesynct"), [1; 9000]).unwrap();
    let mut f = File::create(disk.mnt().join("gesynct")).unwrap();
    f.write_all(&[1; 9000]).unwrap();
    f.sync_all().unwrap();
    f.write_all(&[2; 9000]).unwrap();
    drop(f);
    disk.power_off();
    disk.power_on();
    assert_eq!(fs::read(disk.mnt().join("gesynct")).unwrap(), [1; 9000]);
    assert!(fs::read(disk.mnt().join("ungesynct")).map_or(0, |b| b.len()) == 0);
    drop(disk);

    for backend in ["uring", "direct", "sqpoll"] {
        for round in 0..8u64 {
            if !allowed(backend) {
                continue;
            }
            let disk = Disk::new("power");
            let root = disk.mnt().join("db");
            let mut child = spawn(&root, backend);
            let (acked, n) = follow(&mut child, 2_000 + round * 11_111, |_| disk.power_off());
            assert!(
                n >= 2_000 + round * 11_111,
                "{backend}: Kind zu früh beendet, {n} bestätigt"
            );
            disk.power_on();
            check(&root, backend, &acked);
            eprintln!("{backend}, Runde {round}: {n} bestätigt, 0 verloren");
        }
    }
}
