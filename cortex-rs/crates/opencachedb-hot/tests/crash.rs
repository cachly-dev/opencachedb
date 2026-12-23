//! Absturz mitten im Schreiben. Ein eigenes Programm, weil ein Kindprozess beim Abspalten kurz die Dateisperren aller
//! Tests im selben Prozess erbt; die scheitern dann mit `Locked`.

mod common;

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use common::*;
use opencachedb_hot::*;

const THREADS: i64 = 8;
const KEYS: i64 = 5;

/// Der Kindprozess für `kill_9_loses_and_duplicates_nothing`. Jede siebte Fassung ist ein
/// Löschen, jede elfte ein Paket.
#[test]
#[ignore = "Kindprozess"]
fn crash_child() {
    let Some(root) = std::env::var_os("OCDB_CRASH_ROOT") else {
        return;
    };
    let cfg = Config {
        max_wal_bytes: 4 << 10,
        max_wal_rows: 1,
        ..Config::default()
    };
    let s = HotStore::open(Path::new(&root), cfg).unwrap();
    std::thread::scope(|scope| {
        for w in 0..THREADS {
            let s = &s;
            scope.spawn(move || {
                let tenant = t(["a", "b"][w as usize % 2]);
                for n in 1.. {
                    let key = format!("k{}", w * KEYS + n % KEYS);
                    if n % 7 == 0 {
                        s.delete(&tenant, &key).unwrap();
                    } else if n % 11 == 0 {
                        // Zweimal dieselbe Zeile wird eine Datei, einmal geht ins WAL.
                        let r = Record {
                            id: key.clone(),
                            event: event(n),
                        };
                        s.put_batch(&tenant, &vec![r; 1 + n as usize % 2]).unwrap();
                    } else {
                        s.put(&tenant, &key, &event(n)).unwrap();
                    }
                    // Eine Zeile je write: Zeilen mehrerer Threads mischen sich sonst.
                    let line = format!("ACK {w} {n} .\n");
                    std::io::stdout().write_all(line.as_bytes()).unwrap();
                }
            });
        }
        scope.spawn(|| loop {
            s.compact(&t("a")).unwrap();
        });
    });
}

/// SIGKILL mitten in Einzeländerungen, Paketen, Umschreiben und Verdichten. Danach hat jeder Schlüssel
/// die zuletzt bestätigte Fassung oder die eine, die noch unterwegs war, und die Dateien zeigen
/// denselben Stand wie der Index. Belegt den Absturz des Prozesses, nicht den Stromausfall. Mehr Runden:
/// `OCDB_CRASH_ROUNDS=400 cargo test --release -p opencachedb-hot --test crash`.
#[test]
fn kill_9_loses_and_duplicates_nothing() {
    let rounds = std::env::var("OCDB_CRASH_ROUNDS").map_or(8, |v| v.parse().unwrap());
    for round in 0..rounds {
        let d = TempDir::new();
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["crash_child", "--exact", "--ignored", "--nocapture"])
            .env("OCDB_CRASH_ROOT", &d.0)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut acked = [0i64; THREADS as usize];
        let mut n = 0;
        for line in BufReader::new(child.stdout.take().unwrap()).lines() {
            let line = line.unwrap();
            let Some((_, l)) = line.split_once("ACK ").filter(|(_, l)| l.ends_with(" .")) else {
                continue;
            };
            let v: Vec<i64> = l.split(' ').take(2).map(|x| x.parse().unwrap()).collect();
            assert_eq!(v[1], acked[v[0] as usize] + 1);
            acked[v[0] as usize] = v[1];
            n += 1;
            if n == 500 + round % 8 * 333 {
                child.kill().unwrap();
            }
        }
        child.wait().unwrap();
        assert!(n >= 500);

        let version = |n: i64| (n > 0 && n % 7 != 0).then(|| event(n));
        let s = d.open();
        let mut want = [BTreeMap::new(), BTreeMap::new()];
        for w in 0..THREADS {
            let last = acked[w as usize];
            for k in 0..KEYS {
                let key = format!("k{}", w * KEYS + k);
                let newest = |upto: i64| (1..=upto).rev().find(|n| n % KEYS == k).unwrap_or(0);
                let got = s.get(&t(["a", "b"][w as usize % 2]), &key);
                assert!(
                    got == version(newest(last)) || got == version(newest(last + 1)),
                    "Runde {round}, {key}: {got:?}, bestätigt bis {last}"
                );
                if let Some(e) = got {
                    want[w as usize % 2].insert(key, e.ts_ms);
                }
            }
        }
        // `open` hat das WAL umgeschrieben: die Dateien allein müssen denselben Stand zeigen.
        assert_eq!([analytics(&d.0, "a"), analytics(&d.0, "b")], want);
        s.compact(&t("a")).unwrap();
        assert_eq!(analytics(&d.0, "a"), want[0]);
        drop(s);
        let s = d.open();
        for (name, w) in ["a", "b"].iter().zip(&want) {
            assert_eq!(w.keys().filter(|k| s.get(&t(name), k).is_some()).count(), w.len());
        }
    }
}
