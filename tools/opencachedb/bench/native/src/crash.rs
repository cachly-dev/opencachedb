//! Last für `matrix.py --crash`: schreibt, bis jemand den Prozess oder den Server mit SIGKILL beendet, und prüft danach,
//! was übrig ist.
//!
//! Jeder Schreiber hat fünf eigene Schlüssel und zählt seine Änderungen durch. Änderung `n` steht damit fest und mit ihr
//! der ganze Stand danach. Nach dem Absturz muss genau der Stand der letzten bestätigten Änderung da sein, oder der
//! einen, die gerade unterwegs war: weniger heißt verloren, etwas dazwischen heißt halb geschrieben.

use std::io::Write;

use opencachedb_hot::{Record, TenantId};
use serde_json::json;

use crate::{sample, tenants, Client, System};

const WRITERS: usize = 4;
const KEYS: u64 = 5;

/// Je Schlüssel die Nummer der Änderung, die ihn zuletzt geschrieben hat.
type Stand = [Option<u64>; KEYS as usize];

fn id(round: &str, writer: usize, key: u64) -> String {
    format!("c{round}-{writer}-{key}")
}

/// Jede siebte Änderung löscht, jede elfte ersetzt alle fünf Zeilen auf einmal.
fn after(stand: &mut Stand, n: u64) {
    if n.is_multiple_of(7) {
        stand[(n % KEYS) as usize] = None;
    } else if n.is_multiple_of(11) {
        *stand = [Some(n); KEYS as usize];
    } else {
        stand[(n % KEYS) as usize] = Some(n);
    }
}

pub fn write<S: System>(open: impl Fn() -> S, a: &[String]) {
    let (sys, tenants, round) = (open(), tenants(), &a[0]);
    std::thread::scope(|s| {
        for (w, tenant) in tenants.iter().enumerate().take(WRITERS) {
            let sys = &sys;
            s.spawn(move || {
                let mut c = sys.client();
                for n in 1.. {
                    let key = id(round, w, n % KEYS);
                    if n.is_multiple_of(7) {
                        c.delete(tenant, &key);
                    } else if n.is_multiple_of(11) {
                        let rows: Vec<_> = (0..KEYS)
                            .map(|k| Record {
                                id: id(round, w, k),
                                event: sample(n),
                            })
                            .collect();
                        c.put_many(tenant, &rows);
                    } else {
                        c.put(tenant, &key, &sample(n));
                    }
                    // Eine Zeile je write, erst nach der Bestätigung.
                    std::io::stdout().write_all(format!("{w} {n} .\n").as_bytes()).unwrap();
                }
            });
        }
    });
}

fn found(c: &mut impl Client, tenant: &TenantId, round: &str, writer: usize) -> Stand {
    std::array::from_fn(|k| {
        let e = c.get(tenant, &id(round, writer, k as u64))?;
        let n = (e.ts_ms - sample(0).ts_ms) as u64;
        assert_eq!(e, sample(n), "Zeile verfälscht");
        Some(n)
    })
}

/// Gibt je Runde und Schreiber den Stand aus, der wirklich da ist; -1, wo er zu keiner der beiden Änderungen passt.
pub fn check<S: System>(open: impl Fn() -> S, a: &[String]) {
    let (sys, tenants) = (open(), tenants());
    let mut c = sys.client();
    let mut out = Vec::new();
    for r in a {
        let (round, acked) = r.split_once(':').unwrap();
        for (w, last) in acked.split(',').enumerate() {
            let last: u64 = last.parse().unwrap();
            let mut want = Stand::default();
            (1..=last).for_each(|n| after(&mut want, n));
            let there = found(&mut c, &tenants[w], round, w);
            let mut next = want;
            after(&mut next, last + 1);
            // Ändert `last + 1` nichts, sind beide Stände gleich; dann gilt der frühere.
            out.push(match there {
                _ if there == want => last as i64,
                _ if there == next => last as i64 + 1,
                _ => -1,
            });
        }
    }
    println!("{}", json!({ "found": out }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stand_follows_from_the_number_of_changes() {
        let mut s = Stand::default();
        (1..=6).for_each(|n| after(&mut s, n));
        assert_eq!(s, [Some(5), Some(6), Some(2), Some(3), Some(4)]);
        after(&mut s, 7); // löscht Schlüssel 2
        assert_eq!(s[2], None);
        (8..=11).for_each(|n| after(&mut s, n));
        assert_eq!(s, [Some(11); 5]);
    }
}
