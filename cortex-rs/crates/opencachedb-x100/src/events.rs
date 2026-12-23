//! Die Zahlenspalten eines Mandanten aus einer Scherbe, gepackt für Auswertungen.

use opencachedb_hot::decode_event;

use crate::packed::{from_signed, scan, Column, Total};
use crate::Shard;

/// Zeit, Latenz, Kosten.
type Line = (u64, Option<u64>, Option<u64>);

/// Stand der Zeilen beim Aufruf von [`Events::new`], nach Zeit geordnet. Spätere Änderungen kommen nicht hinein.
#[derive(Clone, Debug)]
pub struct Events {
    /// Mit [`from_signed`] umgerechnet.
    pub ts_ms: Column,
    pub latency_us: Column,
    pub cost_tokens: Column,
}

impl Events {
    /// Liest die ganze Scherbe, nimmt aber nur Zeilen von `tenant`. Zeilen, die keine Ereignisse sind, fehlen.
    pub fn new(shard: &Shard, tenant: &str) -> Events {
        let mut rows: Vec<Line> = Vec::new();
        shard.each(|key, value| {
            if key.tenant == tenant.as_bytes() {
                if let Some(e) = decode_event(value) {
                    rows.push((from_signed(e.ts_ms), e.latency_us, e.cost_tokens));
                }
            }
        });
        // Zeitlich benachbarte Zeilen in einem Block: nur so lässt ein Zeitfilter Blöcke aus.
        rows.sort_unstable_by_key(|r| r.0);
        let column = |f: fn(&Line) -> Option<u64>| Column::new(&rows.iter().map(f).collect::<Vec<_>>());
        Events {
            ts_ms: column(|r| Some(r.0)),
            latency_us: column(|r| r.1),
            cost_tokens: column(|r| r.2),
        }
    }

    pub fn bytes(&self) -> usize {
        self.ts_ms.bytes() + self.latency_us.bytes() + self.cost_tokens.bytes()
    }

    /// Summe der Latenz aller Zeilen mit `from <= ts_ms < to` und mindestens `cost` Tokens. Mit `cost = None` zählen
    /// auch Zeilen ohne Kosten.
    pub fn latency(&self, from: i64, to: i64, cost: Option<u64>) -> Total {
        if from >= to {
            return Total::default();
        }
        let time = (&self.ts_ms, from_signed(from)..=from_signed(to - 1));
        match cost {
            Some(least) => scan(&[time, (&self.cost_tokens, least..=u64::MAX)], &self.latency_us),
            None => scan(&[time], &self.latency_us),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{encode_event, Backend, Config, Engine, Key};
    use opencachedb_hot::{EventKind, UsageEvent};

    #[test]
    fn only_rows_of_the_tenant_count() {
        let d = std::env::temp_dir().join(format!("ocdb-x100-events-{}", std::process::id()));
        let cfg = Config {
            shards: 1,
            backend: Backend::Direct,
            segment_bytes: 1 << 20,
            ..Config::default()
        };
        let mut e = Engine::open(&d, cfg).unwrap();
        let s = &mut e.shards_mut()[0];
        for i in 0..3000i64 {
            let event = UsageEvent {
                ts_ms: i - 1500,
                event: EventKind::Query,
                query_hash: None,
                hit: None,
                latency_us: Some(i as u64),
                cost_tokens: (i % 3 > 0).then_some(i as u64 % 10),
                lesson_row_id: None,
                injected_tokens: None,
                prevented_tokens: None,
                prevented_error: None,
            };
            let (id, value) = (format!("k{i}"), encode_event(&event).unwrap());
            s.put(Key::new(["a", "b"][i as usize % 2], &id).unwrap(), Some(&value))
                .unwrap();
        }
        s.commit().unwrap();
        let a = Events::new(s, "a");
        for (from, to, cost) in [
            (-100, 100, None),
            (i64::MIN, i64::MAX, Some(4)),
            (5, 5, None),
            (0, 900, Some(8)),
        ] {
            let want = (0..3000u64).step_by(2).filter(|i| {
                let t = *i as i64 - 1500;
                (from..to).contains(&t) && cost.is_none_or(|c| i % 3 > 0 && i % 10 >= c)
            });
            let want: Vec<u64> = want.collect();
            let got = a.latency(from, to, cost);
            assert_eq!(
                (got.rows, got.sum),
                (want.len() as u64, want.iter().map(|x| u128::from(*x)).sum())
            );
        }
        assert_eq!(Events::new(s, "c").ts_ms.rows(), 0);
        drop(e);
        std::fs::remove_dir_all(d).unwrap();
    }
}
