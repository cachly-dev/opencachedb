//! Speicherbudget: was der cgroup erlaubt und wie viel Seitencache wache Brains belegen dürfen.
//!
//! mmap-Seiten sind **nicht** kostenlos: sie zählen in `memory.current` des cgroups. Saubere
//! Dateiseiten kann der Kernel zurückholen, sie lösen also keinen OOM aus, aber sind mehr
//! Brains wach, als hineinpassen, liest jede Suche wieder von der Platte.
//!
//! * [`CgroupMemory`] liest Grenze und Verbrauch (cgroup v2, sonst v1), mit der
//!   **kleinsten** Grenze entlang des Pfads bis zur Wurzel.
//! * [`PageCacheBudget`] führt Buch über wache Brains und nennt die am längsten
//!   ungenutzten, sobald die Summe das Budget übersteigt. Gerechnet wird mit der Dateigröße,
//!   der Obergrenze dessen, was ein Brain im Seitencache belegen kann.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

/// Grenze und Verbrauch des eigenen cgroups in Bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CgroupMemory {
    /// `None` = keine Grenze gesetzt.
    pub limit: Option<u64>,
    pub current: u64,
    pub active_file: u64,
    pub inactive_file: u64,
}

/// cgroup v1 meldet "keine Grenze" als Zahl nahe `i64::MAX`.
const V1_UNLIMITED: u64 = 1 << 62;

impl CgroupMemory {
    /// Liest den cgroup dieses Prozesses. `None`, wenn es keinen lesbaren gibt.
    pub fn read() -> Option<CgroupMemory> {
        let paths = std::fs::read_to_string("/proc/self/cgroup").ok()?;
        CgroupMemory::read_from(&paths, Path::new("/sys/fs/cgroup"))
    }

    /// Wie [`CgroupMemory::read`], mit vorgegebenem Inhalt von `/proc/self/cgroup` und Einhängepunkt.
    pub fn read_from(proc_self_cgroup: &str, mount: &Path) -> Option<CgroupMemory> {
        let mut v2 = None;
        let mut v1 = None;
        for line in proc_self_cgroup.lines() {
            let mut f = line.splitn(3, ':');
            let (Some(_), Some(ctrl), Some(path)) = (f.next(), f.next(), f.next()) else {
                continue;
            };
            if ctrl.is_empty() {
                v2 = Some(path);
            } else if ctrl.split(',').any(|c| c == "memory") {
                v1 = Some(path);
            }
        }
        v2.and_then(|p| read_tree(mount, p, "memory.max", "memory.current", ""))
            .or_else(|| {
                let m = mount.join("memory");
                v1.and_then(|p| read_tree(&m, p, "memory.limit_in_bytes", "memory.usage_in_bytes", "total_"))
            })
    }

    /// Verbrauch ohne sofort rückholbaren Seitencache (wie ihn auch der kubelet rechnet).
    pub fn working_set(&self) -> u64 {
        self.current.saturating_sub(self.inactive_file)
    }

    /// Verbrauch ohne jeden Datei-Seitencache: das, was sich nicht zurückholen lässt.
    pub fn unreclaimable(&self) -> u64 {
        self.current
            .saturating_sub(self.inactive_file)
            .saturating_sub(self.active_file)
    }
}

fn number(path: PathBuf) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

fn read_tree(mount: &Path, path: &str, max: &str, current: &str, prefix: &str) -> Option<CgroupMemory> {
    let own = mount.join(path.trim_start_matches('/'));
    // Im Container ist oft nur der eigene cgroup eingehängt, der Pfad aber der des Hosts.
    let dir = if own.join(current).is_file() {
        own
    } else {
        mount.to_owned()
    };
    let mut m = CgroupMemory {
        current: number(dir.join(current))?,
        ..CgroupMemory::default()
    };
    for line in std::fs::read_to_string(dir.join("memory.stat"))
        .unwrap_or_default()
        .lines()
    {
        if let Some((k, v)) = line.strip_prefix(prefix).and_then(|l| l.split_once(' ')) {
            match k {
                "active_file" => m.active_file = v.trim().parse().unwrap_or(0),
                "inactive_file" => m.inactive_file = v.trim().parse().unwrap_or(0),
                _ => {}
            }
        }
    }
    m.limit = dir
        .ancestors()
        .take_while(|d| d.starts_with(mount))
        .filter_map(|d| number(d.join(max))) // "max" ist keine Zahl = keine Grenze
        .filter(|&l| l < V1_UNLIMITED)
        .min();
    Some(m)
}

/// Buchführung über wache Brains mit LRU-Verdrängung.
#[derive(Clone, Debug, Default)]
pub struct PageCacheBudget {
    limit: u64,
    used: u64,
    clock: u64,
    awake: HashMap<String, (u64, u64)>,
    by_age: BTreeMap<u64, String>,
}

impl PageCacheBudget {
    pub fn new(limit: u64) -> PageCacheBudget {
        PageCacheBudget {
            limit,
            ..PageCacheBudget::default()
        }
    }

    /// Budget aus dem cgroup: Grenze minus nicht rückholbarer Verbrauch minus `reserve`.
    /// `None` ohne Grenze.
    pub fn from_cgroup(m: &CgroupMemory, reserve: u64) -> Option<PageCacheBudget> {
        m.limit
            .map(|l| PageCacheBudget::new(l.saturating_sub(m.unreclaimable()).saturating_sub(reserve)))
    }

    /// Neue Grenze, z. B. nach erneutem Lesen des cgroups. Wirkt beim nächsten [`Self::touch`].
    pub fn set_limit(&mut self, limit: u64) {
        self.limit = limit;
    }

    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// Summe der Dateigrößen wacher Brains.
    pub fn used(&self) -> u64 {
        self.used
    }

    pub fn awake(&self) -> usize {
        self.awake.len()
    }

    /// Meldet die Nutzung von `tenant` (`mapped_bytes` = [`crate::Store::mapped_bytes`]) und
    /// liefert die Brains, die jetzt schlafen gelegt werden sollen, das älteste zuerst.
    /// Sie sind bereits ausgebucht. `tenant` selbst ist nie dabei, auch wenn es allein zu groß ist.
    pub fn touch(&mut self, tenant: &str, mapped_bytes: u64) -> Vec<String> {
        self.release(tenant);
        self.clock += 1;
        self.used = self.used.saturating_add(mapped_bytes);
        let mut victims = Vec::new();
        while self.used > self.limit {
            let Some((_, name)) = self.by_age.pop_first() else {
                break;
            };
            if let Some((bytes, _)) = self.awake.remove(&name) {
                self.used = self.used.saturating_sub(bytes);
            }
            victims.push(name);
        }
        self.awake.insert(tenant.to_owned(), (mapped_bytes, self.clock));
        self.by_age.insert(self.clock, tenant.to_owned());
        victims
    }

    /// Bucht ein Brain aus, das schlafen gelegt wurde.
    pub fn release(&mut self, tenant: &str) -> bool {
        let Some((bytes, age)) = self.awake.remove(tenant) else {
            return false;
        };
        self.by_age.remove(&age);
        self.used = self.used.saturating_sub(bytes);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Tree(PathBuf);

    impl Tree {
        fn new(tag: &str, files: &[(&str, &str)]) -> Tree {
            let root = std::env::temp_dir().join(format!("cortex-cgroup-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            for (p, c) in files {
                let p = root.join(p);
                std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                std::fs::write(p, c).unwrap();
            }
            Tree(root)
        }
    }

    impl Drop for Tree {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn v2_takes_the_smallest_limit_on_the_path() {
        let t = Tree::new(
            "v2",
            &[
                ("pod/memory.max", "1000\n"),
                ("pod/app/memory.max", "max\n"),
                ("pod/app/memory.current", "700\n"),
                ("pod/app/memory.stat", "anon 200\ninactive_file 300\nactive_file 150\n"),
            ],
        );
        let m = CgroupMemory::read_from("0::/pod/app\n", &t.0).unwrap();
        assert_eq!(
            m,
            CgroupMemory {
                limit: Some(1000),
                current: 700,
                active_file: 150,
                inactive_file: 300
            }
        );
        assert_eq!((m.working_set(), m.unreclaimable()), (400, 250));
        assert_eq!(PageCacheBudget::from_cgroup(&m, 100).unwrap().limit(), 650);
    }

    #[test]
    fn v1_in_a_container_falls_back_to_the_mount_root() {
        let t = Tree::new(
            "v1",
            &[
                ("memory/memory.limit_in_bytes", "9223372036854771712\n"),
                ("memory/memory.usage_in_bytes", "500\n"),
                (
                    "memory/memory.stat",
                    "inactive_file 1\ntotal_inactive_file 100\ntotal_active_file 50\n",
                ),
            ],
        );
        let m = CgroupMemory::read_from("4:memory:/docker/abc\n0::/\n", &t.0).unwrap();
        assert_eq!(
            m,
            CgroupMemory {
                limit: None,
                current: 500,
                active_file: 50,
                inactive_file: 100
            }
        );
        assert!(PageCacheBudget::from_cgroup(&m, 0).is_none());
    }

    #[test]
    fn garbage_is_none_not_a_panic() {
        let t = Tree::new("bad", &[("memory.current", "abc"), ("memory.max", "")]);
        for s in ["", "::", "0::/", "x", "4:memory:/../..\n"] {
            assert_eq!(CgroupMemory::read_from(s, &t.0), None, "{s:?}");
        }
    }

    #[test]
    fn budget_evicts_least_recently_used() {
        let mut b = PageCacheBudget::new(100);
        assert!(b.touch("a", 40).is_empty());
        assert!(b.touch("b", 40).is_empty());
        assert!(b.touch("a", 40).is_empty(), "erneute Nutzung zählt nicht doppelt");
        assert_eq!(b.touch("c", 40), vec!["b"]);
        assert_eq!((b.used(), b.awake()), (80, 2));
        assert_eq!(b.touch("riese", 500), vec!["a", "c"], "das aktive Brain bleibt");
        assert!(b.release("riese") && !b.release("riese"));
        assert_eq!((b.used(), b.awake()), (0, 0));
    }
}
