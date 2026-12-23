//! Compressed-Sparse-Row-Graph fuer die Kantenarten `ersetzt`, `widerspricht`
//! und `verwandt`.
//!
//! # Layout
//!
//! * `offsets: [u32; n + 1]` — Kanten von Knoten `v` liegen in
//!   `edges[offsets[v]..offsets[v + 1]]`, innerhalb nach (Art, Ziel) sortiert.
//! * `edges: [Edge]` — **8 Byte je Kante**: Ziel `u32`, Art `u8`, 1 Byte frei,
//!   Gewicht `u16` (Festkomma, 65535 = 1,0).
//! * `superseded: [u64]` — Bitmenge "hat einen Nachfolger" fuer O(1)-Pruefung.
//!
//! Ungerichtete Arten (`widerspricht`, `verwandt`) stehen in beiden Richtungen.
//! `ersetzt` steht vorwaerts (`Supersedes`, neu -> alt) und rueckwaerts
//! (`SupersededBy`, alt -> neu), damit beide Richtungen ohne Suche gehen.
//! Eine Kante kostet damit 16 Byte (zwei Eintraege), ein Knoten 4 Byte.
//!
//! Traversal und Invalidierung laufen ueber [`Traversal`], das einen
//! Epochen-Stempel je Knoten haelt: "besucht" und "im Treffer-Set" kosten
//! einen Vergleich, ohne dass zwischen zwei Anfragen etwas geleert wird.

/// Kantenart.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EdgeKind {
    /// Quelle ersetzt Ziel (neu -> alt).
    Supersedes = 0,
    /// Quelle wurde durch Ziel ersetzt (alt -> neu).
    SupersededBy = 1,
    /// Quelle und Ziel widersprechen sich.
    Contradicts = 2,
    /// Quelle und Ziel sind verwandt.
    Related = 3,
}

impl EdgeKind {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => EdgeKind::Supersedes,
            1 => EdgeKind::SupersededBy,
            2 => EdgeKind::Contradicts,
            _ => EdgeKind::Related,
        }
    }
}

/// Eine Kante im CSR-Feld (8 Byte).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edge {
    pub target: u32,
    kind: u8,
    _reserved: u8,
    /// Festkomma, 65535 = 1,0.
    pub weight: u16,
}

const _: () = assert!(std::mem::size_of::<Edge>() == 8);

impl Edge {
    pub fn kind(&self) -> EdgeKind {
        EdgeKind::from_u8(self.kind)
    }

    pub fn weight(&self) -> f32 {
        self.weight as f32 / u16::MAX as f32
    }
}

/// Menge von Kantenarten fuer die Traversal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KindMask(u8);

impl KindMask {
    pub const SUPERSEDES: KindMask = KindMask(1 << 0);
    pub const SUPERSEDED_BY: KindMask = KindMask(1 << 1);
    pub const CONTRADICTS: KindMask = KindMask(1 << 2);
    pub const RELATED: KindMask = KindMask(1 << 3);
    pub const ALL: KindMask = KindMask(0x0f);

    #[inline]
    pub fn contains(self, k: EdgeKind) -> bool {
        self.0 & (1 << k as u8) != 0
    }
}

impl std::ops::BitOr for KindMask {
    type Output = KindMask;
    fn bitor(self, o: KindMask) -> KindMask {
        KindMask(self.0 | o.0)
    }
}

fn quantize(w: f32) -> u16 {
    (w.clamp(0.0, 1.0) * u16::MAX as f32).round() as u16
}

/// Sammelt Kanten; [`Self::build`] erzeugt den CSR-Graphen.
pub struct GraphBuilder {
    n: u32,
    raw: Vec<(u32, Edge)>,
}

impl GraphBuilder {
    /// Graph mit den Knoten `0..n`.
    pub fn new(n: u32) -> Self {
        GraphBuilder { n, raw: Vec::new() }
    }

    fn push(&mut self, src: u32, dst: u32, kind: EdgeKind, w: f32) {
        assert!(src < self.n && dst < self.n, "Knoten ausserhalb 0..n");
        self.raw.push((
            src,
            Edge {
                target: dst,
                kind: kind as u8,
                _reserved: 0,
                weight: quantize(w),
            },
        ));
    }

    /// `newer` ersetzt `older`.
    pub fn add_supersedes(&mut self, newer: u32, older: u32, weight: f32) {
        if newer != older {
            self.push(newer, older, EdgeKind::Supersedes, weight);
            self.push(older, newer, EdgeKind::SupersededBy, weight);
        }
    }

    pub fn add_contradicts(&mut self, a: u32, b: u32, weight: f32) {
        if a != b {
            self.push(a, b, EdgeKind::Contradicts, weight);
            self.push(b, a, EdgeKind::Contradicts, weight);
        }
    }

    pub fn add_related(&mut self, a: u32, b: u32, weight: f32) {
        if a != b {
            self.push(a, b, EdgeKind::Related, weight);
            self.push(b, a, EdgeKind::Related, weight);
        }
    }

    /// Sortiert, entfernt doppelte Kanten (das hoechste Gewicht bleibt) und
    /// baut `offsets`/`edges`. Ergebnis haengt nicht von der Einfuege-Reihenfolge ab.
    pub fn build(mut self) -> CsrGraph {
        self.raw
            .sort_unstable_by_key(|&(s, e)| (s, e.kind, e.target, std::cmp::Reverse(e.weight)));
        self.raw.dedup_by_key(|&mut (s, e)| (s, e.kind, e.target));
        let n = self.n as usize;
        let mut offsets = vec![0u32; n + 1];
        for &(s, _) in &self.raw {
            offsets[s as usize + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut superseded = vec![0u64; n.div_ceil(64)];
        for &(s, e) in &self.raw {
            if e.kind() == EdgeKind::SupersededBy {
                superseded[s as usize / 64] |= 1 << (s % 64);
            }
        }
        let edges = self.raw.into_iter().map(|(_, e)| e).collect();
        CsrGraph {
            offsets,
            edges,
            superseded,
        }
    }
}

/// Unveraenderlicher CSR-Graph (siehe Modul-Doku).
pub struct CsrGraph {
    offsets: Vec<u32>,
    edges: Vec<Edge>,
    superseded: Vec<u64>,
}

/// Hoechstens so viele `ersetzt`-Schritte folgt [`CsrGraph::current`] (Schutz vor Zyklen).
pub const MAX_CHAIN: usize = 64;

impl CsrGraph {
    pub fn n_nodes(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Eintraege im Kantenfeld (eine ungerichtete Kante zaehlt doppelt).
    pub fn n_edges(&self) -> usize {
        self.edges.len()
    }

    /// Byte fuer `offsets`, `edges` und die Bitmenge.
    pub fn bytes(&self) -> usize {
        self.offsets.len() * 4 + self.edges.len() * std::mem::size_of::<Edge>() + self.superseded.len() * 8
    }

    #[inline]
    pub fn neighbors(&self, v: u32) -> &[Edge] {
        let v = v as usize;
        &self.edges[self.offsets[v] as usize..self.offsets[v + 1] as usize]
    }

    /// Nachbarn einer Art (Teilbereich, weil nach Art sortiert).
    #[inline]
    pub fn neighbors_of(&self, v: u32, kind: EdgeKind) -> &[Edge] {
        let all = self.neighbors(v);
        let lo = all.partition_point(|e| e.kind < kind as u8);
        let hi = lo + all[lo..].partition_point(|e| e.kind == kind as u8);
        &all[lo..hi]
    }

    /// O(1): hat `v` einen Nachfolger?
    #[inline]
    pub fn is_superseded(&self, v: u32) -> bool {
        self.superseded[v as usize / 64] >> (v % 64) & 1 != 0
    }

    /// Aktueller Stand von `v`: folgt `SupersededBy` (bei mehreren Nachfolgern
    /// dem mit der groessten Id) bis zu einem Knoten ohne Nachfolger,
    /// hoechstens [`MAX_CHAIN`] Schritte.
    pub fn current(&self, mut v: u32) -> u32 {
        for _ in 0..MAX_CHAIN {
            match self.neighbors_of(v, EdgeKind::SupersededBy).last() {
                Some(e) => v = e.target,
                None => return v,
            }
        }
        v
    }
}

/// Ein ueber die Traversal erreichter Knoten.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reached {
    pub node: u32,
    /// 1 oder 2.
    pub hops: u8,
    /// Art der letzten Kante.
    pub via: EdgeKind,
    /// Produkt der Kantengewichte auf dem ersten gefundenen Weg.
    pub score: f32,
}

/// Markierung eines Treffers durch die Konflikt-Invalidierung.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
    /// Position im uebergebenen Treffer-Slice.
    pub hit: u32,
    pub node: u32,
    /// Der Treffer wurde ersetzt.
    pub superseded: bool,
    /// Aktueller Stand (`node`, wenn nicht ersetzt).
    pub current: u32,
    /// Ein anderer Treffer im selben Set, der diesem widerspricht (`u32::MAX` = keiner).
    pub contradicted_by: u32,
}

/// Wiederverwendbarer Zustand fuer Traversal und Invalidierung.
pub struct Traversal {
    stamp: Vec<u32>,
    epoch: u32,
}

impl Traversal {
    pub fn new(g: &CsrGraph) -> Self {
        Traversal {
            stamp: vec![0; g.n_nodes()],
            epoch: 0,
        }
    }

    #[inline]
    fn next_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamp.fill(0);
            self.epoch = 1;
        }
    }

    /// Alle Knoten in hoechstens zwei Schritten von `seeds` ueber Kanten aus
    /// `mask` (ohne die Saat selbst), Breitensuche: erst alle 1-Hop-, dann alle
    /// 2-Hop-Knoten, jeder Knoten einmal.
    pub fn two_hop(&mut self, g: &CsrGraph, seeds: &[u32], mask: KindMask, out: &mut Vec<Reached>) {
        assert_eq!(self.stamp.len(), g.n_nodes(), "Traversal fuer anderen Graphen angelegt");
        out.clear();
        self.next_epoch();
        let ep = self.epoch;
        for &s in seeds {
            self.stamp[s as usize] = ep;
        }
        for &s in seeds {
            for e in g.neighbors(s) {
                if mask.contains(e.kind()) && self.stamp[e.target as usize] != ep {
                    self.stamp[e.target as usize] = ep;
                    out.push(Reached {
                        node: e.target,
                        hops: 1,
                        via: e.kind(),
                        score: e.weight(),
                    });
                }
            }
        }
        let first = out.len();
        for i in 0..first {
            let r = out[i];
            for e in g.neighbors(r.node) {
                if mask.contains(e.kind()) && self.stamp[e.target as usize] != ep {
                    self.stamp[e.target as usize] = ep;
                    out.push(Reached {
                        node: e.target,
                        hops: 2,
                        via: e.kind(),
                        score: r.score * e.weight(),
                    });
                }
            }
        }
    }

    /// Konflikt-Invalidierung: markiert jeden Treffer, der ersetzt wurde (mit
    /// seinem aktuellen Stand) oder dem ein anderer Treffer im selben Set
    /// widerspricht. Unmarkierte Treffer erscheinen nicht in `out`.
    pub fn invalidate(&mut self, g: &CsrGraph, hits: &[u32], out: &mut Vec<Mark>) {
        assert_eq!(self.stamp.len(), g.n_nodes(), "Traversal fuer anderen Graphen angelegt");
        out.clear();
        self.next_epoch();
        let ep = self.epoch;
        for &h in hits {
            self.stamp[h as usize] = ep;
        }
        for (i, &h) in hits.iter().enumerate() {
            let superseded = g.is_superseded(h);
            let contradicted_by = g
                .neighbors_of(h, EdgeKind::Contradicts)
                .iter()
                .find(|e| self.stamp[e.target as usize] == ep)
                .map_or(u32::MAX, |e| e.target);
            if superseded || contradicted_by != u32::MAX {
                out.push(Mark {
                    hit: i as u32,
                    node: h,
                    superseded,
                    current: if superseded { g.current(h) } else { h },
                    contradicted_by,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> CsrGraph {
        let mut b = GraphBuilder::new(8);
        b.add_supersedes(1, 0, 1.0); // 1 ersetzt 0
        b.add_supersedes(2, 1, 1.0); // 2 ersetzt 1
        b.add_contradicts(3, 4, 0.5);
        b.add_related(2, 5, 0.5);
        b.add_related(5, 6, 0.5);
        b.add_related(6, 7, 0.5);
        b.add_related(2, 5, 0.25); // Duplikat, kleineres Gewicht faellt weg
        b.build()
    }

    #[test]
    fn layout_and_lookup() {
        let g = sample();
        assert_eq!(g.n_nodes(), 8);
        assert_eq!(g.n_edges(), 12);
        assert!(g.is_superseded(0) && g.is_superseded(1) && !g.is_superseded(2));
        assert_eq!(g.current(0), 2);
        assert_eq!(g.current(5), 5);
        let r = g.neighbors_of(2, EdgeKind::Related);
        assert_eq!(r.len(), 1);
        assert_eq!((r[0].target, r[0].weight), (5, quantize(0.5)));
        assert_eq!(g.neighbors_of(2, EdgeKind::Supersedes)[0].target, 1);
    }

    #[test]
    fn two_hop_bfs() {
        let g = sample();
        let mut t = Traversal::new(&g);
        let mut out = Vec::new();
        t.two_hop(&g, &[2], KindMask::RELATED, &mut out);
        let got: Vec<(u32, u8)> = out.iter().map(|r| (r.node, r.hops)).collect();
        assert_eq!(got, vec![(5, 1), (6, 2)]);
        assert!((out[1].score - 0.25).abs() < 1e-4);
        t.two_hop(&g, &[2], KindMask::ALL, &mut out);
        let mut nodes: Vec<u32> = out.iter().map(|r| r.node).collect();
        nodes.sort_unstable();
        assert_eq!(nodes, vec![0, 1, 5, 6]);
    }

    #[test]
    fn invalidation() {
        let g = sample();
        let mut t = Traversal::new(&g);
        let mut out = Vec::new();
        t.invalidate(&g, &[0, 3, 4, 5, 2], &mut out);
        assert_eq!(out.len(), 3);
        assert_eq!(
            out[0],
            Mark {
                hit: 0,
                node: 0,
                superseded: true,
                current: 2,
                contradicted_by: u32::MAX
            }
        );
        assert_eq!(out[1].contradicted_by, 4);
        assert_eq!(out[2].contradicted_by, 3);
        // Ohne den Gegenpart im Set kein Widerspruch.
        t.invalidate(&g, &[3, 5], &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn cycle_is_bounded() {
        let mut b = GraphBuilder::new(2);
        b.add_supersedes(0, 1, 1.0);
        b.add_supersedes(1, 0, 1.0);
        let g = b.build();
        let c = g.current(0);
        assert!(c < 2);
    }
}
