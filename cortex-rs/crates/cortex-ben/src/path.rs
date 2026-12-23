//! Modul 2: beste Belegkette über typisierte Kanten, deren Gültigkeiten sich überschneiden.
//!
//! Der Punktwert ist die Summe der Log-Gewichte (max-plus). Der **Zeitschnitt sprengt aber den
//! Halbring**: Wer je Knoten nur die beste Teilkette behält, verliert Ketten, deren schwächerer
//! Anfang später noch gilt. Exakt wird es mit Etiketten `(Gewicht, Intervall)` und
//! Pareto-Dominanz: A verdrängt B nur, wenn A mindestens so schwer ist **und** B zeitlich umfasst.
//! Jede Fortsetzung von B ist dann auch eine von A, mit mindestens gleichem Wert.
//!
//! Das Muster ist eine Folge von Relationsmengen; `part-of`, `affects` und `fixes` bleiben
//! getrennte Typen. Überschneidung heißt „gilt gleichzeitig“, nicht „geschah nacheinander“.

use crate::{ensure, Invalid};

/// Halboffen: `from <= t < to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval {
    pub from: i64,
    pub to: i64,
}

impl Interval {
    pub const ALWAYS: Interval = Interval {
        from: i64::MIN,
        to: i64::MAX,
    };

    pub fn new(from: i64, to: i64) -> Self {
        Self { from, to }
    }

    pub fn cut(self, o: Self) -> Option<Self> {
        let (from, to) = (self.from.max(o.from), self.to.min(o.to));
        (from < to).then_some(Self { from, to })
    }

    fn contains(self, o: Self) -> bool {
        self.from <= o.from && self.to >= o.to
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Edge {
    pub from: u32,
    pub to: u32,
    /// Relationstyp 0..64.
    pub rel: u8,
    /// Log-Vertrauen, `<= 0`.
    pub weight: f32,
    pub valid: Interval,
}

/// Unveränderlicher Graph in CSR-Form.
#[derive(Debug, Clone)]
pub struct TypedGraph {
    offsets: Vec<u32>,
    edges: Vec<Edge>,
}

/// Beste Kette zu einem Knoten, samt Beleg zum Nachprüfen.
#[derive(Debug, Clone, PartialEq)]
pub struct PathHit {
    pub node: u32,
    pub score: f32,
    pub valid: Interval,
    /// Kanten in Laufrichtung, zeigen in [`TypedGraph::edge`].
    pub edges: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PathResult {
    /// Absteigend nach Punktwert, bei Gleichstand nach Knoten.
    pub hits: Vec<PathHit>,
    /// `false`, wenn die Etikettengrenze gegriffen hat: dann sind die Werte nur untere Schranken.
    pub exact: bool,
}

#[derive(Clone, Copy)]
struct Label {
    node: u32,
    weight: f32,
    valid: Interval,
    parent: u32,
    edge: u32,
}

const NONE: u32 = u32::MAX;

impl TypedGraph {
    pub fn new(nodes: usize, mut edges: Vec<Edge>) -> Result<Self, Invalid> {
        ensure(nodes < NONE as usize && edges.len() < NONE as usize, "Graph zu gross")?;
        for e in &edges {
            ensure(
                (e.from as usize) < nodes && (e.to as usize) < nodes,
                "Kante zeigt ins Leere",
            )?;
            ensure(e.rel < 64, "Relationstyp muss < 64 sein")?;
            ensure(
                e.weight.is_finite() && e.weight <= 0.0,
                "Gewicht muss endlich und <= 0 sein",
            )?;
            ensure(e.valid.from < e.valid.to, "leeres Zeitintervall")?;
        }
        edges.sort_by_key(|e| e.from); // stabil: gleiche Eingabe, gleiche Nummern
        let mut offsets = vec![0u32; nodes + 1];
        edges.iter().for_each(|e| offsets[e.from as usize + 1] += 1);
        for i in 0..nodes {
            offsets[i + 1] += offsets[i];
        }
        Ok(Self { offsets, edges })
    }

    pub fn edge(&self, i: u32) -> &Edge {
        &self.edges[i as usize]
    }

    pub fn bytes(&self) -> usize {
        size_of_val(&self.offsets[..]) + size_of_val(&self.edges[..])
    }

    /// Läuft `pattern` (je Schritt eine Bitmaske erlaubter Relationen) ab `starts`.
    /// `max_labels` begrenzt die Pareto-Etiketten je Knoten und Schritt.
    pub fn search(
        &self,
        starts: &[(u32, f32)],
        pattern: &[u64],
        window: Interval,
        max_labels: usize,
    ) -> Result<PathResult, Invalid> {
        let nodes = self.offsets.len() - 1;
        ensure(max_labels > 0, "max_labels muss > 0 sein")?;
        ensure(window.from < window.to, "leeres Zeitfenster")?;
        let mut arena: Vec<Label> = Vec::new();
        let mut slots: Vec<Vec<u32>> = vec![Vec::new(); nodes];
        let mut touched: Vec<u32> = Vec::new();
        let mut exact = true;
        for &(node, weight) in starts {
            ensure((node as usize) < nodes, "Startknoten unbekannt")?;
            ensure(weight.is_finite() && weight <= 0.0, "Startgewicht muss <= 0 sein")?;
            let l = Label {
                node,
                weight,
                valid: window,
                parent: NONE,
                edge: NONE,
            };
            exact &= insert(&mut arena, &mut slots, &mut touched, l, max_labels);
        }
        for &mask in pattern {
            let frontier: Vec<u32> = touched
                .drain(..)
                .flat_map(|n| std::mem::take(&mut slots[n as usize]))
                .collect();
            for parent in frontier {
                let p = arena[parent as usize];
                let (a, b) = (self.offsets[p.node as usize], self.offsets[p.node as usize + 1]);
                for edge in a..b {
                    let e = &self.edges[edge as usize];
                    if mask >> e.rel & 1 == 0 {
                        continue;
                    }
                    let Some(valid) = p.valid.cut(e.valid) else { continue };
                    let l = Label {
                        node: e.to,
                        weight: p.weight + e.weight,
                        valid,
                        parent,
                        edge,
                    };
                    exact &= insert(&mut arena, &mut slots, &mut touched, l, max_labels);
                }
            }
        }
        let mut hits: Vec<PathHit> = touched
            .iter()
            .filter_map(|&n| {
                let best = slots[n as usize].iter().copied().reduce(|a, b| {
                    if arena[b as usize].weight > arena[a as usize].weight {
                        b
                    } else {
                        a
                    }
                })?;
                let l = arena[best as usize];
                let (mut edges, mut at) = (Vec::with_capacity(pattern.len()), l);
                while at.edge != NONE {
                    edges.push(at.edge);
                    at = arena[at.parent as usize];
                }
                edges.reverse();
                Some(PathHit {
                    node: n,
                    score: l.weight,
                    valid: l.valid,
                    edges,
                })
            })
            .collect();
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.node.cmp(&b.node)));
        Ok(PathResult { hits, exact })
    }
}

/// Fügt ein, was nicht dominiert ist. `false`, wenn dabei etwas Undominiertes verloren ging.
fn insert(arena: &mut Vec<Label>, slots: &mut [Vec<u32>], touched: &mut Vec<u32>, l: Label, max: usize) -> bool {
    let slot = &mut slots[l.node as usize];
    let covers = |a: &Label, b: &Label| a.weight >= b.weight && a.valid.contains(b.valid);
    if slot.iter().any(|&i| covers(&arena[i as usize], &l)) {
        return true;
    }
    if slot.is_empty() {
        touched.push(l.node);
    }
    slot.retain(|&i| !covers(&l, &arena[i as usize]));
    slot.push(arena.len() as u32);
    arena.push(l);
    if slot.len() <= max {
        return true;
    }
    let worst = (0..slot.len())
        .min_by(|&a, &b| {
            arena[slot[a] as usize]
                .weight
                .total_cmp(&arena[slot[b] as usize].weight)
        })
        .unwrap_or(0);
    slot.swap_remove(worst);
    false
}
