//! LambdaMART: Boosting auf den Lambda-Gradienten von nDCG@k (Burges 2010), Histogramm-Splits,
//! blattweises Wachstum. Eigene Umsetzung nach den Formeln, ohne fremden Code.
//!
//! Je Paar (i, j) derselben Frage mit Gewinn g_i > g_j, sigma = 1:
//!   rho = 1 / (1 + exp(s_i - s_j)),  d = |g_i - g_j| * |D(r_i) - D(r_j)| / IDCG
//!   lambda_i += rho * d,  lambda_j -= rho * d,  h_i, h_j += rho * (1 - rho) * d
//! Blattwert = Summe lambda / (Summe h + l2).

use std::fmt::Write;

#[derive(Debug, Clone, Copy)]
pub struct TrainParams {
    pub trees: usize,
    pub leaves: usize,
    pub learning_rate: f64,
    pub min_leaf: usize,
    pub l2: f64,
    /// nDCG@k: nur Paare, von denen eines gerade in den ersten k steht.
    pub k: usize,
}

impl Default for TrainParams {
    fn default() -> Self {
        Self {
            trees: 200,
            leaves: 16,
            learning_rate: 0.07,
            min_leaf: 100,
            l2: 1.0,
            k: 10,
        }
    }
}

/// Zeilenweise Merkmale. `groups[i]` ist das Ende (exklusiv) der i-ten Frage.
pub struct TrainSet<'a> {
    pub x: &'a [f32],
    pub n_features: usize,
    /// Gewinn je Zeile, >= 0 (0/1 oder weiche Lehrerpunkte).
    pub gain: &'a [f32],
    pub groups: &'a [usize],
    /// Gewicht je Frage.
    pub weight: &'a [f32],
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Node {
    feature: u16,
    threshold: f32,
    /// Kinder: >= 0 Knoten, < 0 Blatt -(i + 1).
    left: i16,
    right: i16,
}

#[derive(Debug, Clone, PartialEq, Default)]
struct Tree {
    nodes: Vec<Node>,
    leaves: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    n_features: usize,
    trees: Vec<Tree>,
}

impl Tree {
    fn score(&self, x: &[f32]) -> f32 {
        if self.nodes.is_empty() {
            return self.leaves[0];
        }
        let mut i = 0i16;
        while i >= 0 {
            let n = &self.nodes[i as usize];
            // NaN geht nach rechts
            i = if x[n.feature as usize] <= n.threshold {
                n.left
            } else {
                n.right
            };
        }
        self.leaves[(-(i + 1)) as usize]
    }
}

impl Model {
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    /// Ein Punkt je Zeile. Panik, wenn `x` keine ganze Zahl von Zeilen enthaelt.
    pub fn score(&self, x: &[f32], out: &mut Vec<f32>) {
        assert_eq!(x.len() % self.n_features, 0, "Merkmalszahl passt nicht zum Modell");
        out.clear();
        out.extend(
            x.chunks_exact(self.n_features)
                .map(|r| self.trees.iter().map(|t| t.score(r)).sum::<f32>()),
        );
    }

    /// Wie oft jedes Merkmal einen Split traegt.
    pub fn split_counts(&self) -> Vec<usize> {
        let mut c = vec![0; self.n_features];
        self.trees
            .iter()
            .flat_map(|t| &t.nodes)
            .for_each(|n| c[n.feature as usize] += 1);
        c
    }

    /// Textform; Gleitkommazahlen als Bitmuster, also verlustfrei.
    pub fn to_text(&self) -> String {
        let mut s = format!("cortex-ltr 1 {} {}\n", self.n_features, self.trees.len());
        for t in &self.trees {
            let _ = write!(s, "{} {}", t.nodes.len(), t.leaves.len());
            for n in &t.nodes {
                let _ = write!(s, " {} {:08x} {} {}", n.feature, n.threshold.to_bits(), n.left, n.right);
            }
            for l in &t.leaves {
                let _ = write!(s, " {:08x}", l.to_bits());
            }
            s.push('\n');
        }
        s
    }

    /// Liest [`Model::to_text`]. Prueft alle Verweise; ein Kind liegt immer hinter seinem Elternknoten,
    /// darum kann die Auswertung nicht kreisen.
    pub fn from_text(s: &str) -> Result<Self, String> {
        fn num<T: std::str::FromStr>(w: Option<&str>) -> Result<T, String> {
            w.and_then(|x| x.parse().ok()).ok_or_else(|| "Zahl erwartet".into())
        }
        fn float(w: Option<&str>) -> Result<f32, String> {
            let b = w
                .and_then(|x| u32::from_str_radix(x, 16).ok())
                .ok_or("Bitmuster erwartet")?;
            Some(f32::from_bits(b))
                .filter(|f| f.is_finite())
                .ok_or_else(|| "nicht endlich".into())
        }
        let mut lines = s.lines();
        let mut head = lines.next().unwrap_or("").split(' ');
        if (head.next(), head.next()) != (Some("cortex-ltr"), Some("1")) {
            return Err("kein cortex-ltr-Modell der Fassung 1".into());
        }
        let (n_features, n_trees): (usize, usize) = (num(head.next())?, num(head.next())?);
        // Ein Knoten nennt sein Merkmal als u16. Ohne Grenze belegt `split_counts` beliebig viel Speicher.
        if n_features == 0 || n_features > 1 << 16 {
            return Err("Merkmalszahl von 1 bis 65536 erwartet".into());
        }
        let mut trees = Vec::new();
        for line in lines {
            let mut w = line.split(' ');
            let (nn, nl): (usize, usize) = (num(w.next())?, num(w.next())?);
            if nl.checked_sub(1) != Some(nn) || nl > i16::MAX as usize {
                return Err("Baum mit falscher Blattzahl".into());
            }
            let mut t = Tree::default();
            for i in 0..nn {
                let n = Node {
                    feature: num(w.next())?,
                    threshold: float(w.next())?,
                    left: num(w.next())?,
                    right: num(w.next())?,
                };
                let ok = |c: i16| {
                    if c >= 0 {
                        (c as usize) > i && (c as usize) < nn
                    } else {
                        (-(c + 1)) as usize <= nn
                    }
                };
                if n.feature as usize >= n_features || !ok(n.left) || !ok(n.right) {
                    return Err("ungueltiger Knoten".into());
                }
                t.nodes.push(n);
            }
            for _ in 0..nl {
                t.leaves.push(float(w.next())?);
            }
            if w.next().is_some() {
                return Err("Rest in der Zeile".into());
            }
            trees.push(t);
        }
        if trees.len() != n_trees {
            return Err("falsche Baumzahl".into());
        }
        let most = |t: &Tree| t.leaves.iter().fold(0.0, |m: f64, l| m.max(f64::from(l.abs())));
        if trees.iter().map(most).sum::<f64>() > MAX_POINT {
            return Err("Blaetter zu gross: der Punkt liefe ueber".into());
        }
        Ok(Self { n_features, trees })
    }
}

/// Groesserer Betrag eines Punktes waere nicht mehr sicher eine endliche `f32`.
pub(crate) const MAX_POINT: f64 = f32::MAX as f64 / 4.0;

const BINS: usize = 64;

/// Schwellen an den Quantilen; der Topf b enthaelt Werte <= cuts[b]. NaN liegt immer rechts von allen, wie in
/// [`Tree::score`], und gibt selbst keine Schwelle her.
fn cuts(col: &[f32]) -> Vec<f32> {
    let all = col.len();
    let mut col: Vec<f32> = col.iter().copied().filter(|v| !v.is_nan()).collect();
    if col.is_empty() {
        return Vec::new();
    }
    col.sort_unstable_by(f32::total_cmp);
    let mut c: Vec<f32> = (1..BINS)
        .map(|i| col[(i * col.len() / BINS).min(col.len() - 1)])
        .collect();
    c.dedup();
    if c.last() == col.last() && col.len() == all {
        c.pop(); // rechts davon laege nichts
    }
    c.retain(|v| v.is_finite());
    c
}

type Hist = Vec<[f64; 3]>; // (lambda, h, Anzahl) je Merkmal x Topf

struct Leaf {
    rows: Vec<u32>,
    hist: Hist,
    best: Option<Split>,
    /// Knoten, dessen Kind dieses Blatt ist, und ob es das linke ist.
    parent: Option<(usize, bool)>,
}

#[derive(Clone, Copy)]
struct Split {
    gain: f64,
    feature: usize,
    bin: usize,
}

fn histogram(rows: &[u32], bins: &[Vec<u8>], l: &[f64], h: &[f64]) -> Hist {
    let mut out = vec![[0.0; 3]; bins.len() * BINS];
    for (f, col) in bins.iter().enumerate() {
        let part = &mut out[f * BINS..(f + 1) * BINS];
        for &r in rows {
            let e = &mut part[col[r as usize] as usize];
            e[0] += l[r as usize];
            e[1] += h[r as usize];
            e[2] += 1.0;
        }
    }
    out
}

fn best_split(hist: &Hist, n_features: usize, p: &TrainParams) -> Option<Split> {
    let mut best: Option<Split> = None;
    for f in 0..n_features {
        let part = &hist[f * BINS..(f + 1) * BINS];
        let t = part
            .iter()
            .fold([0.0; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
        let whole = t[0] * t[0] / (t[1] + p.l2);
        let mut a = [0.0; 3];
        for (b, e) in part.iter().enumerate().take(BINS - 1) {
            (0..3).for_each(|i| a[i] += e[i]);
            let r = [t[0] - a[0], t[1] - a[1], t[2] - a[2]];
            if a[2] < p.min_leaf as f64 || r[2] < p.min_leaf as f64 {
                continue;
            }
            let gain = a[0] * a[0] / (a[1] + p.l2) + r[0] * r[0] / (r[1] + p.l2) - whole;
            if gain > 1e-9 && best.is_none_or(|s| gain > s.gain) {
                best = Some(Split {
                    gain,
                    feature: f,
                    bin: b,
                });
            }
        }
    }
    best
}

fn lambdas(set: &TrainSet, s: &[f32], k: usize, l: &mut [f64], h: &mut [f64]) {
    l.fill(0.0);
    h.fill(0.0);
    let discount = |r: usize| if r < k { 1.0 / (r as f64 + 2.0).log2() } else { 0.0 };
    let mut from = 0;
    for (g, &to) in set.groups.iter().enumerate() {
        let gain = &set.gain[from..to];
        let mut ideal: Vec<f32> = gain.to_vec();
        ideal.sort_unstable_by(|a, b| b.total_cmp(a));
        let idcg: f64 = ideal
            .iter()
            .take(k)
            .enumerate()
            .map(|(r, &x)| x as f64 * discount(r))
            .sum();
        if idcg > 0.0 {
            let mut order: Vec<usize> = (0..to - from).collect();
            order.sort_by(|&a, &b| s[from + b].total_cmp(&s[from + a]).then(a.cmp(&b)));
            for ra in 0..order.len().min(k) {
                for rb in ra + 1..order.len() {
                    let (a, b) = (order[ra], order[rb]);
                    let d = (gain[a] - gain[b]).abs() as f64;
                    if d == 0.0 {
                        continue;
                    }
                    let (i, j) = if gain[a] > gain[b] {
                        (from + a, from + b)
                    } else {
                        (from + b, from + a)
                    };
                    let w = set.weight[g] as f64 * d * (discount(ra) - discount(rb)) / idcg;
                    let rho = 1.0 / (1.0 + ((s[i] - s[j]) as f64).exp());
                    l[i] += rho * w;
                    l[j] -= rho * w;
                    h[i] += rho * (1.0 - rho) * w;
                    h[j] += rho * (1.0 - rho) * w;
                }
            }
        }
        from = to;
    }
}

/// Trainiert ein Modell. Kein Zufall: gleiche Eingabe auf gleicher Plattform, gleiches Modell.
pub fn train(set: &TrainSet, p: &TrainParams) -> Model {
    let n = set.gain.len();
    assert!(n > 0 && set.x.len() == n * set.n_features && set.groups.last() == Some(&n));
    assert_eq!(set.groups.len(), set.weight.len());
    assert!(p.leaves >= 2 && p.leaves <= i16::MAX as usize && p.k >= 1);
    let mut cut: Vec<Vec<f32>> = Vec::new();
    let mut bins: Vec<Vec<u8>> = Vec::new();
    for f in 0..set.n_features {
        let col: Vec<f32> = (0..n).map(|r| set.x[r * set.n_features + f]).collect();
        let c = cuts(&col);
        let bin = |v: &f32| {
            if v.is_nan() {
                c.len()
            } else {
                c.partition_point(|t| t < v)
            }
        };
        bins.push(col.iter().map(|v| bin(v) as u8).collect());
        cut.push(c);
    }
    let (mut s, mut l, mut h) = (vec![0.0f32; n], vec![0.0; n], vec![0.0; n]);
    let mut trees = Vec::with_capacity(p.trees);
    for _ in 0..p.trees {
        lambdas(set, &s, p.k, &mut l, &mut h);
        let rows: Vec<u32> = (0..n as u32).collect();
        let hist = histogram(&rows, &bins, &l, &h);
        let best = best_split(&hist, set.n_features, p);
        let mut open = vec![Leaf {
            rows,
            hist,
            best,
            parent: None,
        }];
        let mut nodes: Vec<Node> = Vec::new();
        while open.len() < p.leaves {
            let gain = |x: &Leaf| x.best.map_or(0.0, |b| b.gain);
            let Some(i) = (0..open.len()).reduce(|a, b| if gain(&open[b]) > gain(&open[a]) { b } else { a }) else {
                break;
            };
            let Some(sp) = open[i].best else { break };
            let leaf = open.swap_remove(i);
            let col = &bins[sp.feature];
            let (lr, rr): (Vec<u32>, Vec<u32>) = leaf.rows.iter().partition(|&&r| col[r as usize] as usize <= sp.bin);
            let id = nodes.len();
            if let Some((q, left)) = leaf.parent {
                *(if left { &mut nodes[q].left } else { &mut nodes[q].right }) = id as i16;
            }
            nodes.push(Node {
                feature: sp.feature as u16,
                threshold: cut[sp.feature][sp.bin],
                left: 0,
                right: 0,
            });
            // Nur das kleinere Kind zaehlen, das andere ist die Differenz.
            let small_left = lr.len() <= rr.len();
            let small = histogram(if small_left { &lr } else { &rr }, &bins, &l, &h);
            let big: Hist = leaf
                .hist
                .iter()
                .zip(&small)
                .map(|(a, b)| [a[0] - b[0], a[1] - b[1], a[2] - b[2]])
                .collect();
            let (lh, rh) = if small_left { (small, big) } else { (big, small) };
            for (rows, hist, left) in [(lr, lh, true), (rr, rh, false)] {
                let best = best_split(&hist, set.n_features, p);
                open.push(Leaf {
                    rows,
                    hist,
                    best,
                    parent: Some((id, left)),
                });
            }
        }
        let mut leaves = Vec::with_capacity(open.len());
        for (i, leaf) in open.iter().enumerate() {
            let (a, b) = leaf
                .rows
                .iter()
                .fold((0.0, 0.0), |(a, b), &r| (a + l[r as usize], b + h[r as usize]));
            let v = (p.learning_rate * a / (b + p.l2)) as f32;
            if let Some((q, left)) = leaf.parent {
                *(if left { &mut nodes[q].left } else { &mut nodes[q].right }) = -(i as i16) - 1;
            }
            leaf.rows.iter().for_each(|&r| s[r as usize] += v);
            leaves.push(v);
        }
        trees.push(Tree { nodes, leaves });
    }
    Model {
        n_features: set.n_features,
        trees,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 60 Fragen zu 20 Zeilen; relevant ist, wo Merkmal 0 UND 1 hoch sind (linear nicht trennbar je Frage).
    fn toy() -> (Vec<f32>, Vec<f32>, Vec<usize>) {
        let (mut x, mut g, mut e, mut z) = (vec![], vec![], vec![], 7u64);
        let mut rnd = || {
            z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (z >> 40) as f32 / (1u64 << 24) as f32
        };
        for _ in 0..60 {
            for _ in 0..20 {
                let (a, b, c) = (rnd(), rnd(), rnd());
                x.extend([a, b, c]);
                g.push((a > 0.6 && b > 0.6) as u8 as f32);
            }
            e.push(g.len());
        }
        (x, g, e)
    }

    fn fit() -> (Model, Vec<f32>, Vec<f32>, Vec<usize>) {
        let (x, g, e) = toy();
        let w = vec![1.0; e.len()];
        let p = TrainParams {
            trees: 60,
            leaves: 8,
            min_leaf: 10,
            l2: 0.1,
            ..Default::default()
        };
        let m = train(
            &TrainSet {
                x: &x,
                n_features: 3,
                gain: &g,
                groups: &e,
                weight: &w,
            },
            &p,
        );
        (m, x, g, e)
    }

    #[test]
    fn learns_a_conjunction_and_ignores_noise() {
        let (m, x, g, e) = fit();
        let mut s = Vec::new();
        m.score(&x, &mut s);
        let (mut from, mut ok, mut n) = (0, 0, 0);
        for to in e {
            if g[from..to].contains(&1.0) {
                let top = (from..to).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap();
                ok += (g[top] == 1.0) as usize;
                n += 1;
            }
            from = to;
        }
        assert!(ok * 100 >= n * 98, "{ok} von {n}");
        let c = m.split_counts();
        assert!(c[0] > c[2] && c[1] > c[2], "{c:?}");
    }

    #[test]
    fn deterministic_and_text_round_trip_is_bit_exact() {
        let (m, x, ..) = fit();
        assert_eq!(m, fit().0);
        let back = Model::from_text(&m.to_text()).unwrap();
        assert_eq!(back, m);
        let (mut a, mut b) = (vec![], vec![]);
        m.score(&x, &mut a);
        back.score(&x, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn rejects_broken_models() {
        for bad in [
            "",
            "cortex-ltr 2 3 0",
            "cortex-ltr 1 0 0",
            "cortex-ltr 1 3 1",
            "cortex-ltr 1 3 1\n1 2 9 00000000 -1 -2 00000000 00000000", // Merkmal 9 von 3
            "cortex-ltr 1 3 1\n1 2 0 00000000 0 -2 00000000 00000000",  // Kreis
            "cortex-ltr 1 3 1\n1 2 0 00000000 -1 -3 00000000 00000000", // Blatt 2 von 2
            "cortex-ltr 1 3 1\n0 1 7fc00000",                           // NaN
            "cortex-ltr 1 3 1\n0 1 00000000 5",
        ] {
            assert!(Model::from_text(bad).is_err(), "{bad}");
        }
        assert!(Model::from_text("cortex-ltr 1 3 1\n0 1 3f800000").is_ok());
    }

    #[test]
    fn constant_features_give_a_constant_model() {
        let set = TrainSet {
            x: &[1.0; 8],
            n_features: 2,
            gain: &[1.0, 0.0, 0.0, 1.0],
            groups: &[4],
            weight: &[1.0],
        };
        let m = train(
            &set,
            &TrainParams {
                trees: 3,
                min_leaf: 1,
                ..Default::default()
            },
        );
        let mut s = Vec::new();
        m.score(set.x, &mut s);
        assert!(s.windows(2).all(|w| w[0] == w[1]));
    }
}
