//! Row model of the F3 timing lists: a tree of timings, smoothed and ranked without UI code.
//!
//! The overlay shows no collapsing sections; every parent lists its parts right below it.
//! Values are smoothed and the order only changes when a lower row clearly beats a higher one,
//! so lines do not jump between frames.

use std::collections::HashMap;

/// Smoothing factor per published sample (the snapshot refreshes a few times a second).
const EMA_ALPHA: f32 = 0.35;
/// A row overtakes its upper neighbour only when it is this much larger (hysteresis).
const SWAP_RATIO: f32 = 1.25;
/// Rows in every top-level list (CPU, GPU).
pub const TOP_ROOTS: usize = 10;
/// Rows in every sub-list.
pub const TOP_PARTS: usize = 5;
/// Slack when checking that parts fit into their parent (smoothing and clock jitter), ms.
pub const SUM_TOLERANCE_MS: f32 = 0.5;

/// Input timing with optional parts and plain-text counters shown below it.
#[derive(Clone, Debug, Default)]
pub struct TimingNode {
    pub name: &'static str,
    pub ms: f32,
    pub children: Vec<TimingNode>,
    pub notes: Vec<String>,
}

impl TimingNode {
    pub fn new(name: &'static str, ms: f32) -> Self {
        Self { name, ms, children: Vec::new(), notes: Vec::new() }
    }

    pub fn with(mut self, children: Vec<TimingNode>) -> Self {
        self.children = children;
        self
    }

    pub fn note(mut self, text: String) -> Self {
        self.notes.push(text);
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowKind {
    Timing,
    /// Counter line without a bar.
    Note,
    /// Placeholder keeping the list at its fixed length.
    Empty,
}

/// One display line.
#[derive(Clone, Debug, PartialEq)]
pub struct PerfRow {
    pub depth: u8,
    pub label: String,
    pub ms: f32,
    pub kind: RowKind,
}

/// Smoothed values and the last order of each sibling group, keyed by path.
#[derive(Default)]
pub struct PerfSmoother {
    values: HashMap<String, f32>,
    order: HashMap<String, Vec<&'static str>>,
}

impl PerfSmoother {
    pub fn clear(&mut self) {
        self.values.clear();
        self.order.clear();
    }

    /// Folds one published sample into the smoothed values and re-ranks every group.
    pub fn update(&mut self, roots: &[TimingNode]) {
        self.update_group("", roots);
    }

    fn update_group(&mut self, path: &str, nodes: &[TimingNode]) {
        for node in nodes {
            let key = format!("{path}/{}", node.name);
            let value = self.values.entry(key.clone()).or_insert(node.ms);
            *value += (node.ms - *value) * EMA_ALPHA;
            self.update_group(&key, &node.children);
        }
        let values = &self.values;
        let order = self.order.entry(path.to_owned()).or_default();
        order.retain(|name| nodes.iter().any(|n| n.name == *name));
        for node in nodes {
            if !order.contains(&node.name) {
                order.push(node.name);
            }
        }
        let value = |name: &str| values.get(&format!("{path}/{name}")).copied().unwrap_or(0.0);
        // Bubble passes: swap neighbours only past the hysteresis ratio. New rows start at the
        // end and climb as far as their value earns.
        for _ in 0..order.len() {
            let mut swapped = false;
            for i in 1..order.len() {
                if value(order[i]) > value(order[i - 1]) * SWAP_RATIO + 1e-4 {
                    order.swap(i - 1, i);
                    swapped = true;
                }
            }
            if !swapped {
                break;
            }
        }
    }

    fn smoothed(&self, path: &str, node: &TimingNode) -> f32 {
        self.values.get(&format!("{path}/{}", node.name)).copied().unwrap_or(node.ms)
    }

    /// Flat display lines, parents before their parts, groups in smoothed rank order.
    /// `numbered` prefixes top-level rows with their place ("1. Name").
    pub fn rows(&self, roots: &[TimingNode], numbered: bool) -> Vec<PerfRow> {
        let mut rows = Vec::new();
        self.push_group("", roots, 0, numbered, &mut rows);
        rows
    }

    fn push_group(&self, path: &str, nodes: &[TimingNode], depth: u8, numbered: bool, rows: &mut Vec<PerfRow>) {
        let mut sorted: Vec<&TimingNode> = nodes.iter().collect();
        match self.order.get(path) {
            Some(order) => sorted.sort_by_key(|n| order.iter().position(|name| *name == n.name).unwrap_or(usize::MAX)),
            None => sorted.sort_by(|a, b| b.ms.total_cmp(&a.ms)),
        }
        // Fixed row count per list: top N by rank, padded with placeholders. Rows that own a
        // sub-list are kept in the selection so the overall height does not depend on ranking.
        let cap = if depth == 0 { TOP_ROOTS } else { TOP_PARTS };
        let mut keep = vec![false; sorted.len()];
        for flag in keep.iter_mut().take(cap) {
            *flag = true;
        }
        for i in cap..sorted.len() {
            if sorted[i].children.is_empty() {
                continue;
            }
            if let Some(j) = (0..cap.min(sorted.len())).rev().find(|&j| keep[j] && sorted[j].children.is_empty()) {
                keep[j] = false;
                keep[i] = true;
            }
        }
        let mut place = 0;
        let mut shown = 0;
        for (node, _) in sorted.into_iter().zip(keep).filter(|(_, k)| *k) {
            shown += 1;
            let ms = self.smoothed(path, node);
            place += 1;
            let label = if numbered && depth == 0 { format!("{place}. {}", node.name) } else { node.name.to_owned() };
            rows.push(PerfRow { depth, label, ms, kind: RowKind::Timing });
            if !node.children.is_empty() {
                self.push_group(&format!("{path}/{}", node.name), &node.children, depth + 1, false, rows);
            }
            for note in &node.notes {
                rows.push(PerfRow { depth: depth + 1, label: note.clone(), ms: 0.0, kind: RowKind::Note });
            }
        }
        for _ in shown..cap {
            rows.push(PerfRow { depth, label: "—".to_owned(), ms: 0.0, kind: RowKind::Empty });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree(a: f32, b: f32) -> Vec<TimingNode> {
        vec![
            TimingNode::new("A", a).with(vec![TimingNode::new("a1", a * 0.2), TimingNode::new("a2", a * 0.6), TimingNode::new("a0", 0.0)]),
            TimingNode::new("B", b),
        ]
    }

    fn settled(roots: &[TimingNode]) -> PerfSmoother {
        let mut s = PerfSmoother::default();
        for _ in 0..40 {
            s.update(roots);
        }
        s
    }

    #[test]
    fn groups_sorted_by_time_descending() {
        let roots = tree(10.0, 2.0);
        let rows = settled(&roots).rows(&roots, true);
        let labels: Vec<_> = rows.iter().take(6).map(|r| r.label.as_str()).collect();
        assert_eq!(labels, ["1. A", "a2", "a1", "a0", "—", "—"]);
        assert_eq!(rows[6].label, "2. B");
        let roots = tree(1.0, 5.0);
        let rows = settled(&roots).rows(&roots, true);
        assert_eq!(rows[0].label, "1. B");
    }

    fn count(rows: &[PerfRow], depth: u8) -> usize {
        rows.iter().filter(|r| r.depth == depth && r.kind != RowKind::Note).count()
    }

    fn flat(n: usize) -> Vec<TimingNode> {
        (0..n).map(|i| TimingNode::new(Box::leak(format!("n{i}").into_boxed_str()), i as f32 * 0.3)).collect()
    }

    #[test]
    fn top_list_has_fixed_row_count() {
        for n in [0, 1, 3, 10, 15] {
            let roots = flat(n);
            let rows = settled(&roots).rows(&roots, true);
            assert_eq!(rows.len(), TOP_ROOTS, "{n} roots");
        }
        // Zero values stay visible.
        let roots = flat(2);
        let rows = settled(&roots).rows(&roots, false);
        assert!(rows.iter().any(|r| r.kind == RowKind::Timing && r.ms == 0.0));
    }

    #[test]
    fn sublist_has_fixed_row_count_and_height_is_stable() {
        let build = |parts: usize, a: f32, b: f32| {
            vec![
                TimingNode::new("A", a).with(flat(parts)),
                TimingNode::new("B", b).with(flat(parts)),
            ]
        };
        let mut heights = Vec::new();
        for (parts, a, b) in [(1, 1.0, 2.0), (3, 2.0, 1.0), (8, 0.0, 0.0), (5, 9.0, 0.1)] {
            let roots = build(parts, a, b);
            let rows = settled(&roots).rows(&roots, true);
            assert_eq!(count(&rows, 1), 2 * TOP_PARTS, "{parts} parts");
            heights.push(rows.len());
        }
        assert!(heights.windows(2).all(|w| w[0] == w[1]), "{heights:?}");
    }

    #[test]
    fn child_bearing_rows_are_not_cut_from_the_top() {
        let mut roots = flat(12);
        roots[0] = TimingNode::new("tiny", 0.0).with(flat(2));
        let rows = settled(&roots).rows(&roots, false);
        assert!(rows.iter().any(|r| r.label == "tiny"));
        assert_eq!(count(&rows, 0), TOP_ROOTS);
    }

    #[test]
    fn parts_fit_into_parent() {
        let roots = tree(10.0, 2.0);
        let s = settled(&roots);
        let rows = s.rows(&roots, false);
        let parent = rows[0].ms;
        let parts: f32 = rows.iter().filter(|r| r.depth == 1 && r.kind == RowKind::Timing).map(|r| r.ms).sum();
        assert!(parts <= parent + SUM_TOLERANCE_MS, "{parts} > {parent}");
    }

    #[test]
    fn near_ties_do_not_flip_order() {
        let mut s = PerfSmoother::default();
        for _ in 0..30 {
            s.update(&tree(5.0, 4.8));
        }
        let first = s.rows(&tree(5.0, 4.8), false)[0].label.clone();
        // Noise within the hysteresis band must never swap the top rows.
        for i in 0..40 {
            let (a, b) = if i % 2 == 0 { (4.8, 5.0) } else { (5.0, 4.8) };
            let roots = tree(a, b);
            s.update(&roots);
            assert_eq!(s.rows(&roots, false)[0].label, first);
        }
    }

    #[test]
    fn counters_follow_their_parent() {
        let roots = vec![TimingNode::new("P", 3.0).note("Dirty 2".into()), TimingNode::new("Q", 1.0)];
        let rows = settled(&roots).rows(&roots, false);
        assert_eq!(rows[1].kind, RowKind::Note);
        assert_eq!(rows[1].depth, 1);
        assert_eq!(rows[2].label, "Q");
    }

    #[test]
    fn overlay_has_no_collapsing_widgets() {
        let source = include_str!("hud.rs");
        let perf = &source[source.find("fn perf_window").unwrap()..source.find("fn camera_debug").unwrap()];
        assert!(!perf.contains("Collapsing") && !perf.contains("collapsing"));
    }
}
