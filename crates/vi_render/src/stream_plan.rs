//! Pure scheduling of GPU region uploads: which pending regions run this frame, which wait.
//! Kept free of GPU types so budget, fairness and range hysteresis are unit-testable.

/// What a pending region is. Order of declaration is the priority order outside the fair mix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Player/tool edit or a face neighbour of one: never deferred.
    Edit,
    /// Partial mask or neighbour LOD refresh without edit.
    Rest,
    /// Whole-region replacement of an empty/uniform/procedural chunk: almost free, never deferred.
    Trivial,
    /// Whole-region coarse silhouette (hides cave air, cheap).
    Silhouette,
    /// Whole-region exact detail.
    Exact,
}

#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub index: usize,
    pub mask: u64,
    pub class: Class,
    /// Requested by the latest rendered view.
    pub visible: bool,
    /// Streaming priority in voxels (smaller = sooner): distance to the focus, biased towards
    /// the direction of travel (`vi_world::stream_order::priority`).
    pub dist: f32,
    /// Chunks (8³) of an exact region that hold mixed voxels; the rest are uniform and nearly
    /// free to mirror. Scales the cost of `Class::Exact` (0..=64; 64 when unknown).
    pub dense: u8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Planned {
    pub index: usize,
    pub mask: u64,
    pub edit: bool,
    /// Exact region beyond the effective range: upload it as the far tier.
    pub far: bool,
}

#[derive(Debug, Default)]
pub struct Plan {
    pub run: Vec<Planned>,
    pub deferred: Vec<(usize, u64)>,
    /// Cost units of `run` (exact region = 1.0).
    pub spent: f32,
    /// Units the budget allowed.
    pub limit: f32,
    /// Distance of the farthest deferred in-range exact region, if any.
    pub backlog_far_dist: Option<f32>,
    /// Exact regions inside the range that wait: the signal for range throttling.
    pub backlog_exact: u32,
}

/// Cost of one candidate relative to an exact region.
pub fn weight(c: &Candidate, far: bool) -> f32 {
    match c.class {
        Class::Edit => 1.0,
        Class::Exact if !far => exact_weight(c.dense),
        // A far-tier exact region still builds its full LOD pyramid: dearer than a silhouette.
        Class::Exact => FAR_WEIGHT * exact_weight(c.dense),
        Class::Silhouette => SILHOUETTE_WEIGHT,
        Class::Trivial => TRIVIAL_WEIGHT,
        Class::Rest => (c.mask.count_ones() as f32 / 64.0).clamp(REST_MIN_WEIGHT, 1.0),
    }
}

/// Cost of an exact region relative to a fully mixed one: the uniform chunks of a cave wall or
/// a thin surface shell skip the voxel-by-voxel pyramid work, so a region with few mixed chunks
/// is much cheaper than the measured average.
fn exact_weight(dense: u8) -> f32 {
    EXACT_MIN_WEIGHT + (1.0 - EXACT_MIN_WEIGHT) * (dense.min(64) as f32 / 64.0)
}

const EXACT_MIN_WEIGHT: f32 = 0.4;
pub const SILHOUETTE_WEIGHT: f32 = 0.25;
const FAR_WEIGHT: f32 = 0.6;
const REST_MIN_WEIGHT: f32 = 0.1;
const TRIVIAL_WEIGHT: f32 = 0.02;
/// Silhouettes per exact region in the fair mix: equal cost share.
const MIX_SILHOUETTES: usize = 4;

/// Picks regions for one frame. `unit_cost_ms` is the measured cost of an exact region,
/// `range` the effective exact range in voxels (farther exact regions go to the far tier).
pub fn plan(cands: Vec<Candidate>, unit_cost_ms: f32, budget_ms: f32, range: f32) -> Plan {
    let limit = budget_ms / unit_cost_ms.max(0.01);
    let mut out = Plan { limit, ..Plan::default() };
    let by_dist = |a: &Candidate, b: &Candidate| a.dist.total_cmp(&b.dist).then(a.index.cmp(&b.index));
    let mut visible = Vec::new();
    let (mut rest, mut silh, mut exact) = (Vec::new(), Vec::new(), Vec::new());
    for c in cands {
        match c.class {
            Class::Edit => {
                out.spent += 1.0;
                out.run.push(Planned { index: c.index, mask: c.mask, edit: true, far: false });
            }
            Class::Trivial => {
                out.run.push(Planned { index: c.index, mask: c.mask, edit: true, far: false });
            }
            Class::Rest => rest.push(c),
            Class::Silhouette | Class::Exact if c.visible => {
                visible.push((c, c.class == Class::Exact && c.dist > range));
            }
            Class::Silhouette => silh.push((c, false)),
            Class::Exact if c.dist > range => silh.push((c, true)),
            Class::Exact => exact.push(c),
        }
    }
    rest.sort_by(by_dist);
    visible.sort_by(|a, b| by_dist(&a.0, &b.0));
    silh.sort_by(|a, b| by_dist(&a.0, &b.0));
    exact.sort_by(by_dist);
    let (mut rest, mut silh, mut exact) = (rest.into_iter().peekable(), silh.into_iter().peekable(), exact.into_iter().peekable());
    let take = |out: &mut Plan, c: Candidate, far: bool| {
        out.spent += weight(&c, far);
        out.run.push(Planned { index: c.index, mask: c.mask, edit: false, far });
    };
    let fits = |out: &Plan, w: f32, any: bool| out.spent + w <= limit || !any;
    let mut any = false;
    let mut visible = visible.into_iter().peekable();
    while let Some(&(c, far)) = visible.peek() {
        if !fits(&out, weight(&c, far), any) { break; }
        visible.next();
        take(&mut out, c, far);
        any = true;
    }
    // Rest first, at most half of the budget, so a neighbour flood cannot starve streaming.
    while let Some(c) = rest.peek() {
        let w = weight(c, false);
        if out.spent + w > limit * 0.5 && any { break; }
        if !fits(&out, w, any) { break; }
        let c = rest.next().unwrap();
        take(&mut out, c, false);
        any = true;
    }
    // Near zone first, silhouettes and exact regions by priority alone: the many silhouettes of a
    // cave's far rock must not delay the exact regions around the player.
    loop {
        let s = silh.peek().filter(|(c, _)| c.dist <= near_dist()).copied();
        let e = exact.peek().filter(|c| c.dist <= near_dist()).copied();
        let exact_first = match (s, e) {
            (None, None) => break,
            (Some(_), None) => false,
            (None, Some(_)) => true,
            (Some((sc, _)), Some(ec)) => ec.dist < sc.dist,
        };
        // Capped below the whole budget so mid-distance exact regions keep progressing.
        let near_fits = |out: &Plan, w: f32, any: bool| out.spent + w <= limit * NEAR_SHARE || !any;
        if exact_first {
            let c = e.unwrap();
            if !near_fits(&out, weight(&c, false), any) { break; }
            exact.next();
            take(&mut out, c, false);
        } else {
            let (c, far) = s.unwrap();
            if !near_fits(&out, weight(&c, far), any) { break; }
            silh.next();
            take(&mut out, c, far);
        }
        any = true;
    }
    // Fair mix: MIX_SILHOUETTES silhouettes, then one exact region, nearest first in each.
    'mix: loop {
        let mut progressed = false;
        for _ in 0..MIX_SILHOUETTES {
            let Some(&(c, far)) = silh.peek() else { break };
            if !fits(&out, weight(&c, far), any) { break 'mix; }
            silh.next();
            take(&mut out, c, far);
            any = true;
            progressed = true;
        }
        if let Some(&c) = exact.peek() {
            if !fits(&out, weight(&c, false), any) { break 'mix; }
            exact.next();
            take(&mut out, c, false);
            any = true;
            progressed = true;
        }
        if !progressed { break; }
    }
    // Leftover budget goes back to rest.
    while let Some(c) = rest.peek() {
        if !fits(&out, weight(c, false), any) { break; }
        let c = rest.next().unwrap();
        take(&mut out, c, false);
        any = true;
    }
    out.deferred.extend(rest.map(|c| (c.index, c.mask)));
    out.deferred.extend(silh.map(|(c, _)| (c.index, c.mask)));
    out.backlog_exact = exact.len() as u32;
    out.backlog_far_dist = exact.clone().map(|c| c.dist).max_by(f32::total_cmp);
    for (c, far) in visible {
        if c.class == Class::Exact && !far {
            out.backlog_exact += 1;
            out.backlog_far_dist = Some(out.backlog_far_dist.map_or(c.dist, |dist| dist.max(c.dist)));
        }
        out.deferred.push((c.index, c.mask));
    }
    out.deferred.extend(exact.map(|c| (c.index, c.mask)));
    out
}

/// Priority (voxels, see `vi_world::stream_order`) within which regions are taken strictly
/// nearest first, whatever their class: 6 regions (about 19 m) around the player, further
/// along the direction of travel.
pub const NEAR_FIRST_DIST: f32 = 192.0;

/// A/B switch for measurements: `VI_STREAM_LEGACY` restores the old order (plain distance, no near-first phase).
pub fn legacy() -> bool {
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LEGACY.get_or_init(|| std::env::var_os("VI_STREAM_LEGACY").is_some())
}

fn near_dist() -> f32 { if legacy() { -1.0 } else { NEAR_FIRST_DIST } }
/// Largest share of a sync's budget the near-first phase may take.
const NEAR_SHARE: f32 = 0.75;

pub const BUDGET_MIN_MS: f32 = 6.0;
pub const BUDGET_MAX_MS: f32 = 14.0;
/// Budget floor while regions of the near zone wait: the player is about to reach them.
pub const BUDGET_NEAR_MS: f32 = 8.0;
/// Queue length at which the budget reaches its maximum.
const BUDGET_FULL_BACKLOG: f32 = 2000.0;

/// CPU budget of one sync, ms: grows with the queue so a long load finishes in minutes,
/// not tens of minutes, while a short queue stays cheap.
pub fn budget_ms(queued: u32) -> f32 {
    BUDGET_MIN_MS + (BUDGET_MAX_MS - BUDGET_MIN_MS) * (queued as f32 / BUDGET_FULL_BACKLOG).min(1.0)
}

/// [`budget_ms`], raised to [`BUDGET_NEAR_MS`] while costly work of the near zone waits.
pub fn budget_with_near_ms(queued: u32, near_waiting: bool) -> f32 {
    let base = budget_ms(queued);
    if near_waiting { base.max(BUDGET_NEAR_MS) } else { base }
}

/// Whether `cands` hold streamed work (silhouette or exact) inside the near zone.
pub fn near_work_waiting(cands: &[Candidate]) -> bool {
    cands.iter().any(|c| matches!(c.class, Class::Silhouette | Class::Exact) && c.dist <= near_dist())
}

pub const RANGE_MAX: f32 = 4096.0;
pub const RANGE_MIN: f32 = 256.0;
/// In-range exact regions waiting that count as an overloaded queue / as a drained one.
const BACKLOG_HIGH: u32 = 128;
const BACKLOG_LOW: u32 = 16;
const SHRINK_AFTER: u32 = 30;
const SHRINK_EVERY: u32 = 20;
const GROW_AFTER: u32 = 90;
const SHRINK_FACTOR: f32 = 0.85;
const GROW_FACTOR: f32 = 1.2;
/// Per-frame slew of the visible range, so fog and LOD move smoothly.
const SLEW_DOWN: f32 = 0.97;
const SLEW_UP: f32 = 1.01;

/// Runtime-only exact range. Shrinks when the upload queue stays long, recovers when it
/// stays short; the dead band between the thresholds holds the state (no chattering).
#[derive(Clone, Debug)]
pub struct RangeController {
    /// Upper bound of the range, voxels; `RANGE_MAX` unless the user configured a smaller radius.
    max: f32,
    range: f32,
    target: f32,
    over: u32,
    under: u32,
    cooldown: u32,
}

impl Default for RangeController {
    fn default() -> Self { Self { max: RANGE_MAX, range: RANGE_MAX, target: RANGE_MAX, over: 0, under: 0, cooldown: 0 } }
}

impl RangeController {
    /// Effective exact range in voxels.
    pub fn range(&self) -> f32 { self.range }

    /// Sets the configured streaming radius, voxels (`None`: `RANGE_MAX`). The adaptive range
    /// shrinks and recovers below it, never above.
    pub fn set_max(&mut self, radius: Option<f32>) {
        let max = radius.map_or(RANGE_MAX, |r| r.clamp(RANGE_MIN, RANGE_MAX));
        self.max = max;
        self.target = self.target.min(max);
        self.range = self.range.min(max);
    }

    /// Call once per sync with the post-plan queue length.
    pub fn update(&mut self, backlog: u32, farthest: Option<f32>) {
        self.cooldown = self.cooldown.saturating_sub(1);
        if backlog >= BACKLOG_HIGH {
            self.over += 1;
            self.under = 0;
        } else if backlog <= BACKLOG_LOW {
            self.under += 1;
            self.over = 0;
        }
        if self.over >= SHRINK_AFTER && self.cooldown == 0 {
            let base = farthest.map_or(self.target, |f| self.target.min(f));
            self.target = (base * SHRINK_FACTOR).clamp(RANGE_MIN.min(self.max), self.max);
            self.cooldown = SHRINK_EVERY;
        }
        if self.under >= GROW_AFTER {
            self.target = (self.target * GROW_FACTOR).min(self.max);
            self.under = GROW_AFTER - 30;
        }
        self.range = if self.target < self.range { (self.range * SLEW_DOWN).max(self.target) }
            else { (self.range * SLEW_UP).min(self.target) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(index: usize, class: Class, dist: f32) -> Candidate {
        Candidate { index, mask: if class == Class::Rest { 0 } else { u64::MAX }, class, visible: false, dist, dense: 64 }
    }

    fn cheap(index: usize, dist: f32, dense: u8) -> Candidate {
        Candidate { dense, ..c(index, Class::Exact, dist) }
    }

    fn ids(p: &Plan) -> Vec<usize> { p.run.iter().map(|r| r.index).collect() }

    #[test]
    fn budget_is_respected_and_rest_waits() {
        let cands: Vec<_> = (0..100).map(|i| c(i, Class::Exact, i as f32)).collect();
        let p = plan(cands, 1.0, 6.0, 1e9);
        assert_eq!(p.run.len(), 6);
        assert_eq!(p.deferred.len(), 94);
        assert!(p.spent <= 6.0);
    }

    #[test]
    fn at_least_one_region_even_when_over_budget() {
        let p = plan(vec![c(7, Class::Exact, 5.0), c(8, Class::Exact, 6.0)], 50.0, 6.0, 1e9);
        assert_eq!(ids(&p), vec![7]);
        assert_eq!(p.deferred.len(), 1);
    }

    #[test]
    fn nearest_first() {
        let cands = vec![c(1, Class::Exact, 90.0), c(2, Class::Exact, 10.0), c(3, Class::Exact, 50.0)];
        let p = plan(cands, 1.0, 2.0, 1e9);
        assert_eq!(ids(&p), vec![2, 3]);
    }

    #[test]
    fn visible_uploads_take_priority_over_closer_background_work() {
        let cands = vec![
            c(1, Class::Exact, 10.0),
            c(2, Class::Silhouette, 20.0),
            Candidate { visible: true, ..c(3, Class::Exact, 260.0) },
            Candidate { visible: true, ..c(4, Class::Silhouette, 250.0) },
        ];
        assert_eq!(ids(&plan(cands.clone(), 1.0, 1.25, 400.0)), vec![4, 3]);
        let partial = plan(cands, 1.0, 0.25, 400.0);
        assert_eq!(ids(&partial), vec![4]);
        assert_eq!(partial.backlog_exact, 2);
        assert_eq!(partial.backlog_far_dist, Some(260.0));
    }

    #[test]
    fn edits_always_run_first_and_ignore_budget() {
        let mut cands: Vec<_> = (0..50).map(|i| c(i, Class::Exact, 1.0)).collect();
        cands.extend((100..110).map(|i| Candidate { index: i, mask: 1, ..c(i, Class::Edit, 999.0) }));
        let p = plan(cands, 1.0, 3.0, 1e9);
        assert!(p.run[..10].iter().all(|r| r.edit));
        assert_eq!(p.run.iter().filter(|r| r.edit).count(), 10);
        assert!(p.run.len() >= 11, "streaming still gets one region");
    }

    #[test]
    fn rest_flood_cannot_starve_streaming_and_vice_versa() {
        let mut cands: Vec<_> = (0..1000).map(|i| c(i, Class::Rest, i as f32)).collect();
        cands.extend((2000..2010).map(|i| c(i, Class::Exact, 1.0)));
        let p = plan(cands, 1.0, 10.0, 1e9);
        assert!(p.run.iter().any(|r| r.index >= 2000), "exact starved by rest");
        let mut cands: Vec<_> = (0..1000).map(|i| c(i, Class::Exact, i as f32)).collect();
        cands.extend((2000..2010).map(|i| c(i, Class::Rest, 1.0)));
        let p = plan(cands, 1.0, 10.0, 1e9);
        assert!(p.run.iter().any(|r| r.index >= 2000), "rest starved by exact");
    }

    #[test]
    fn silhouettes_and_exact_share_budget() {
        let mut cands: Vec<_> = (0..200).map(|i| c(i, Class::Silhouette, 1000.0 + i as f32)).collect();
        cands.extend((500..520).map(|i| c(i, Class::Exact, 1000.0 + i as f32)));
        let p = plan(cands, 1.0, 10.0, 1e9);
        let exact = p.run.iter().filter(|r| r.index >= 500).count();
        assert!(exact >= 3, "exact got {exact}");
        assert!(p.run.len() - exact >= 10);
    }

    #[test]
    fn near_exact_precedes_the_far_silhouette_flood() {
        // A cave: thousands of far silhouettes queued, a few exact regions around the player.
        let mut cands: Vec<_> = (0..2000).map(|i| c(i, Class::Silhouette, 500.0 + i as f32)).collect();
        cands.extend((5000..5003).map(|i| c(i, Class::Exact, 40.0 + i as f32 - 5000.0)));
        let p = plan(cands, 1.0, 4.0, 1e9);
        assert_eq!(&ids(&p)[..3], &[5000, 5001, 5002], "{:?}", ids(&p));
    }

    #[test]
    fn near_phase_is_nearest_first_across_classes_and_leaves_room_for_the_rest() {
        let cands = vec![c(1, Class::Silhouette, 30.0), c(2, Class::Exact, 20.0), c(3, Class::Silhouette, 10.0), c(4, Class::Exact, 900.0)];
        let p = plan(cands, 1.0, 10.0, 1e9);
        assert_eq!(&ids(&p)[..3], &[3, 2, 1]);
        assert!(ids(&p).contains(&4), "the far exact region still runs when budget remains");
        let flood: Vec<_> = (0..500).map(|i| c(i, Class::Silhouette, 10.0 + i as f32 * 0.1)).chain([c(9000, Class::Exact, 900.0)]).collect();
        let p = plan(flood, 1.0, 10.0, 1e9);
        assert!(ids(&p).contains(&9000), "near flood must not starve the rest of the budget");
    }

    #[test]
    fn region_ahead_of_the_motion_is_taken_before_one_behind() {
        use vi_world::stream_order::priority;
        let focus = glam::Vec3::new(1000.0, 1000.0, 1000.0);
        let velocity = glam::Vec3::new(100.0, 0.0, 0.0);
        let centers = [(0usize, glam::Vec3::new(-80.0, 0.0, 0.0)), (1, glam::Vec3::new(80.0, 0.0, 0.0)), (2, glam::Vec3::new(0.0, 0.0, 80.0))];
        let cands: Vec<_> = centers.iter().map(|&(i, off)| c(i, Class::Exact, priority(focus + off, focus, velocity))).collect();
        let p = plan(cands, 1.0, 3.0, 1e9);
        assert_eq!(ids(&p), vec![1, 2, 0], "ahead, beside, behind");
        let still: Vec<_> = centers.iter().map(|&(i, off)| c(i, Class::Exact, priority(focus + off, focus, glam::Vec3::ZERO) + i as f32 * 1e-3)).collect();
        assert_eq!(ids(&plan(still, 1.0, 3.0, 1e9)), vec![0, 1, 2], "stationary: plain distance, index breaks ties");
    }

    #[test]
    fn regions_with_few_mixed_chunks_are_cheap() {
        assert!(weight(&cheap(0, 1.0, 4), false) < 0.5);
        assert_eq!(weight(&cheap(0, 1.0, 64), false), 1.0);
        assert!(weight(&cheap(0, 1.0, 0), false) >= EXACT_MIN_WEIGHT);
        let cands: Vec<_> = (0..40).map(|i| cheap(i, i as f32, 4)).collect();
        let full: Vec<_> = (0..40).map(|i| cheap(i, i as f32, 64)).collect();
        let (a, b) = (plan(cands, 1.0, 6.0, 1e9), plan(full, 1.0, 6.0, 1e9));
        assert!(a.run.len() >= 2 * b.run.len(), "cheap {} vs full {}", a.run.len(), b.run.len());
    }

    #[test]
    fn near_waiting_raises_the_budget_only_for_costly_near_work() {
        let near = [c(1, Class::Exact, 100.0)];
        let far = [c(1, Class::Exact, 900.0)];
        let trivial = [c(1, Class::Trivial, 10.0)];
        assert!(near_work_waiting(&near) && !near_work_waiting(&far) && !near_work_waiting(&trivial));
        assert_eq!(budget_with_near_ms(0, true), BUDGET_NEAR_MS);
        assert_eq!(budget_with_near_ms(0, false), BUDGET_MIN_MS);
        assert_eq!(budget_with_near_ms(1_000_000, true), BUDGET_MAX_MS);
    }

    #[test]
    fn exact_beyond_range_runs_as_far() {
        let p = plan(vec![c(1, Class::Exact, 500.0), c(2, Class::Exact, 50.0)], 1.0, 10.0, 100.0);
        let far: Vec<_> = p.run.iter().filter(|r| r.far).map(|r| r.index).collect();
        assert_eq!(far, vec![1]);
        assert!((p.spent - 1.6).abs() < 1e-6);
    }

    #[test]
    fn queue_drains_without_starvation() {
        let mut queue: Vec<_> = (0..500).map(|i| c(i, if i % 3 == 0 { Class::Exact } else { Class::Silhouette }, (i * 7 % 300) as f32)).collect();
        for frame in 0..400 {
            let p = plan(std::mem::take(&mut queue), 1.0, 6.0, 1e9);
            queue = p.deferred.into_iter().map(|(i, _)| c(i, if i % 3 == 0 { Class::Exact } else { Class::Silhouette }, (i * 7 % 300) as f32)).collect();
            if queue.is_empty() { assert!(frame < 399); return; }
        }
        panic!("queue not drained");
    }

    #[test]
    fn range_shrinks_on_sustained_backlog_and_recovers() {
        let mut r = RangeController::default();
        for _ in 0..400 { r.update(1000, Some(800.0)); }
        assert!(r.range() < 800.0 && r.range() >= RANGE_MIN, "{}", r.range());
        let low = r.range();
        for _ in 0..2000 { r.update(0, None); }
        assert!(r.range() > low * 2.0);
        assert!(r.range() <= RANGE_MAX);
    }

    #[test]
    fn range_ignores_short_spikes_and_dead_band() {
        let mut r = RangeController::default();
        for i in 0..2000 { r.update(if i % 40 < 10 { 1000 } else { 0 }, Some(500.0)); }
        assert_eq!(r.range(), RANGE_MAX, "short spikes must not shrink");
        for _ in 0..2000 { r.update(100, Some(500.0)); }
        assert_eq!(r.range(), RANGE_MAX, "dead band must hold");
    }

    #[test]
    fn trivial_regions_never_wait_and_barely_cost() {
        let mut cands: Vec<_> = (0..500).map(|i| c(i, Class::Trivial, 1e6)).collect();
        cands.extend((1000..1100).map(|i| c(i, Class::Exact, i as f32)));
        let p = plan(cands, 1.0, 6.0, 1e9);
        assert_eq!(p.run.iter().filter(|r| r.index < 500).count(), 500);
        assert!(p.run.iter().filter(|r| r.index >= 1000).count() >= 3, "trivial flood ate the budget");
        assert!(p.spent <= 7.0);
    }

    #[test]
    fn budget_grows_with_queue_and_is_bounded() {
        assert_eq!(budget_ms(0), BUDGET_MIN_MS);
        assert!(budget_ms(500) > budget_ms(100));
        assert_eq!(budget_ms(1_000_000), BUDGET_MAX_MS);
    }

    #[test]
    fn backlog_counts_only_in_range_exact() {
        let mut cands: Vec<_> = (0..50).map(|i| c(i, Class::Exact, 10.0)).collect();
        cands.extend((100..200).map(|i| c(i, Class::Exact, 9000.0)));
        let p = plan(cands, 1.0, 5.0, 100.0);
        assert!(p.backlog_exact > 0 && p.backlog_exact <= 50);
    }

    #[test]
    fn range_moves_smoothly() {
        let mut r = RangeController::default();
        let mut prev = r.range();
        for _ in 0..300 {
            r.update(1000, Some(300.0));
            assert!(r.range() >= prev * 0.969, "jump {prev} -> {}", r.range());
            prev = r.range();
        }
    }

    #[test]
    fn range_does_not_chatter_around_threshold() {
        let mut r = RangeController::default();
        for _ in 0..300 { r.update(1000, Some(300.0)); }
        let mut flips = 0;
        let mut last = r.range();
        let mut dir = 0.0f32;
        for i in 0..1000 {
            r.update(if i % 2 == 0 { 300 } else { 10 }, Some(300.0));
            let d = (r.range() - last).signum();
            if d != 0.0 && dir != 0.0 && d != dir { flips += 1; }
            if d != 0.0 { dir = d; }
            last = r.range();
        }
        assert!(flips <= 2, "flips {flips}");
    }

    #[test]
    fn configured_streaming_radius_caps_range_and_recovery() {
        let mut r = RangeController::default();
        r.set_max(Some(1000.0));
        assert_eq!(r.range(), 1000.0);
        for _ in 0..2000 { r.update(0, None); }
        assert_eq!(r.range(), 1000.0, "recovery stops at the configured radius");
        r.set_max(None);
        for _ in 0..4000 { r.update(0, None); }
        assert_eq!(r.range(), RANGE_MAX);
    }
}
