use std::{collections::BTreeSet, fmt};

use serde::{Deserialize, Serialize};

use crate::{
    cost::NanoUsd,
    error::{Error, Result},
    workspace::validate_keep_path,
};

const MIN_REMAINING_STEP_FRACTION: f64 = 0.25;
const MIN_ABSOLUTE_SCORE_DELTA: f64 = 1e-9;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Direction {
    Minimize,
    Maximize,
}

impl Direction {
    /// Parses `"minimize"` / `"min"` or `"maximize"` / `"max"`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Usage`] when `raw` does not name a valid optimization direction.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "min" | "minimize" | "lower" => Ok(Self::Minimize),
            "max" | "maximize" | "higher" => Ok(Self::Maximize),
            _ => Err(Error::Usage(format!(
                "direction must be minimize or maximize, got {raw:?}"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Minimize => "minimize",
            Self::Maximize => "maximize",
        }
    }

    pub const fn comparator_phrase(self) -> &'static str {
        match self {
            Self::Minimize => "below",
            Self::Maximize => "above",
        }
    }

    pub fn is_better(self, candidate: f64, incumbent: f64) -> bool {
        self.is_better_with_floor(candidate, incumbent, 0.0, 0.0)
    }

    pub fn is_better_with_floor(
        self,
        candidate: f64,
        incumbent: f64,
        min_abs_delta: f64,
        min_rel_delta: f64,
    ) -> bool {
        if !candidate.is_finite() || !incumbent.is_finite() {
            return false;
        }
        let abs_floor = if min_abs_delta.is_finite() && min_abs_delta > 0.0 {
            min_abs_delta
        } else {
            0.0
        };
        let rel_floor = if min_rel_delta.is_finite() && min_rel_delta > 0.0 {
            min_rel_delta * incumbent.abs()
        } else {
            0.0
        };
        let threshold = MIN_ABSOLUTE_SCORE_DELTA.max(abs_floor).max(rel_floor);
        match self {
            Self::Minimize => candidate < incumbent - threshold,
            Self::Maximize => candidate > incumbent + threshold,
        }
    }
}

impl fmt::Display for Direction {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SwarmMode {
    /// Default asynchronous global-best pool (`--workers 1` is single-agent forgetting;
    /// `--workers N` shares verified `nanoclimb-eval` breakthroughs immediately to the seed registry).
    #[default]
    Greedy,
    /// K isolated independent single-agent lineages in one process (benchmark control).
    Isolated,
}

impl SwarmMode {
    /// Parses `"greedy"` or `"isolated"`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Usage`] when `raw` is not a recognized swarm mode.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "greedy" | "global" | "best-only" | "pool" => Ok(Self::Greedy),
            "isolated" | "independent" | "solo" | "baseline" => Ok(Self::Isolated),
            _ => Err(Error::Usage(format!(
                "swarm-mode must be greedy or isolated, got {raw:?}"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Greedy => "greedy",
            Self::Isolated => "isolated",
        }
    }
}

impl fmt::Display for SwarmMode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Aggression tier for numeric stretch targets diversified across parallel swarm workers.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum HintTier {
    /// Near-frontier structural step: modest enough to stay reachable near physical/mathematical
    /// ceilings while still requiring more than minor constant tweaking.
    Tight,
    /// Multi-mechanism architectural jump (~4–6% scale away from bounds).
    Medium,
    /// Radical paradigm-shift stretch target (~8–12% scale away from bounds).
    Bold,
}

impl HintTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tight => "tight",
            Self::Medium => "medium",
            Self::Bold => "bold",
        }
    }
}

impl fmt::Display for HintTier {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Selects stretch-target aggression for a leg.
///
/// When `parallel_portfolio` is `true` (`SwarmMode::Greedy` with `workers > 1`), parallel slots
/// fan out across [`HintTier::Medium`], [`HintTier::Bold`], and [`HintTier::Tight`] simultaneously
/// on the shared incumbent, stepping down toward [`HintTier::Tight`] as full waves stall.
/// On a single serial lineage (`workers == 1` or `SwarmMode::Isolated`), no sibling covers a
/// failed [`HintTier::Bold`] moonshot, so legs use [`HintTier::Medium`] while improving and step
/// down to [`HintTier::Tight`] on stalls.
pub const fn select_hint_tier(
    slot_idx: usize,
    leg_index: u32,
    consecutive_stalls: u32,
    parallel_portfolio: bool,
) -> HintTier {
    if consecutive_stalls >= 2 {
        return HintTier::Tight;
    }
    if !parallel_portfolio {
        return if consecutive_stalls == 0 {
            HintTier::Medium
        } else {
            HintTier::Tight
        };
    }
    let phase = (slot_idx.wrapping_add(leg_index.saturating_sub(1) as usize)) % 3;
    if consecutive_stalls == 1 {
        return match phase {
            1 => HintTier::Medium,
            _ => HintTier::Tight,
        };
    }
    match phase {
        0 => HintTier::Medium,
        1 => HintTier::Bold,
        _ => HintTier::Tight,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TargetChoice {
    Unhinted,
    Milestone(f64),
    DynamicStretch,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if requires taking &T"
)]
const fn is_zero_f64(value: &f64) -> bool {
    *value == 0.0
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Plan {
    pub goal: String,
    pub keep: Vec<String>,
    pub eval_command: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heldout_eval_command: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heldout_timeout_secs: Option<u64>,
    pub direction: Direction,
    pub unit: String,
    pub baseline_score: f64,
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub min_abs_delta: f64,
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub min_rel_delta: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_keep_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclude: Vec<String>,
    #[serde(default)]
    pub hint_first_leg: bool,
    /// Optional user-edited milestone overrides. Empty by default so each reset computes a fresh
    /// dynamic stretch target from the session score trajectory.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub targets: Vec<f64>,
    #[serde(default)]
    pub rationale: String,
    pub leg_budget_usd: NanoUsd,
    /// Optional total run budget stored in `plan.json`; editing this field live updates the
    /// active pool's budget ceiling at the next leg acquisition without draining or restarting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_budget_usd: Option<NanoUsd>,
    pub eval_timeout_secs: u64,
}

impl Plan {
    /// Checks structural invariants of this plan.
    ///
    /// # Errors
    ///
    /// Returns [`Error::PlanInvalid`] if `keep`, `eval_command`, `baseline_score`, budgets, or
    /// any explicit `targets` violate required invariants.
    pub fn validate(&self) -> Result<()> {
        if self.keep.is_empty() {
            return Err(Error::PlanInvalid(
                "keep must list at least one submission file".to_owned(),
            ));
        }
        let mut seen_keep = BTreeSet::new();
        for path in &self.keep {
            let norm = validate_keep_path(path)?;
            if !seen_keep.insert(norm) {
                return Err(Error::PlanInvalid(format!(
                    "duplicate submission file in keep: {path}"
                )));
            }
        }
        if self.eval_command.trim().is_empty() {
            return Err(Error::PlanInvalid(
                "eval_command must not be empty".to_owned(),
            ));
        }
        if let Some(ref heldout) = self.heldout_eval_command
            && heldout.trim().is_empty()
        {
            return Err(Error::PlanInvalid(
                "heldout_eval_command must not be empty when set".to_owned(),
            ));
        }
        if let Some(timeout) = self.heldout_timeout_secs
            && timeout == 0
        {
            return Err(Error::PlanInvalid(
                "heldout_timeout_secs must be at least 1 when set".to_owned(),
            ));
        }
        if !self.baseline_score.is_finite() {
            return Err(Error::PlanInvalid(
                "baseline_score must be finite".to_owned(),
            ));
        }
        if !self.min_abs_delta.is_finite() || self.min_abs_delta < 0.0 {
            return Err(Error::PlanInvalid(
                "min_abs_delta must be finite and >= 0".to_owned(),
            ));
        }
        if !self.min_rel_delta.is_finite() || self.min_rel_delta < 0.0 {
            return Err(Error::PlanInvalid(
                "min_rel_delta must be finite and >= 0".to_owned(),
            ));
        }
        if let Some(max_bytes) = self.max_keep_bytes
            && max_bytes == 0
        {
            return Err(Error::PlanInvalid(
                "max_keep_bytes must be at least 1 when set".to_owned(),
            ));
        }
        for pat in &self.exclude {
            if pat.trim().is_empty() {
                return Err(Error::PlanInvalid(
                    "exclude pattern must not be empty".to_owned(),
                ));
            }
        }
        if self.leg_budget_usd.is_zero() {
            return Err(Error::PlanInvalid(
                "leg_budget_usd must be greater than $0".to_owned(),
            ));
        }
        if let Some(total) = self.total_budget_usd
            && total.is_zero()
        {
            return Err(Error::PlanInvalid(
                "total_budget_usd must be greater than $0 when set".to_owned(),
            ));
        }
        if self.eval_timeout_secs == 0 {
            return Err(Error::PlanInvalid(
                "eval_timeout_secs must be at least 1".to_owned(),
            ));
        }
        self.validate_explicit_targets()
    }

    pub fn is_significant_improvement(&self, candidate: f64, incumbent: f64) -> bool {
        self.direction.is_better_with_floor(
            candidate,
            incumbent,
            self.min_abs_delta,
            self.min_rel_delta,
        )
    }

    pub const fn effective_heldout_timeout_secs(&self) -> u64 {
        match self.heldout_timeout_secs {
            Some(secs) => secs,
            None => self.eval_timeout_secs,
        }
    }

    fn validate_explicit_targets(&self) -> Result<()> {
        let mut previous = self.baseline_score;
        for &target in &self.targets {
            if !target.is_finite() {
                return Err(Error::PlanInvalid("target must be finite".to_owned()));
            }
            if !self.direction.is_better(target, previous) {
                return Err(Error::PlanInvalid(format!(
                    "targets must strictly {} from {previous}, got {target}",
                    self.direction
                )));
            }
            previous = target;
        }
        Ok(())
    }

    /// Selects the target policy for `leg_index` (`0` for the first leg) given `current_best`.
    ///
    /// # Panics
    ///
    /// Panics if `current_best` is not finite.
    pub fn select_target(&self, leg_index: u32, current_best: f64) -> TargetChoice {
        assert!(current_best.is_finite());
        if leg_index == 0 && !self.hint_first_leg {
            return TargetChoice::Unhinted;
        }
        if !self.targets.is_empty() {
            let mut anchor = self.baseline_score;
            for &rung in &self.targets {
                if self.direction.is_better(rung, current_best) {
                    let step = (rung - anchor).abs();
                    let remaining = (rung - current_best).abs();
                    if step <= MIN_ABSOLUTE_SCORE_DELTA
                        || remaining >= MIN_REMAINING_STEP_FRACTION * step
                    {
                        return TargetChoice::Milestone(rung);
                    }
                }
                anchor = rung;
            }
        }
        TargetChoice::DynamicStretch
    }
}

pub fn format_score(score: f64) -> String {
    if !score.is_finite() {
        return score.to_string();
    }
    let rounded = score.round();
    if (score - rounded).abs() < 1e-9 && rounded.abs() < 1e15 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "checked integer-valued f64 within i64 range"
        )]
        return format!("{}", rounded as i64);
    }
    let text = format!("{score:.6}");
    text.trim_end_matches('0').trim_end_matches('.').to_owned()
}
