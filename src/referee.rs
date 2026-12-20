use std::{fs, path::Path};

use serde::{Deserialize, Serialize};

use crate::{
    agent::{AgentTurnRequest, run_agent_turn},
    cost::{NanoUsd, StepDigest, sanitize_snippet},
    eval::{LoggedEvalEvent, read_eval_events},
    plan::{Direction, HintTier, Plan, format_score},
    workspace::{remove_tree_force, stage_isolated_agent_home},
};

pub const DEFAULT_BASE_PLATEAU_THRESHOLD: u8 = 80;
pub const DEFAULT_REFEREE_THINKING: &str = "medium";
pub const CONTEXT_CHECK_FRACTION_DIVISOR: u64 = 20; // +5% of model context window
pub const STALL_HEADROOM_FRACTION_DIVISOR: u64 = 10; // +10% context headroom per consecutive stall
pub const MAX_STALL_HEADROOM_STEPS: u32 = 4; // up to 40% of context window
pub const DEFAULT_REFEREE_WALL_INTERVAL_SECS: u64 = 720; // 12 minutes max wall-clock between checks
pub const MIN_CALLS_BEFORE_REFEREE: usize = 8;
const RECENT_STEPS_WINDOW: usize = 18;
const MAX_MILESTONES_SHOWN: usize = 12;
const MAX_EVALS_SHOWN: usize = 16;
const RECENT_EVALS_KEPT: usize = 8;
const MAX_EARLIER_BESTS: usize = 8;
const REFEREE_TIMEOUT_SECS: u64 = 120;
const HINT_TIMEOUT_SECS: u64 = 120;

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub struct RefereeCheckRecord {
    pub live_context_tokens: u64,
    pub tool_calls: u32,
    pub plateau_score: u8,
    pub threshold: u8,
    pub decision: String,
    pub reason: String,
    pub check_cost_usd: NanoUsd,
}

#[derive(Debug, Deserialize)]
struct RawRefereeJson {
    #[serde(default = "default_mid_score")]
    plateau_score: f64,
    #[serde(default)]
    decision: String,
    #[serde(default)]
    reason: String,
}

const fn default_mid_score() -> f64 {
    50.0
}

#[derive(Debug, Deserialize)]
struct RawStretchHintJson {
    target: f64,
    #[serde(default)]
    direction: String,
    #[serde(default)]
    hint: String,
}

/// Mechanical context-token floor before the first referee check fires after `consecutive_stalls`
/// failed resets (`0 -> 10% -> 20% -> 30% -> 40%` of the model's context window). Unlike inflating
/// the LLM's `0..100` score bar past its empirical ceiling (`~88`), token headroom is exact and
/// model-calibration-independent.
pub const fn min_context_tokens_before_referee(
    context_window_tokens: u64,
    consecutive_stalls: u32,
) -> u64 {
    let capped = if consecutive_stalls > MAX_STALL_HEADROOM_STEPS {
        MAX_STALL_HEADROOM_STEPS as u64
    } else {
        consecutive_stalls as u64
    };
    (context_window_tokens / STALL_HEADROOM_FRACTION_DIVISOR).saturating_mul(capped)
}

pub(crate) struct RefereeEvalParams<'a> {
    pub(crate) nc_bin: &'a Path,
    pub(crate) host_scratch_parent: &'a Path,
    pub(crate) eval_events_dir: &'a Path,
    pub(crate) plan: &'a Plan,
    pub(crate) starting_score: f64,
    pub(crate) model: Option<&'a str>,
    pub(crate) thinking: Option<&'a str>,
    pub(crate) extra_nc_args: &'a [String],
    pub(crate) steps: &'a [StepDigest],
    pub(crate) live_context_tokens: u64,
    pub(crate) elapsed_secs: f64,
    pub(crate) threshold: u8,
}

pub(crate) fn evaluate_two_gate_referee(
    params: &RefereeEvalParams<'_>,
) -> (RefereeCheckRecord, bool) {
    let eval_events = read_eval_events(params.eval_events_dir);
    let prompt = build_two_gate_referee_prompt(
        params.plan,
        params.starting_score,
        &eval_events,
        params.steps,
        params.elapsed_secs,
    );
    let temp_root = params.host_scratch_parent.join(format!(
        "referee-{}-{}",
        params.live_context_tokens,
        params.steps.len()
    ));
    let empty_work = temp_root.join("empty_work");
    let home_dir = temp_root.join("home");
    let _ = remove_tree_force(&temp_root);
    let _ = fs::create_dir_all(&empty_work);
    let isolated_home = stage_isolated_agent_home(&home_dir).ok();

    let stateless_args = strip_worker_tool_args(params.extra_nc_args);
    let mut turn_req = AgentTurnRequest {
        nc_bin: params.nc_bin,
        work_dir: &empty_work,
        isolated_home: isolated_home.as_ref(),
        worker_slot: None,
        prompt: &prompt,
        model: params.model,
        thinking: params.thinking.or(Some(DEFAULT_REFEREE_THINKING)),
        ephemeral: true,
        resume_session_id: None,
        extra_nc_args: &stateless_args,
        extra_path_dir: None,
        prior_cost: NanoUsd::ZERO,
        cost_cap: None,
        pool_budget: None,
        timeout_secs: REFEREE_TIMEOUT_SECS,
        event_log_path: None,
        referee_hook: None,
    };
    let turn = run_agent_turn(&mut turn_req);
    drop(remove_tree_force(&temp_root));

    let total_calls = u32::try_from(params.steps.len()).unwrap_or(u32::MAX);
    match turn {
        Ok(done) => {
            let cost = done.telemetry.cost();
            let parsed = extract_json_object::<RawRefereeJson>(done.telemetry.assistant_text());
            if let Some(raw) = parsed {
                let clamped = raw.plateau_score.round().clamp(0.0, 100.0);
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clamped to 0.0..=100.0"
                )]
                let score = clamped as u8;
                let is_reset = raw.decision.trim().eq_ignore_ascii_case("RESET");
                let decision = if is_reset {
                    "RESET".to_owned()
                } else {
                    "CONTINUE".to_owned()
                };
                let should_reset = is_reset && score >= params.threshold;
                let rec = RefereeCheckRecord {
                    live_context_tokens: params.live_context_tokens,
                    tool_calls: total_calls,
                    plateau_score: score,
                    threshold: params.threshold,
                    decision,
                    reason: sanitize_snippet(&raw.reason, 220),
                    check_cost_usd: cost,
                };
                (rec, should_reset)
            } else {
                (
                    RefereeCheckRecord {
                        live_context_tokens: params.live_context_tokens,
                        tool_calls: total_calls,
                        plateau_score: 50,
                        threshold: params.threshold,
                        decision: "CONTINUE".to_owned(),
                        reason: "referee response had no JSON payload; defaulting to CONTINUE"
                            .to_owned(),
                        check_cost_usd: cost,
                    },
                    false,
                )
            }
        }
        Err(err) => (
            RefereeCheckRecord {
                live_context_tokens: params.live_context_tokens,
                tool_calls: total_calls,
                plateau_score: 50,
                threshold: params.threshold,
                decision: "CONTINUE".to_owned(),
                reason: format!("referee call error ({err}); defaulting to CONTINUE"),
                check_cost_usd: NanoUsd::ZERO,
            },
            false,
        ),
    }
}

pub fn build_two_gate_referee_prompt(
    plan: &Plan,
    starting_score: f64,
    eval_events: &[LoggedEvalEvent],
    steps: &[StepDigest],
    elapsed_secs: f64,
) -> String {
    let total_calls = steps.len();
    let max_step_end = steps
        .iter()
        .map(|st| st.at_secs + st.duration_secs.unwrap_or(0.0))
        .fold(0.0_f64, f64::max);
    let max_eval_secs = eval_events
        .iter()
        .filter_map(|ev| ev.elapsed_secs)
        .fold(0.0_f64, f64::max);
    let effective_elapsed = elapsed_secs.max(max_step_end).max(max_eval_secs).max(0.0);

    let unit = if plan.unit.trim().is_empty() {
        String::new()
    } else {
        format!(" {}", plan.unit.trim())
    };
    let task_summary = format!(
        "{} (submission file(s): {}; metric direction: {}{unit}; baseline: {}).",
        plan.goal,
        plan.keep.join(", "),
        plan.direction.as_str(),
        format_score(plan.baseline_score),
    );

    let mut best_so_far = starting_score;
    let seed_entry = format!("inherited_seed={}", format_score(starting_score));
    let mut eval_items = Vec::with_capacity(eval_events.len());
    let mut any_improvement = false;
    let mut valid_count: usize = 0;
    let mut failed_count: usize = 0;
    let mut rejected_count: usize = 0;
    for (idx, ev) in eval_events.iter().enumerate() {
        let time_tag = ev.elapsed_secs.map_or_else(String::new, |secs| {
            format!("@{}", format_elapsed_minutes(secs))
        });
        if ev.failed {
            failed_count = failed_count.saturating_add(1);
            eval_items.push((format!("eval#{}{time_tag}:FAILED", idx + 1), false));
            continue;
        }
        if ev.heldout_passed == Some(false) {
            rejected_count = rejected_count.saturating_add(1);
            eval_items.push((
                format!(
                    "eval#{}{time_tag}:{} [REJECTED]",
                    idx + 1,
                    format_score(ev.score)
                ),
                false,
            ));
            continue;
        }
        valid_count = valid_count.saturating_add(1);
        let is_imp = plan.is_significant_improvement(ev.score, best_so_far);
        if is_imp {
            best_so_far = ev.score;
            any_improvement = true;
        }
        let tag = if is_imp { " [NEW BEST]" } else { "" };
        eval_items.push((
            format!("eval#{}{time_tag}:{}{tag}", idx + 1, format_score(ev.score)),
            is_imp,
        ));
    }
    let submissions_summary = summarize_eval_entries(&seed_entry, &eval_items);
    let attempts_summary = if eval_events.is_empty() {
        "0 submissions so far".to_owned()
    } else {
        let mut parts = vec![format!("{valid_count} valid")];
        if failed_count > 0 {
            parts.push(format!("{failed_count} failed"));
        }
        if rejected_count > 0 {
            parts.push(format!("{rejected_count} rejected"));
        }
        format!("{} ({})", eval_events.len(), parts.join(", "))
    };
    let best_score_str = format!("{}{unit}", format_score(best_so_far));
    let imp_status = if any_improvement {
        "improved over inherited seed in this session"
    } else {
        "no verified improvement over inherited seed yet"
    };

    let win_len = total_calls.min(RECENT_STEPS_WINDOW);
    let earlier_end = total_calls.saturating_sub(win_len);
    let earlier_milestones = summarize_earlier_milestones(&steps[..earlier_end]);
    let recent_window =
        format_recent_steps(&steps[earlier_end..], earlier_end + 1, effective_elapsed);
    let elapsed_str = format_elapsed_minutes(effective_elapsed);

    format!(
        "Decide whether this autonomous problem-solving session should CONTINUE or RESET \
         (restart with a clean context from its best verified solution).\n\n\
         Recommend `\"decision\": \"RESET\"` ONLY when BOTH are clearly true from the session history:\n\
         1. Beyond initial exploration: The agent has already completed full build-and-test work \
            beyond just an initial probe or its very first prototype, so it has had a fair chance \
            to explore and pivot.\n\
         2. Locked into local tuning: The agent is no longer writing or debugging new core \
            structural/algorithmic mechanisms, and is instead repeating parameter or seed sweeps, \
            background hill-climbing polls, tiny constant tweaks, or failed minor variants around \
            a frozen architecture.\n\n\
         Active new structural or feature code in the latest steps, an initial parameter fit for \
         a newly added feature, or steady incremental `[NEW BEST]` gains from new mechanisms all \
         count as genuine progress (`\"CONTINUE\"`) — evaluation speed and step sizes vary widely \
         across tasks, so do not reset merely because elapsed wall-clock time is long or recent \
         numeric gains are small. Because premature resets are much more damaging than continuing \
         a bit longer, choose `\"CONTINUE\"` whenever there is reasonable doubt.\n\n\
         Respond with ONLY valid JSON:\n\
         {{\"plateau_score\": <int 0..100, certainty that both conditions hold>, \
         \"decision\": \"CONTINUE\" | \"RESET\", \"reason\": \"<one concise sentence>\"}}\n\n\
         === TASK SUMMARY ===\n\
         {task_summary}\n\n\
         === SESSION PROGRESS SO FAR ===\n\
         Total tool calls executed in this session: {total_calls} (elapsed wall-clock: {elapsed_str})\n\
         Evaluations attempted: {attempts_summary}\n\
         Verified evaluations so far (chronological): {submissions_summary}\n\
         Best verified score so far: {best_score_str} ({imp_status})\n\n\
         === EARLIER SESSION CODE-EDIT MILESTONES (STEPS 1 .. {earlier_end}) ===\n\
         {earlier_milestones}\n\n\
         === RECENT ACTIVITY WINDOW (LAST {win_len} STEPS) ===\n\
         {recent_window}"
    )
}

fn summarize_eval_entries(seed_entry: &str, eval_items: &[(String, bool)]) -> String {
    let n = eval_items.len();
    if n <= MAX_EVALS_SHOWN {
        let mut out = Vec::with_capacity(n + 1);
        out.push(seed_entry.to_owned());
        out.extend(eval_items.iter().map(|(entry, _)| entry.clone()));
        return out.join(", ");
    }

    let recent_start = n - RECENT_EVALS_KEPT;
    let mut best_indices: Vec<usize> = eval_items[..recent_start]
        .iter()
        .enumerate()
        .filter_map(|(idx, (_, is_best))| is_best.then_some(idx))
        .collect();
    if best_indices.len() > MAX_EARLIER_BESTS {
        let last = best_indices.len() - 1;
        best_indices = (0..MAX_EARLIER_BESTS)
            .map(|j| {
                let pos = (j * last + (MAX_EARLIER_BESTS - 1) / 2) / (MAX_EARLIER_BESTS - 1);
                best_indices[pos]
            })
            .collect();
    }

    let mut kept_indices = best_indices;
    kept_indices.extend(recent_start..n);
    kept_indices.sort_unstable();
    kept_indices.dedup();

    let mut out = Vec::with_capacity(kept_indices.len() * 2 + 1);
    out.push(seed_entry.to_owned());
    let mut prev_idx: Option<usize> = None;
    for idx in kept_indices {
        let skipped = prev_idx.map_or(idx > 0, |prev| idx > prev + 1);
        if skipped {
            out.push("...".to_owned());
        }
        out.push(eval_items[idx].0.clone());
        prev_idx = Some(idx);
    }
    out.join(", ")
}

fn format_elapsed_minutes(secs: f64) -> String {
    format!("{:.1}m", secs.max(0.0) / 60.0)
}

fn format_step_duration(secs: f64) -> String {
    let clamped = secs.max(0.0);
    if clamped < 1.0 {
        "<1s".to_owned()
    } else if clamped < 120.0 {
        format!("{clamped:.1}s")
    } else {
        format!("{:.1}m", clamped / 60.0)
    }
}

fn summarize_earlier_milestones(earlier: &[StepDigest]) -> String {
    if earlier.is_empty() {
        return "(none — session just started)".to_owned();
    }
    let mut milestones = Vec::new();
    for (idx, step) in earlier.iter().enumerate() {
        if step.is_code_write {
            milestones.push(format!(
                "Step {} @{} ({}): {}",
                idx + 1,
                format_elapsed_minutes(step.at_secs),
                step.tool,
                sanitize_snippet(&step.command_summary, 120)
            ));
        }
    }
    if milestones.is_empty() {
        return format!("({} earlier exploration/read/test steps)", earlier.len());
    }
    if milestones.len() > MAX_MILESTONES_SHOWN {
        let last = milestones.len() - 1;
        let sampled: Vec<String> = (0..MAX_MILESTONES_SHOWN)
            .map(|i| {
                let pos = (i * last + (MAX_MILESTONES_SHOWN - 1) / 2) / (MAX_MILESTONES_SHOWN - 1);
                milestones[pos].clone()
            })
            .collect();
        return sampled.join("\n");
    }
    milestones.join("\n")
}

fn format_recent_steps(
    window: &[StepDigest],
    start_index: usize,
    session_elapsed_secs: f64,
) -> String {
    if window.is_empty() {
        return "(no steps yet)".to_owned();
    }
    let mut blocks = Vec::with_capacity(window.len());
    let last_offset = window.len() - 1;
    for (offset, step) in window.iter().enumerate() {
        let dur_tag = if let Some(dur) = step.duration_secs {
            format_step_duration(dur)
        } else if offset == last_offset && session_elapsed_secs > step.at_secs + 1.0 {
            format!(
                "running {}",
                format_step_duration(session_elapsed_secs - step.at_secs)
            )
        } else {
            "<1s".to_owned()
        };
        let mut lines = vec![format!(
            "[Step {} | @{}, {dur_tag}]",
            start_index + offset,
            format_elapsed_minutes(step.at_secs),
        )];
        if !step.note.is_empty() {
            lines.push(format!("Thought: {}", step.note));
        }
        lines.push(format!("{}: {}", step.tool, step.command_summary));
        if !step.output_summary.is_empty() {
            lines.push(format!("  -> Out: {}", step.output_summary));
        }
        blocks.push(lines.join("\n"));
    }
    blocks.join("\n\n")
}

pub(crate) struct StretchHintRequest<'a> {
    pub(crate) nc_bin: &'a Path,
    pub(crate) scratch_parent: &'a Path,
    pub(crate) plan: &'a Plan,
    pub(crate) session_scores: &'a [f64],
    pub(crate) current_best: f64,
    pub(crate) tier: HintTier,
    pub(crate) model: Option<&'a str>,
    pub(crate) thinking: Option<&'a str>,
    pub(crate) extra_nc_args: &'a [String],
    pub(crate) tag_id: u64,
}

/// Runs the stateless problem-generic stretch-hint prompt conditioned on `req.tier` so parallel
/// workers in a swarm pursue differently aggressive concrete numeric targets simultaneously.
pub(crate) fn generate_dynamic_stretch_target(req: &StretchHintRequest<'_>) -> (f64, NanoUsd) {
    let prompt =
        build_stretch_hint_prompt(req.plan, req.session_scores, req.current_best, req.tier);
    let temp_root = req
        .scratch_parent
        .join(format!("stretch-hint-{}", req.tag_id));
    let empty_work = temp_root.join("empty_work");
    let home_dir = temp_root.join("home");
    let _ = remove_tree_force(&temp_root);
    let _ = fs::create_dir_all(&empty_work);
    let isolated_home = stage_isolated_agent_home(&home_dir).ok();

    let stateless_args = strip_worker_tool_args(req.extra_nc_args);
    let mut turn_req = AgentTurnRequest {
        nc_bin: req.nc_bin,
        work_dir: &empty_work,
        isolated_home: isolated_home.as_ref(),
        worker_slot: None,
        prompt: &prompt,
        model: req.model,
        thinking: req.thinking.or(Some(DEFAULT_REFEREE_THINKING)),
        ephemeral: true,
        resume_session_id: None,
        extra_nc_args: &stateless_args,
        extra_path_dir: None,
        prior_cost: NanoUsd::ZERO,
        cost_cap: None,
        pool_budget: None,
        timeout_secs: HINT_TIMEOUT_SECS,
        event_log_path: None,
        referee_hook: None,
    };
    let turn = run_agent_turn(&mut turn_req);
    drop(remove_tree_force(&temp_root));

    if let Ok(done) = turn {
        let cost = done.telemetry.cost();
        if let Some(parsed) =
            extract_json_object::<RawStretchHintJson>(done.telemetry.assistant_text())
        {
            let _ = (&parsed.direction, &parsed.hint);
            if parsed.target.is_finite()
                && req
                    .plan
                    .direction
                    .is_better(parsed.target, req.current_best)
            {
                return (parsed.target, cost);
            }
        }
        return (
            fallback_stretch_target(req.plan.direction, req.current_best, req.tier),
            cost,
        );
    }
    (
        fallback_stretch_target(req.plan.direction, req.current_best, req.tier),
        NanoUsd::ZERO,
    )
}

pub(crate) fn build_stretch_hint_prompt(
    plan: &Plan,
    session_scores: &[f64],
    current_best: f64,
    tier: HintTier,
) -> String {
    let unit = if plan.unit.trim().is_empty() {
        String::new()
    } else {
        format!(" {}", plan.unit.trim())
    };
    let task_summary = format!(
        "{} (metric direction: {}{unit}; initial repository baseline: {}{unit}).",
        plan.goal,
        plan.direction.as_str(),
        format_score(plan.baseline_score),
    );
    let post_baseline_scores = match session_scores.first() {
        Some(&first) if (first - plan.baseline_score).abs() <= 1e-9 => &session_scores[1..],
        _ => session_scores,
    };
    let mut history_lines = Vec::with_capacity(post_baseline_scores.len() + 2);
    history_lines.push(format!(
        "Initial baseline: {}{unit}",
        format_score(plan.baseline_score)
    ));
    for (idx, &score) in post_baseline_scores.iter().enumerate() {
        history_lines.push(format!(
            "Session {} best verified score: {}{unit}",
            idx + 1,
            format_score(score)
        ));
    }
    if (post_baseline_scores.is_empty()
        || post_baseline_scores
            .last()
            .is_none_or(|&last| (last - current_best).abs() > 1e-9))
        && (current_best - plan.baseline_score).abs() > 1e-9
    {
        history_lines.push(format!(
            "Current best verified score: {}{unit}",
            format_score(current_best)
        ));
    }
    let score_history = history_lines.join("\n");
    let tier_guidance = match tier {
        HintTier::Tight => {
            "Aggression tier: TIGHT NEAR-FRONTIER STEP — pick a concrete, physically reachable \
             structural target modestly past the current solution (roughly a 1.5%–3% step or the \
             size of one clean structural mechanism, so it remains realistic even near hard \
             mathematical or hardware limits while still requiring more than trivial seed tuning)."
        }
        HintTier::Medium => {
            "Aggression tier: MEDIUM ARCHITECTURAL STRETCH — pick a solid multi-mechanism target \
             past the current solution (roughly a 4%–6% jump away from natural bounds) that \
             minor constant or seed sweeps on the current code cannot reach."
        }
        HintTier::Bold => {
            "Aggression tier: BOLD PARADIGM-SHIFT STRETCH — pick an aggressive, high-ambition \
             target (roughly an 8%–12% leap while strictly respecting natural mathematical/physical \
             bounds) that forces rethinking the core algorithm or data layout from scratch."
        }
    };

    format!(
        "You are setting a numeric stretch goal for one worker in a parallel optimization pool.\n\n\
         Task summary:\n\
         {task_summary}\n\n\
         Best verified score progression so far:\n\
         {score_history}\n\n\
         {tier_guidance}\n\n\
         Pick ONE concrete numeric stretch target for the next session that:\n\
         1. Respects the metric's optimization direction ({}) and any natural mathematical bounds implied by the task (e.g., 0, 100%, positivity), ignoring any huge initial jump from an unoptimized starter template.\n\
         2. Matches the requested aggression tier ({tier}) relative to the current solution ({}{unit}).\n\
         3. Gives NO algorithmic advice, bottleneck theories, or implementation ideas (so the fresh session starts completely unanchored to any specific approach).\n\n\
         Respond with ONLY a single valid JSON object (no markdown fences, no extra text):\n\
         {{\"target\": <number>, \"direction\": \"below\" | \"above\", \"hint\": \"<one short sentence>\"}}",
        plan.direction.as_str(),
        format_score(current_best),
    )
}

pub(crate) fn fallback_stretch_target(
    direction: Direction,
    current_best: f64,
    tier: HintTier,
) -> f64 {
    let frac = match tier {
        HintTier::Tight => 0.02,
        HintTier::Medium => 0.05,
        HintTier::Bold => 0.09,
    };
    let delta = (current_best.abs().max(1.0)) * frac;
    match direction {
        Direction::Minimize => {
            if current_best > 0.0 {
                (current_best * (1.0 - frac)).min(current_best - 1e-6)
            } else {
                current_best - delta
            }
        }
        Direction::Maximize => current_best + delta,
    }
}

pub(crate) fn strip_worker_tool_args(extra_nc_args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(extra_nc_args.len());
    let mut skip_next = false;
    for arg in extra_nc_args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if arg == "--direct-tools" {
            skip_next = true;
            continue;
        }
        if arg.starts_with("--direct-tools=") || arg == "--code-mode" {
            continue;
        }
        out.push(arg.clone());
    }
    out
}

pub(crate) fn extract_json_object<T: serde::de::DeserializeOwned>(text: &str) -> Option<T> {
    let bytes = text.as_bytes();
    let mut starts = Vec::new();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'{' {
            starts.push(idx);
        }
    }
    for &start in starts.iter().rev() {
        for (end, &b) in bytes.iter().enumerate().skip(start + 1).rev() {
            if b == b'}'
                && let Some(slice) = text.get(start..=end)
                && let Ok(parsed) = serde_json::from_str::<T>(slice)
            {
                return Some(parsed);
            }
        }
    }
    None
}
