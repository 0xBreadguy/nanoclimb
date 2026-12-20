use std::{
    collections::HashSet,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex},
    thread,
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

use crate::{
    agent::{
        AgentTurnRequest, LivePoolBudget, LiveRefereeState, PoolBudgetWatch, StopReason,
        run_agent_turn,
    },
    cost::NanoUsd,
    error::{Error, Result},
    eval::{
        EvalSemaphore, HostEvalPolicy, PoolEvalLogger, SavedScore, WorkerEvalServer,
        WorkerEvalSpec, acquire_leg_checkpoint_lock, evaluate_clean_with_gate, read_eval_events,
        verify_heldout_clean,
    },
    plan::{HintTier, Plan, SwarmMode, TargetChoice, format_score, select_hint_tier},
    referee::{
        DEFAULT_BASE_PLATEAU_THRESHOLD, RefereeCheckRecord, StretchHintRequest,
        generate_dynamic_stretch_target,
    },
    setup::load_plan,
    workspace::{
        IsolatedAgentHome, check_claude_oauth_preflight, copy_clean_tree, hash_keep_files,
        overlay_keep_files, remove_tree_force, stage_isolated_agent_home, write_json_atomic,
    },
};

const MIN_NEW_LEG_NANO: u64 = 3_500_000_000; // $3.50 cap on minimum remaining budget to spawn a new leg
const ABS_MIN_NEW_LEG_NANO: u64 = 250_000_000; // $0.25 floor for low-cost models (e.g. gpt-6-sol / luna)

const fn effective_min_new_leg_nano(per_leg_cap: NanoUsd) -> u64 {
    let fifth = per_leg_cap.nano() / 5;
    if fifth > MIN_NEW_LEG_NANO {
        MIN_NEW_LEG_NANO
    } else if fifth < ABS_MIN_NEW_LEG_NANO {
        ABS_MIN_NEW_LEG_NANO
    } else {
        fifth
    }
}
const MAX_SLOT_RETRY_STREAK: u32 = 10;
const SLOT_RETRY_BACKOFF_MS: [u64; 10] = [
    200, 600, 1_500, 3_000, 6_000, 10_000, 15_000, 15_000, 15_000, 15_000,
];
const DRAIN_EXIT_CODE: i32 = 75;
const WORKER_CONTINUATION_PROMPT: &str = "\
This optimization session is still active with budget remaining—do not wrap up or summarize yet. \
Continue working to improve the verified score further, and run `nanoclimb-eval` whenever you have \
a new candidate to test and checkpoint.";

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct LegRecord {
    pub leg: u32,
    pub island: u32,
    pub swarm_mode: SwarmMode,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint_tier: Option<HintTier>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_hint: Option<f64>,
    pub starting_score: f64,
    pub plateau_threshold: u8,
    pub consecutive_stalls_at_start: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leg_best_score: Option<f64>,
    pub island_best_after: f64,
    pub incumbent_after: f64,
    pub improved_island: bool,
    pub improved_incumbent: bool,
    pub turns: u32,
    pub spent_usd: NanoUsd,
    pub stop_reason: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub referee_checks: Vec<RefereeCheckRecord>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct IslandState {
    pub island: u32,
    pub best_score: f64,
    pub best_hash: u64,
    pub legs_completed: u32,
    pub consecutive_stalls: u32,
    pub spent_usd: NanoUsd,
    pub score_history: Vec<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RunState {
    pub incumbent_score: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incumbent_leg: Option<u32>,
    #[serde(default)]
    pub pool_consecutive_stalls: u32,
    pub total_spent_usd: NanoUsd,
    #[serde(default)]
    pub islands: Vec<IslandState>,
    pub completed_legs: Vec<LegRecord>,
}

impl RunState {
    pub const fn initial(baseline_score: f64, setup_cost: NanoUsd) -> Self {
        Self {
            incumbent_score: baseline_score,
            incumbent_leg: None,
            pool_consecutive_stalls: 0,
            total_spent_usd: setup_cost,
            islands: Vec::new(),
            completed_legs: Vec::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct RunOptions<'a> {
    pub(crate) workspace: &'a Path,
    pub(crate) state_dir: &'a Path,
    pub(crate) nc_bin: &'a Path,
    pub(crate) models: &'a [String],
    pub(crate) thinking: Option<&'a str>,
    pub(crate) referee_thinking: Option<&'a str>,
    pub(crate) extra_nc_args: &'a [String],
    pub(crate) workers: u32,
    pub(crate) eval_concurrency: usize,
    pub(crate) swarm_mode: SwarmMode,
    pub(crate) seed_dirs: &'a [PathBuf],
    pub(crate) max_legs: Option<u32>,
    pub(crate) leg_budget_override: Option<NanoUsd>,
    pub(crate) total_budget_cap: Option<NanoUsd>,
    pub(crate) base_plateau_threshold: u8,
    pub(crate) referee_enabled: bool,
    pub(crate) referee_wall_interval_secs: u64,
    pub(crate) context_window_override: Option<u64>,
    pub(crate) leg_timeout_secs: u64,
    pub(crate) apply_to_workspace: bool,
}

struct SharedPool {
    state: RunState,
    next_leg_number: u32,
    legs_launched: u32,
    inflight_workers: u32,
    global_best_hash: u64,
    active_legs: Vec<(u32, usize)>,
    checked_inflight_claims: HashSet<(u32, u64)>,
    verifying_inflight: u32,
}

struct LegAssignment {
    leg_number: u32,
    island_idx: usize,
    target_leg_index: u32,
    slot_wave_1based: u32,
    starting_score: f64,
    seed_dir: PathBuf,
    score_history_for_hint: Vec<f64>,
    consecutive_stalls: u32,
    plateau_threshold: u8,
    reserved_cap: NanoUsd,
}

struct StagedLeg<'a> {
    leg_number: u32,
    slot_idx: usize,
    island_id: u32,
    model: Option<&'a str>,
    hint_tier: Option<HintTier>,
    target: Option<f64>,
    consecutive_stalls: u32,
    plateau_threshold: u8,
    leg_cap: NanoUsd,
    leg_root: PathBuf,
    host_leg_dir: PathBuf,
    eval_checkpoint_dir: PathBuf,
    work_dir: PathBuf,
    bin_dir: PathBuf,
    isolated_home: IsolatedAgentHome,
    eval_server: Option<WorkerEvalServer>,
}

pub(crate) fn load_or_init_state(
    state_dir: &Path,
    baseline_score: f64,
    setup_cost: NanoUsd,
) -> Result<RunState> {
    let path = state_dir.join("state.json");
    if let Ok(bytes) = fs::read(&path) {
        return serde_json::from_slice(&bytes).map_err(|err| Error::json("parse state.json", err));
    }
    let state = RunState::initial(baseline_score, setup_cost);
    write_json_atomic(&path, &state)?;
    Ok(state)
}

pub(crate) fn run_research_loop(
    opts: &RunOptions<'_>,
    plan: &Plan,
    state: &mut RunState,
    err_out: &mut dyn Write,
) -> Result<()> {
    assert!(opts.workers >= 1);

    let preflight_models: Vec<Option<&str>> = if opts.models.is_empty() {
        vec![None]
    } else {
        opts.models.iter().map(|m| Some(m.as_str())).collect()
    };
    let mut warned_auth = false;
    for model in preflight_models {
        if let Some(warning) = check_claude_oauth_preflight(model, opts.leg_timeout_secs)?
            && !warned_auth
        {
            drop(writeln!(err_out, "nanoclimb: warning: {warning}"));
            warned_auth = true;
        }
    }

    let worker_count = usize::try_from(opts.workers).unwrap_or(1);
    let eval_semaphore = EvalSemaphore::new(opts.eval_concurrency);
    ensure_islands_initialized(
        opts,
        plan,
        state,
        worker_count,
        eval_semaphore.as_ref(),
        err_out,
    )?;

    let global_best_hash = hash_keep_files(&opts.state_dir.join("best"), &plan.keep).unwrap_or(0);
    let already_done = u32::try_from(state.completed_legs.len()).unwrap_or(0);
    let max_recorded = state
        .completed_legs
        .iter()
        .map(|rec| rec.leg)
        .max()
        .unwrap_or(0);
    let max_logged = max_numbered_entry(&opts.state_dir.join("logs"), "leg-", ".jsonl");
    let max_scratch = max_numbered_entry(&opts.state_dir.join("scratch"), "leg-", "");
    let initial_next_leg = already_done
        .max(max_recorded)
        .max(max_logged)
        .max(max_scratch)
        .saturating_add(1);
    let pool = Arc::new((
        Mutex::new(SharedPool {
            state: state.clone(),
            next_leg_number: initial_next_leg,
            legs_launched: 0,
            inflight_workers: 0,
            global_best_hash,
            active_legs: Vec::new(),
            checked_inflight_claims: HashSet::new(),
            verifying_inflight: 0,
        }),
        Condvar::new(),
    ));
    let live_budget = (opts.swarm_mode == SwarmMode::Greedy).then(|| {
        Arc::new(LivePoolBudget::new(
            opts.state_dir.to_path_buf(),
            worker_count,
            state.total_spent_usd,
            live_total_budget_cap(opts, plan),
        ))
    });
    let log_lock = Arc::new(Mutex::new(()));

    let mut worker_errors: Vec<Error> = Vec::new();
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for slot_idx in 0..worker_count {
            let pool_ref = Arc::clone(&pool);
            let budget_ref = live_budget.clone();
            let log_ref = Arc::clone(&log_lock);
            let eval_sem_ref = eval_semaphore.clone();
            handles.push(scope.spawn(move || {
                run_worker_slot(
                    slot_idx,
                    opts,
                    plan,
                    &pool_ref,
                    budget_ref.as_ref(),
                    eval_sem_ref.as_ref(),
                    &log_ref,
                )
            }));
        }
        for handle in handles {
            if let Ok(Err(err)) = handle.join() {
                worker_errors.push(err);
            }
        }
    });

    {
        let (lock, _) = &*pool;
        let guard = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *state = guard.state.clone();
    }
    write_json_atomic(&opts.state_dir.join("state.json"), state)?;

    if let Some(first_err) = worker_errors.into_iter().next() {
        return Err(first_err);
    }

    writeln!(
        err_out,
        "nanoclimb: finished (workers={}, mode={}) · best score = {}{} · total spend = {} across {} leg(s)",
        opts.workers,
        opts.swarm_mode,
        format_score(state.incumbent_score),
        unit_pad(&plan.unit),
        state.total_spent_usd.display_cents(),
        state.completed_legs.len()
    )
    .map_err(|err| Error::io("write final summary", Path::new("stderr"), err))
}

fn ensure_islands_initialized(
    opts: &RunOptions<'_>,
    plan: &Plan,
    state: &mut RunState,
    worker_count: usize,
    eval_semaphore: Option<&Arc<EvalSemaphore>>,
    err_out: &mut dyn Write,
) -> Result<()> {
    let base_dir = opts.state_dir.join("base");
    let global_best_dir = opts.state_dir.join("best");
    fs::create_dir_all(&global_best_dir)
        .map_err(|err| Error::io("create global best dir", &global_best_dir, err))?;

    let mut verified_seeds: Vec<(PathBuf, f64, u64)> = Vec::new();
    for (idx, seed_dir) in opts.seed_dirs.iter().enumerate() {
        let eval = evaluate_clean_with_gate(
            &base_dir,
            seed_dir,
            &plan.keep,
            &plan.eval_command,
            &opts.state_dir.join("scratch").join("seed-verify"),
            plan.eval_timeout_secs,
            plan.max_keep_bytes,
            eval_semaphore,
            None,
        )?;
        if let Some(ref heldout_cmd) = plan.heldout_eval_command {
            let ho = verify_heldout_clean(
                &base_dir,
                seed_dir,
                &plan.keep,
                heldout_cmd,
                &opts.state_dir.join("scratch").join("seed-heldout"),
                plan.effective_heldout_timeout_secs(),
                eval_semaphore,
                None,
            )?;
            if !ho.passed {
                return Err(Error::EvalFailed {
                    code: None,
                    detail: format!(
                        "external seed #{idx} ({}) failed --heldout-eval verification",
                        seed_dir.display()
                    ),
                });
            }
        }
        let h = hash_keep_files(seed_dir, &plan.keep).unwrap_or(0);
        writeln!(
            err_out,
            "nanoclimb: verified external seed #{idx} ({}) -> {}{}",
            seed_dir.display(),
            format_score(eval.score),
            unit_pad(&plan.unit)
        )
        .map_err(|err| Error::io("write seed verify notice", Path::new("stderr"), err))?;
        if plan.is_significant_improvement(eval.score, state.incumbent_score) {
            overlay_keep_files(seed_dir, &global_best_dir, &plan.keep)?;
            if opts.apply_to_workspace {
                overlay_keep_files(seed_dir, opts.workspace, &plan.keep)?;
            }
            state.incumbent_score = eval.score;
        }
        verified_seeds.push((seed_dir.clone(), eval.score, h));
    }

    while state.islands.len() < worker_count {
        let idx = state.islands.len();
        let island_id = u32::try_from(idx + 1).unwrap_or(u32::MAX);
        let island_best_dir = island_dir(opts.state_dir, island_id).join("best");
        fs::create_dir_all(&island_best_dir)
            .map_err(|err| Error::io("create island best dir", &island_best_dir, err))?;

        let (init_score, init_hash) = if verified_seeds.is_empty() {
            overlay_keep_files(&global_best_dir, &island_best_dir, &plan.keep)?;
            let h = hash_keep_files(&island_best_dir, &plan.keep).unwrap_or(0);
            (state.incumbent_score, h)
        } else {
            let (ref sdir, score, hash) = verified_seeds[idx % verified_seeds.len()];
            overlay_keep_files(sdir, &island_best_dir, &plan.keep)?;
            (score, hash)
        };

        state.islands.push(IslandState {
            island: island_id,
            best_score: init_score,
            best_hash: init_hash,
            legs_completed: 0,
            consecutive_stalls: 0,
            spent_usd: NanoUsd::ZERO,
            score_history: vec![init_score],
        });
    }
    write_json_atomic(&opts.state_dir.join("state.json"), state)
}

fn island_dir(state_dir: &Path, island_id: u32) -> PathBuf {
    state_dir
        .join("islands")
        .join(format!("island-{island_id:02}"))
}

fn max_numbered_entry(dir: &Path, prefix: &str, suffix: &str) -> u32 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name();
            let text = name.to_str()?;
            let inner = text.strip_prefix(prefix)?.strip_suffix(suffix)?;
            inner.parse::<u32>().ok()
        })
        .max()
        .unwrap_or(0)
}

/// Hot-reloads `total_budget_usd` from `.nanoclimb/plan.json` on each leg acquisition so a
/// running pool's budget can be bumped live via JSON edit without draining or parking sibling slots.
fn live_total_budget_cap(opts: &RunOptions<'_>, initial_plan: &Plan) -> Option<NanoUsd> {
    if let Ok(disk_plan) = load_plan(opts.state_dir)
        && disk_plan.total_budget_usd.is_some()
    {
        return disk_plan.total_budget_usd;
    }
    opts.total_budget_cap.or(initial_plan.total_budget_usd)
}

fn run_worker_slot(
    slot_idx: usize,
    opts: &RunOptions<'_>,
    plan: &Plan,
    pool: &Arc<(Mutex<SharedPool>, Condvar)>,
    live_budget: Option<&Arc<LivePoolBudget>>,
    eval_semaphore: Option<&Arc<EvalSemaphore>>,
    log_lock: &Arc<Mutex<()>>,
) -> Result<()> {
    let mut consecutive_failures = 0_u32;
    loop {
        let Some(assignment) = acquire_next_leg(
            slot_idx,
            opts,
            plan,
            pool,
            live_budget.map(Arc::as_ref),
            eval_semaphore,
            log_lock,
        )?
        else {
            return Ok(());
        };
        let leg_res = execute_assigned_leg(
            opts,
            plan,
            &assignment,
            live_budget,
            eval_semaphore,
            log_lock,
        );
        match complete_assigned_leg(
            opts,
            plan,
            pool,
            live_budget.map(Arc::as_ref),
            log_lock,
            &assignment,
            leg_res,
        ) {
            Ok(()) => {
                consecutive_failures = 0;
            }
            Err(err @ Error::AgentFailed { .. })
                if consecutive_failures < MAX_SLOT_RETRY_STREAK
                    && !err
                        .to_string()
                        .contains(&format!("exited with Some({DRAIN_EXIT_CODE})")) =>
            {
                let delay_ms = SLOT_RETRY_BACKOFF_MS
                    .get(usize::try_from(consecutive_failures).unwrap_or(0))
                    .copied()
                    .unwrap_or(1_500);
                consecutive_failures = consecutive_failures.saturating_add(1);
                {
                    let _lguard = log_lock
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let mut stderr = std::io::stderr();
                    drop(writeln!(
                        stderr,
                        "nanoclimb: warning: worker slot {:02} leg {:02} failed before making progress ({err}); retrying after {delay_ms}ms [{consecutive_failures}/{MAX_SLOT_RETRY_STREAK}]",
                        slot_idx + 1,
                        assignment.leg_number
                    ));
                }
                thread::sleep(Duration::from_millis(delay_ms));
            }
            Err(err) => return Err(err),
        }
    }
}

fn acquire_next_leg(
    slot_idx: usize,
    opts: &RunOptions<'_>,
    plan: &Plan,
    pool: &Arc<(Mutex<SharedPool>, Condvar)>,
    live_budget: Option<&LivePoolBudget>,
    eval_semaphore: Option<&Arc<EvalSemaphore>>,
    log_lock: &Arc<Mutex<()>>,
) -> Result<Option<LegAssignment>> {
    let (lock, cvar) = &**pool;
    let mut guard = lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let per_leg_cap = opts.leg_budget_override.unwrap_or(plan.leg_budget_usd);
    let worker_count_u64 = u64::from(opts.workers.max(1));

    loop {
        if let Some(max_legs) = opts.max_legs
            && guard.legs_launched >= max_legs
        {
            return Ok(None);
        }

        let active_total_cap = live_total_budget_cap(opts, plan);
        if let Some(lb) = live_budget {
            lb.set_cap(active_total_cap);
        }
        let min_leg_nano = effective_min_new_leg_nano(per_leg_cap);
        let budget_decision = match (opts.swarm_mode, active_total_cap) {
            (_, None) => BudgetGrant::Grant(per_leg_cap),
            (SwarmMode::Isolated, Some(total_cap)) => {
                let slot_cap = NanoUsd::from_nano(total_cap.nano() / worker_count_u64);
                let slot_spent = guard.state.islands[slot_idx].spent_usd;
                let left = slot_cap.saturating_sub(slot_spent);
                if left.nano() < min_leg_nano {
                    BudgetGrant::Exhausted
                } else {
                    BudgetGrant::Grant(per_leg_cap.min(left))
                }
            }
            (SwarmMode::Greedy, Some(total_cap)) => {
                let live_inflight = live_budget.map_or(0, |lb| lb.sum_inflight_except(slot_idx));
                let live_spent = guard
                    .state
                    .total_spent_usd
                    .nano()
                    .saturating_add(live_inflight);
                let live_unspent = total_cap.nano().saturating_sub(live_spent);
                if live_unspent < min_leg_nano {
                    BudgetGrant::Exhausted
                } else {
                    // Estimate each active sibling's expected leg spend from the pool's empirical
                    // rolling mean (or a Wave-1 starter share capped at `per_leg_cap / 3` and
                    // `total_cap / workers`) rather than locking the full `$45` outer safety ceiling,
                    // while `LivePoolBudget` enforces `total_cap` in real time across active workers.
                    let expected_leg_nano = if guard.state.completed_legs.is_empty() {
                        (per_leg_cap.nano() / 3)
                            .min(total_cap.nano() / worker_count_u64)
                            .max(min_leg_nano)
                    } else {
                        let n_done = u64::try_from(guard.state.completed_legs.len())
                            .unwrap_or(1)
                            .max(1);
                        let sum_done = guard
                            .state
                            .completed_legs
                            .iter()
                            .map(|rec| rec.spent_usd.nano())
                            .fold(0_u64, u64::saturating_add);
                        (sum_done / n_done).clamp(min_leg_nano, per_leg_cap.nano())
                    };
                    let expected_reserved = guard
                        .active_legs
                        .iter()
                        .filter(|&&(_, active_slot)| active_slot != slot_idx)
                        .map(|&(_, active_slot)| {
                            live_budget
                                .map_or(0, |lb| lb.slot_inflight(active_slot))
                                .max(expected_leg_nano)
                        })
                        .fold(0_u64, u64::saturating_add);
                    let unreserved = total_cap
                        .nano()
                        .saturating_sub(guard.state.total_spent_usd.nano())
                        .saturating_sub(expected_reserved);
                    let min_grant_nano = if guard.inflight_workers > 0 {
                        (expected_leg_nano / 2).max(min_leg_nano)
                    } else {
                        min_leg_nano
                    };
                    if unreserved >= min_grant_nano {
                        BudgetGrant::Grant(per_leg_cap.min(NanoUsd::from_nano(live_unspent)))
                    } else if guard.inflight_workers > 0 {
                        BudgetGrant::WaitForInflight
                    } else {
                        BudgetGrant::Exhausted
                    }
                }
            }
        };

        let reserved_cap = match budget_decision {
            BudgetGrant::Exhausted => return Ok(None),
            BudgetGrant::WaitForInflight => {
                guard = cvar
                    .wait(guard)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                continue;
            }
            BudgetGrant::Grant(cap) => cap,
        };

        if opts.swarm_mode == SwarmMode::Greedy {
            if guard.verifying_inflight > 0 {
                guard = cvar
                    .wait(guard)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                continue;
            }
            let candidates =
                collect_unchecked_inflight_breakthroughs(slot_idx, opts, plan, &mut guard);
            if !candidates.is_empty() {
                guard.verifying_inflight = guard.verifying_inflight.saturating_add(1);
                drop(guard);
                let verify_res = verify_and_promote_inflight_candidates(
                    slot_idx,
                    opts,
                    plan,
                    pool,
                    eval_semaphore,
                    log_lock,
                    candidates,
                );
                guard = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.verifying_inflight = guard.verifying_inflight.saturating_sub(1);
                cvar.notify_all();
                verify_res?;
                continue;
            }
        }

        let leg_number = guard.next_leg_number;
        guard.next_leg_number = guard.next_leg_number.saturating_add(1);
        guard.legs_launched = guard.legs_launched.saturating_add(1);
        guard.inflight_workers = guard.inflight_workers.saturating_add(1);
        guard.active_legs.push((leg_number, slot_idx));

        let assignment = build_slot_assignment(slot_idx, leg_number, reserved_cap, opts, &guard);
        return Ok(Some(assignment));
    }
}

struct InflightCandidate {
    inflight_leg: u32,
    owner_slot: usize,
    stage_dir: PathBuf,
}

fn collect_unchecked_inflight_breakthroughs(
    requester_slot: usize,
    opts: &RunOptions<'_>,
    plan: &Plan,
    pool: &mut SharedPool,
) -> Vec<InflightCandidate> {
    let mut staged = Vec::new();
    let active_snapshot = pool.active_legs.clone();
    for (inflight_leg, owner_slot) in active_snapshot {
        let cp_root = leg_checkpoint_root(opts.state_dir, inflight_leg);
        let _cp_lock = acquire_leg_checkpoint_lock(&cp_root);
        let Some(claimed_score) = read_leg_checkpoint_score(&cp_root) else {
            continue;
        };
        if !plan.is_significant_improvement(claimed_score, pool.state.incumbent_score) {
            continue;
        }
        let claim_key = (inflight_leg, claimed_score.to_bits());
        if pool.checked_inflight_claims.contains(&claim_key) {
            continue;
        }
        let checkpoint_dir = cp_root.join("best_candidate");
        if !checkpoint_dir.is_dir() {
            continue;
        }
        let stage_dir = opts.state_dir.join("scratch").join(format!(
            "live-promote-stage-{inflight_leg:04}-slot{requester_slot}"
        ));
        drop(remove_tree_force(&stage_dir));
        if fs::create_dir_all(&stage_dir).is_err()
            || overlay_keep_files(&checkpoint_dir, &stage_dir, &plan.keep).is_err()
        {
            drop(remove_tree_force(&stage_dir));
            continue;
        }
        pool.checked_inflight_claims.insert(claim_key);
        staged.push(InflightCandidate {
            inflight_leg,
            owner_slot,
            stage_dir,
        });
    }
    staged
}

fn verify_and_promote_inflight_candidates(
    requester_slot: usize,
    opts: &RunOptions<'_>,
    plan: &Plan,
    pool: &Arc<(Mutex<SharedPool>, Condvar)>,
    eval_semaphore: Option<&Arc<EvalSemaphore>>,
    log_lock: &Arc<Mutex<()>>,
    candidates: Vec<InflightCandidate>,
) -> Result<()> {
    let base_dir = opts.state_dir.join("base");
    let (lock, _) = &**pool;
    for cand in candidates {
        let verify_scratch = opts.state_dir.join("scratch").join(format!(
            "live-promote-verify-{:04}-slot{requester_slot}",
            cand.inflight_leg
        ));
        let eval_res = evaluate_clean_with_gate(
            &base_dir,
            &cand.stage_dir,
            &plan.keep,
            &plan.eval_command,
            &verify_scratch,
            plan.eval_timeout_secs,
            plan.max_keep_bytes,
            eval_semaphore,
            None,
        );
        drop(remove_tree_force(&verify_scratch));
        let Ok(verified) = eval_res else {
            drop(remove_tree_force(&cand.stage_dir));
            continue;
        };

        let beats_now = {
            let guard = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            plan.is_significant_improvement(verified.score, guard.state.incumbent_score)
        };
        if !beats_now {
            drop(remove_tree_force(&cand.stage_dir));
            continue;
        }
        if let Some(ref heldout_cmd) = plan.heldout_eval_command {
            let heldout_scratch = opts.state_dir.join("scratch").join(format!(
                "live-promote-heldout-{:04}-slot{requester_slot}",
                cand.inflight_leg
            ));
            let ho_res = verify_heldout_clean(
                &base_dir,
                &cand.stage_dir,
                &plan.keep,
                heldout_cmd,
                &heldout_scratch,
                plan.effective_heldout_timeout_secs(),
                eval_semaphore,
                None,
            );
            drop(remove_tree_force(&heldout_scratch));
            if !ho_res.is_ok_and(|ho| ho.passed) {
                drop(remove_tree_force(&cand.stage_dir));
                continue;
            }
        }

        let mut promoted_score = None;
        {
            let mut guard = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if plan.is_significant_improvement(verified.score, guard.state.incumbent_score) {
                let winner_hash = hash_keep_files(&cand.stage_dir, &plan.keep).unwrap_or(0);
                if let Err(err) = promote_new_incumbent(opts, plan, &cand.stage_dir) {
                    drop(remove_tree_force(&cand.stage_dir));
                    return Err(err);
                }
                guard.state.incumbent_score = verified.score;
                guard.state.incumbent_leg = Some(cand.inflight_leg);
                guard.global_best_hash = winner_hash;
                guard.state.pool_consecutive_stalls = 0;
                if let Some(owner_isl) = guard.state.islands.get_mut(cand.owner_slot) {
                    owner_isl.best_score = verified.score;
                    owner_isl.best_hash = winner_hash;
                }
                if let Err(err) =
                    write_json_atomic(&opts.state_dir.join("state.json"), &guard.state)
                {
                    drop(remove_tree_force(&cand.stage_dir));
                    return Err(err);
                }
                promoted_score = Some(verified.score);
            }
        }
        drop(remove_tree_force(&cand.stage_dir));

        if let Some(new_best) = promoted_score {
            let _lguard = log_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut stderr = std::io::stderr();
            let unit = unit_pad(&plan.unit);
            drop(writeln!(
                stderr,
                "nanoclimb: live seed promotion from in-flight leg {:02} (island {:02}) -> NEW GLOBAL BEST {}{unit}",
                cand.inflight_leg,
                cand.owner_slot + 1,
                format_score(new_best),
            ));
        }
    }
    Ok(())
}

enum BudgetGrant {
    Grant(NanoUsd),
    WaitForInflight,
    Exhausted,
}

fn build_slot_assignment(
    slot_idx: usize,
    leg_number: u32,
    reserved_cap: NanoUsd,
    opts: &RunOptions<'_>,
    pool: &SharedPool,
) -> LegAssignment {
    let global_best_dir = opts.state_dir.join("best");
    let global_score = pool.state.incumbent_score;
    let island_id = pool.state.islands[slot_idx].island;
    let isl_best_dir = island_dir(opts.state_dir, island_id).join("best");
    let threshold = if opts.referee_enabled {
        opts.base_plateau_threshold
    } else {
        101
    };

    match opts.swarm_mode {
        SwarmMode::Greedy => {
            let slot_legs_done = pool.state.islands[slot_idx].legs_completed;
            let target_leg_idx = if slot_legs_done == 0
                && pool.state.completed_legs.is_empty()
                && pool.state.incumbent_leg.is_none()
                && opts.seed_dirs.is_empty()
            {
                0
            } else {
                u32::try_from(pool.state.completed_legs.len())
                    .unwrap_or(1)
                    .max(1)
            };
            let mut global_hist = Vec::new();
            for rec in &pool.state.completed_legs {
                let is_dup = global_hist
                    .last()
                    .is_some_and(|&prev: &f64| (prev - rec.incumbent_after).abs() <= 1e-9);
                if !is_dup {
                    global_hist.push(rec.incumbent_after);
                }
            }
            if global_hist
                .last()
                .is_none_or(|&prev: &f64| (prev - global_score).abs() > 1e-9)
            {
                global_hist.push(global_score);
            }
            let wave_stalls = pool.state.pool_consecutive_stalls / opts.workers.max(1);
            LegAssignment {
                leg_number,
                island_idx: slot_idx,
                target_leg_index: target_leg_idx,
                slot_wave_1based: slot_legs_done.saturating_add(1),
                starting_score: global_score,
                seed_dir: global_best_dir,
                score_history_for_hint: global_hist,
                consecutive_stalls: wave_stalls,
                plateau_threshold: threshold,
                reserved_cap,
            }
        }
        SwarmMode::Isolated => {
            let isl = &pool.state.islands[slot_idx];
            LegAssignment {
                leg_number,
                island_idx: slot_idx,
                target_leg_index: isl.legs_completed,
                slot_wave_1based: isl.legs_completed.saturating_add(1),
                starting_score: isl.best_score,
                seed_dir: isl_best_dir,
                score_history_for_hint: dedup_consecutive_scores(&isl.score_history),
                consecutive_stalls: isl.consecutive_stalls,
                plateau_threshold: threshold,
                reserved_cap,
            }
        }
    }
}

fn dedup_consecutive_scores(scores: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(scores.len());
    for &sc in scores {
        if out
            .last()
            .is_none_or(|&prev: &f64| (prev - sc).abs() > 1e-9)
        {
            out.push(sc);
        }
    }
    out
}

struct ExecutedLeg {
    hint_tier: Option<HintTier>,
    target_hint: Option<f64>,
    model_label: String,
    turns: u32,
    total_leg_spent: NanoUsd,
    stop_reason: String,
    referee_checks: Vec<RefereeCheckRecord>,
    verified_best: Option<(f64, PathBuf, u64)>,
    observed_best_score: Option<f64>,
}

fn execute_assigned_leg(
    opts: &RunOptions<'_>,
    plan: &Plan,
    assignment: &LegAssignment,
    live_budget: Option<&Arc<LivePoolBudget>>,
    eval_semaphore: Option<&Arc<EvalSemaphore>>,
    log_lock: &Arc<Mutex<()>>,
) -> Result<ExecutedLeg> {
    let chosen_model = choose_leg_model(opts.models, assignment.leg_number.saturating_sub(1));
    let scratch_parent = opts.state_dir.join("scratch");
    let seed_hash = hash_keep_files(&assignment.seed_dir, &plan.keep).ok();

    let (hint_tier, target_hint, hint_cost) =
        match plan.select_target(assignment.target_leg_index, assignment.starting_score) {
            TargetChoice::Unhinted => (None, None, NanoUsd::ZERO),
            TargetChoice::Milestone(rung) => (None, Some(rung), NanoUsd::ZERO),
            TargetChoice::DynamicStretch => {
                let parallel_portfolio = opts.swarm_mode == SwarmMode::Greedy && opts.workers > 1;
                let tier = select_hint_tier(
                    assignment.island_idx,
                    assignment.slot_wave_1based,
                    assignment.consecutive_stalls,
                    parallel_portfolio,
                );
                let (tgt, cost) = generate_dynamic_stretch_target(&StretchHintRequest {
                    nc_bin: opts.nc_bin,
                    scratch_parent: &scratch_parent,
                    plan,
                    session_scores: &assignment.score_history_for_hint,
                    current_best: assignment.starting_score,
                    tier,
                    model: chosen_model,
                    thinking: opts.referee_thinking,
                    extra_nc_args: opts.extra_nc_args,
                    tag_id: u64::from(assignment.leg_number),
                });
                (Some(tier), Some(tgt), cost)
            }
        };

    if let Some(lb) = live_budget {
        lb.set_slot_inflight(assignment.island_idx, hint_cost.nano());
        let pool_cap = lb.cap_nano();
        if pool_cap < u64::MAX && lb.total_live_nano() >= pool_cap {
            return Ok(ExecutedLeg {
                hint_tier,
                target_hint,
                model_label: chosen_model.unwrap_or("default").to_owned(),
                turns: 0,
                total_leg_spent: hint_cost,
                stop_reason: "budget_reached".to_owned(),
                referee_checks: Vec::new(),
                verified_best: None,
                observed_best_score: None,
            });
        }
    }
    let worker_cap = assignment.reserved_cap.saturating_sub(hint_cost);
    if worker_cap.is_zero() {
        return Ok(ExecutedLeg {
            hint_tier,
            target_hint,
            model_label: chosen_model.unwrap_or("default").to_owned(),
            turns: 0,
            total_leg_spent: hint_cost,
            stop_reason: "budget_reached".to_owned(),
            referee_checks: Vec::new(),
            verified_best: None,
            observed_best_score: None,
        });
    }
    let island_id = u32::try_from(assignment.island_idx + 1).unwrap_or(u32::MAX);
    let pool_logger = PoolEvalLogger {
        path: opts.state_dir.join("eval_events.jsonl"),
        write_lock: Arc::clone(log_lock),
        leg: assignment.leg_number,
        island: island_id,
        slot_idx: assignment.island_idx,
        live_budget: live_budget.cloned(),
    };
    let mut staged = stage_clean_leg(
        opts.state_dir,
        plan,
        assignment,
        chosen_model,
        (hint_tier, target_hint),
        worker_cap,
        pool_logger,
        eval_semaphore.cloned(),
    )?;

    log_leg_start(opts, plan, assignment, &staged, log_lock);

    let exec_res = execute_single_leg_turn(
        opts,
        plan,
        &staged,
        assignment.starting_score,
        hint_cost,
        live_budget.map(Arc::as_ref),
        log_lock,
    );
    drop(staged.eval_server.take());
    let observed_best_score = read_eval_events(&staged.eval_checkpoint_dir)
        .into_iter()
        .filter(|ev| !ev.failed && ev.heldout_passed != Some(false))
        .map(|ev| ev.score)
        .fold(None, |acc: Option<f64>, sc| match acc {
            Some(prev) if !plan.direction.is_better(sc, prev) => Some(prev),
            _ => Some(sc),
        });
    let verified_best = harvest_leg_candidates(
        opts.state_dir,
        plan,
        &staged.eval_checkpoint_dir,
        &staged.leg_root,
        seed_hash,
        assignment.leg_number,
        eval_semaphore,
    );
    drop(remove_tree_force(&staged.leg_root));

    let (worker_and_ref_spent, stop_reason, referee_checks, turns) = match exec_res {
        Ok(ok) => ok,
        Err(err) => {
            if let Some((_, ref dir, _)) = verified_best {
                drop(remove_tree_force(dir));
            }
            drop(remove_tree_force(&staged.host_leg_dir));
            return Err(err);
        }
    };

    Ok(ExecutedLeg {
        hint_tier,
        target_hint,
        model_label: chosen_model.unwrap_or("default").to_owned(),
        turns,
        total_leg_spent: hint_cost.saturating_add(worker_and_ref_spent),
        stop_reason,
        referee_checks,
        verified_best,
        observed_best_score,
    })
}

fn log_leg_start(
    opts: &RunOptions<'_>,
    plan: &Plan,
    assignment: &LegAssignment,
    staged: &StagedLeg<'_>,
    log_lock: &Arc<Mutex<()>>,
) {
    let _guard = log_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let unit = unit_pad(&plan.unit);
    let hint_label = match (staged.hint_tier, staged.target) {
        (Some(tier), Some(val)) => format!(
            "target[{tier}] {} {}{unit}",
            plan.direction.comparator_phrase(),
            format_score(val)
        ),
        (None, Some(val)) => format!(
            "target {} {}{unit}",
            plan.direction.comparator_phrase(),
            format_score(val)
        ),
        (_, None) => "unhinted".to_owned(),
    };
    let ref_note = if opts.referee_enabled {
        if staged.consecutive_stalls > 0 {
            format!(
                " · ref_bar={} (+{} stall headroom)",
                staged.plateau_threshold, staged.consecutive_stalls
            )
        } else {
            format!(" · ref_bar={}", staged.plateau_threshold)
        }
    } else {
        String::new()
    };
    let mut stderr = std::io::stderr();
    drop(writeln!(
        stderr,
        "nanoclimb: leg {:02} (island {:02}) start · seed = {}{unit} · {hint_label}{ref_note} · cap = {}",
        assignment.leg_number,
        assignment.island_idx + 1,
        format_score(assignment.starting_score),
        staged.leg_cap.display_cents(),
    ));
}

struct NotifyOnDrop<'a>(&'a Condvar);

impl Drop for NotifyOnDrop<'_> {
    fn drop(&mut self) {
        self.0.notify_all();
    }
}

fn complete_assigned_leg(
    opts: &RunOptions<'_>,
    plan: &Plan,
    pool: &Arc<(Mutex<SharedPool>, Condvar)>,
    live_budget: Option<&LivePoolBudget>,
    log_lock: &Arc<Mutex<()>>,
    assignment: &LegAssignment,
    leg_res: Result<ExecutedLeg>,
) -> Result<()> {
    let (lock, cvar) = &**pool;
    let notify_guard = NotifyOnDrop(cvar);
    let mut guard = lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .active_legs
        .retain(|&(lnum, _)| lnum != assignment.leg_number);
    guard
        .checked_inflight_claims
        .retain(|&(lnum, _)| lnum != assignment.leg_number);
    guard.inflight_workers = guard.inflight_workers.saturating_sub(1);

    let host_cp_dir = leg_checkpoint_root(opts.state_dir, assignment.leg_number);
    let executed = match leg_res {
        Ok(done) => done,
        Err(err) => {
            if let Some(lb) = live_budget {
                lb.clear_slot(assignment.island_idx);
            }
            guard.legs_launched = guard.legs_launched.saturating_sub(1);
            drop(guard);
            drop(remove_tree_force(&host_cp_dir));
            return Err(err);
        }
    };

    guard.state.total_spent_usd = guard
        .state
        .total_spent_usd
        .saturating_add(executed.total_leg_spent);
    if let Some(lb) = live_budget {
        lb.commit_slot(assignment.island_idx, guard.state.total_spent_usd);
    }

    let slot_idx = assignment.island_idx;
    let island_id = guard.state.islands[slot_idx].island;
    guard.state.islands[slot_idx].spent_usd = guard.state.islands[slot_idx]
        .spent_usd
        .saturating_add(executed.total_leg_spent);
    guard.state.islands[slot_idx].legs_completed = guard.state.islands[slot_idx]
        .legs_completed
        .saturating_add(1);

    let mut improved_island = false;
    let mut improved_global = false;
    let mut newly_improved_global = false;
    let leg_best_score = executed
        .verified_best
        .as_ref()
        .map(|(s, _, _)| *s)
        .or(executed.observed_best_score);

    if let Some((score, ref winner_dir, winner_hash)) = executed.verified_best {
        let beat_starting_seed = plan.is_significant_improvement(score, assignment.starting_score);
        let island_prev = guard.state.islands[slot_idx].best_score;
        let already_credited_island = (score - island_prev).abs() <= 1e-9
            && winner_hash == guard.state.islands[slot_idx].best_hash
            && beat_starting_seed;
        let island_eligible = match opts.swarm_mode {
            SwarmMode::Greedy => beat_starting_seed,
            SwarmMode::Isolated => true,
        };
        if (island_eligible && plan.is_significant_improvement(score, island_prev))
            || already_credited_island
        {
            let isl_best_dir = island_dir(opts.state_dir, island_id).join("best");
            overlay_keep_files(winner_dir, &isl_best_dir, &plan.keep)?;
            guard.state.islands[slot_idx].best_score = score;
            guard.state.islands[slot_idx].best_hash = winner_hash;
            improved_island = true;
        }
        let already_credited_global = guard.state.incumbent_leg == Some(assignment.leg_number)
            && (score - guard.state.incumbent_score).abs() <= 1e-9;
        if plan.is_significant_improvement(score, guard.state.incumbent_score) {
            promote_new_incumbent(opts, plan, winner_dir)?;
            guard.state.incumbent_score = score;
            guard.state.incumbent_leg = Some(assignment.leg_number);
            guard.global_best_hash = winner_hash;
            newly_improved_global = true;
            improved_global = true;
            if opts.swarm_mode == SwarmMode::Greedy {
                guard.state.islands[slot_idx].best_score = score;
                guard.state.islands[slot_idx].best_hash = winner_hash;
                improved_island = true;
            }
        } else if already_credited_global {
            improved_global = true;
            if opts.swarm_mode == SwarmMode::Greedy {
                improved_island = true;
            }
        }
        drop(remove_tree_force(winner_dir));
    }

    if improved_island {
        guard.state.islands[slot_idx].consecutive_stalls = 0;
    } else {
        guard.state.islands[slot_idx].consecutive_stalls = guard.state.islands[slot_idx]
            .consecutive_stalls
            .saturating_add(1);
    }
    let island_best_after = if opts.swarm_mode == SwarmMode::Greedy {
        guard.state.incumbent_score
    } else {
        guard.state.islands[slot_idx].best_score
    };
    guard.state.islands[slot_idx]
        .score_history
        .push(island_best_after);

    if newly_improved_global {
        guard.state.pool_consecutive_stalls = 0;
    } else if !improved_global
        && !plan
            .direction
            .is_better(guard.state.incumbent_score, assignment.starting_score)
    {
        guard.state.pool_consecutive_stalls = guard.state.pool_consecutive_stalls.saturating_add(1);
    }

    let record = LegRecord {
        leg: assignment.leg_number,
        island: island_id,
        swarm_mode: opts.swarm_mode,
        model: executed.model_label,
        hint_tier: executed.hint_tier,
        target_hint: executed.target_hint,
        starting_score: assignment.starting_score,
        plateau_threshold: assignment.plateau_threshold,
        consecutive_stalls_at_start: assignment.consecutive_stalls,
        leg_best_score,
        island_best_after,
        incumbent_after: guard.state.incumbent_score,
        improved_island,
        improved_incumbent: improved_global,
        turns: executed.turns,
        spent_usd: executed.total_leg_spent,
        stop_reason: executed.stop_reason,
        referee_checks: executed.referee_checks,
    };

    guard.state.completed_legs.push(record.clone());
    write_json_atomic(&opts.state_dir.join("state.json"), &guard.state)?;
    append_history_record(opts.state_dir, &record)?;
    let incumbent_now = guard.state.incumbent_score;
    drop(guard);
    drop(remove_tree_force(&host_cp_dir));
    drop(notify_guard);

    let _lguard = log_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    log_leg_done(plan, &record, incumbent_now);
    Ok(())
}

fn append_history_record(state_dir: &Path, record: &LegRecord) -> Result<()> {
    let history_path = state_dir.join("history.jsonl");
    let mut line = serde_json::to_vec(record).map_err(|err| Error::json("encode history", err))?;
    line.push(b'\n');
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&history_path)
        .map_err(|err| Error::io("append history.jsonl", &history_path, err))?;
    file.write_all(&line)
        .map_err(|err| Error::io("write history.jsonl", &history_path, err))
}

fn log_leg_done(plan: &Plan, record: &LegRecord, incumbent_now: f64) {
    let unit = unit_pad(&plan.unit);
    let verdict = match (
        record.leg_best_score,
        record.improved_incumbent,
        record.improved_island,
    ) {
        (Some(score), true, _) => format!("NEW GLOBAL BEST {}{unit}", format_score(score)),
        (Some(score), false, true) => format!(
            "NEW ISLAND BEST {}{unit} (global stays {})",
            format_score(score),
            format_score(incumbent_now)
        ),
        (Some(score), false, false) => format!(
            "leg best {}{unit} (island stays {}, global {})",
            format_score(score),
            format_score(record.island_best_after),
            format_score(incumbent_now)
        ),
        (None, _, _) => format!(
            "no valid submission (global stays {})",
            format_score(incumbent_now)
        ),
    };
    let mut stderr = std::io::stderr();
    drop(writeln!(
        stderr,
        "nanoclimb: leg {:02} (island {:02}) done ({}, {}, {} ref check(s)) · {} · wiped",
        record.leg,
        record.island,
        record.stop_reason,
        record.spent_usd.display_cents(),
        record.referee_checks.len(),
        verdict
    ));
}

fn choose_leg_model(models: &[String], leg_index: u32) -> Option<&str> {
    if models.is_empty() {
        return None;
    }
    let idx = usize::try_from(leg_index).unwrap_or(0) % models.len();
    models.get(idx).map(String::as_str)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal leg staging helper with explicit host eval semaphore"
)]
fn stage_clean_leg<'a>(
    state_dir: &Path,
    plan: &Plan,
    assignment: &LegAssignment,
    model: Option<&'a str>,
    hint: (Option<HintTier>, Option<f64>),
    leg_cap: NanoUsd,
    pool_logger: PoolEvalLogger,
    eval_semaphore: Option<Arc<EvalSemaphore>>,
) -> Result<StagedLeg<'a>> {
    let (hint_tier, target) = hint;
    let base_dir = state_dir.join("base");
    let leg_root = state_dir
        .join("scratch")
        .join(format!("leg-{:04}", assignment.leg_number));
    let host_leg_dir = state_dir
        .join("scratch")
        .join(format!("host-leg-{:04}", assignment.leg_number));
    remove_tree_force(&leg_root)?;
    remove_tree_force(&host_leg_dir)?;
    fs::create_dir_all(&host_leg_dir)
        .map_err(|err| Error::io("create host-only leg dir", &host_leg_dir, err))?;

    if let Some(warning) = check_claude_oauth_preflight(model, plan.eval_timeout_secs.max(1_800))? {
        drop(writeln!(std::io::stderr(), "nanoclimb: warning: {warning}"));
    }
    let work_dir = leg_root.join("work");
    let home_root = leg_root.join("agent_home");
    copy_clean_tree(&base_dir, &work_dir, None)?;
    overlay_keep_files(&assignment.seed_dir, &work_dir, &plan.keep)?;
    let isolated_home = stage_isolated_agent_home(&home_root)?;

    let spec = WorkerEvalSpec {
        keep: plan.keep.clone(),
        eval_command: plan.eval_command.clone(),
        direction: plan.direction,
        unit: plan.unit.clone(),
        timeout_secs: plan.eval_timeout_secs,
        started_unix_ms: 0,
        starting_score: Some(assignment.starting_score),
    };
    let policy = HostEvalPolicy {
        heldout_eval_command: plan.heldout_eval_command.clone(),
        heldout_timeout_secs: plan.effective_heldout_timeout_secs(),
        min_abs_delta: plan.min_abs_delta,
        min_rel_delta: plan.min_rel_delta,
        max_keep_bytes: plan.max_keep_bytes,
        eval_semaphore,
    };

    let island_id = pool_logger.island;
    let (server, bin_dir) = WorkerEvalServer::start(
        base_dir,
        &leg_root,
        host_leg_dir.clone(),
        spec,
        policy,
        Some(pool_logger),
    )?;
    let eval_server = Some(server);
    let eval_checkpoint_dir = host_leg_dir.clone();

    Ok(StagedLeg {
        leg_number: assignment.leg_number,
        slot_idx: assignment.island_idx,
        island_id,
        model,
        hint_tier,
        target,
        consecutive_stalls: assignment.consecutive_stalls,
        plateau_threshold: assignment.plateau_threshold,
        leg_cap,
        leg_root,
        host_leg_dir,
        eval_checkpoint_dir,
        work_dir,
        bin_dir,
        isolated_home,
        eval_server,
    })
}

fn execute_single_leg_turn(
    opts: &RunOptions<'_>,
    plan: &Plan,
    ctx: &StagedLeg<'_>,
    starting_score: f64,
    hint_cost: NanoUsd,
    live_budget: Option<&LivePoolBudget>,
    log_lock: &Arc<Mutex<()>>,
) -> Result<(NanoUsd, String, Vec<RefereeCheckRecord>, u32)> {
    let log_path = opts
        .state_dir
        .join("logs")
        .join(format!("leg-{:04}.jsonl", ctx.leg_number));
    let leg_started = Instant::now();

    let mut ref_state = LiveRefereeState {
        leg_number: ctx.leg_number,
        island_id: ctx.island_id,
        log_lock: Some(log_lock.as_ref()),
        nc_bin: opts.nc_bin,
        host_leg_dir: &ctx.host_leg_dir,
        eval_events_dir: &ctx.eval_checkpoint_dir,
        plan,
        starting_score,
        model: ctx.model,
        thinking: opts.referee_thinking,
        extra_nc_args: opts.extra_nc_args,
        context_window_override: opts.context_window_override,
        consecutive_stalls: ctx.consecutive_stalls,
        wall_interval_secs: opts.referee_wall_interval_secs,
        threshold: ctx.plateau_threshold,
        leg_started,
        turn_time_offset_secs: 0.0,
        prior_steps: Vec::new(),
        last_observed_model: None,
        peak_ctx: 0,
        last_check_ctx: 0,
        last_check_steps: 0,
        last_check_time: leg_started,
        checks: Vec::new(),
        referee_spent: NanoUsd::ZERO,
    };

    let initial_prompt = build_worker_prompt(plan, starting_score, ctx.target);
    let pool_watch = live_budget.map(|budget| PoolBudgetWatch {
        budget,
        slot_idx: ctx.slot_idx,
        base_leg_cost: hint_cost,
    });
    let min_continue_nano = ABS_MIN_NEW_LEG_NANO.min(ctx.leg_cap.nano() / 4);

    let mut cumulative_worker_spent = NanoUsd::ZERO;
    let mut cumulative_telemetry_elapsed = 0.0_f64;
    let mut session_id: Option<String> = None;
    let mut turns_executed: u32 = 0;

    let stop_reason = loop {
        let elapsed_wall = leg_started.elapsed().as_secs();
        if elapsed_wall >= opts.leg_timeout_secs {
            break "timeout";
        }
        let remaining_timeout_secs = opts.leg_timeout_secs.saturating_sub(elapsed_wall).max(1);
        ref_state.turn_time_offset_secs = leg_started
            .elapsed()
            .as_secs_f64()
            .max(cumulative_telemetry_elapsed);

        let is_resumed_turn = turns_executed > 0;
        let turn_prompt = if is_resumed_turn {
            WORKER_CONTINUATION_PROMPT
        } else {
            initial_prompt.as_str()
        };
        let resume_arg = if is_resumed_turn {
            session_id.as_deref()
        } else {
            None
        };
        let hook_opt = opts.referee_enabled.then_some(&mut ref_state);
        let mut req = AgentTurnRequest {
            nc_bin: opts.nc_bin,
            work_dir: &ctx.work_dir,
            isolated_home: Some(&ctx.isolated_home),
            worker_slot: Some(ctx.slot_idx),
            prompt: turn_prompt,
            model: ctx.model,
            thinking: opts.thinking,
            ephemeral: false,
            resume_session_id: resume_arg,
            extra_nc_args: opts.extra_nc_args,
            extra_path_dir: Some(&ctx.bin_dir),
            prior_cost: cumulative_worker_spent,
            cost_cap: Some(ctx.leg_cap),
            pool_budget: pool_watch,
            timeout_secs: remaining_timeout_secs,
            event_log_path: Some(&log_path),
            referee_hook: hook_opt,
        };
        let outcome = run_agent_turn(&mut req)?;
        if !is_resumed_turn
            && outcome.stop_reason == StopReason::Completed
            && outcome.exit_code.is_some_and(|code| code != 0)
            && outcome.telemetry.model_calls() == 0
            && outcome.telemetry.tool_calls() == 0
        {
            if looks_like_auth_error(outcome.telemetry.run_error(), &outcome.stderr_tail) {
                return Err(Error::Auth(outcome.stderr_tail.trim().to_owned()));
            }
            return Err(Error::AgentFailed {
                phase: "worker",
                detail: format!(
                    "nanocode exec exited with {:?}: {}",
                    outcome.exit_code, outcome.stderr_tail
                ),
            });
        }

        turns_executed = turns_executed.saturating_add(1);
        cumulative_worker_spent = cumulative_worker_spent.saturating_add(outcome.telemetry.cost());
        if session_id.is_none()
            && let Some(sid) = outcome.telemetry.session_id().filter(|s| !s.is_empty())
        {
            session_id = Some(sid.to_owned());
        }
        if ref_state.last_observed_model.is_none()
            && let Some(obs) = outcome.telemetry.observed_model()
        {
            ref_state.last_observed_model = Some(obs.to_owned());
        }
        let base_offset = ref_state.turn_time_offset_secs;
        for step in outcome.telemetry.steps() {
            let mut shifted = step.clone();
            shifted.at_secs += base_offset;
            ref_state.prior_steps.push(shifted);
        }
        cumulative_telemetry_elapsed = base_offset + outcome.telemetry.elapsed_secs();

        let mut total_spent = cumulative_worker_spent.saturating_add(ref_state.referee_spent);
        if let Some(lb) = live_budget {
            lb.set_slot_inflight(ctx.slot_idx, hint_cost.saturating_add(total_spent).nano());
        }

        if outcome.stop_reason == StopReason::PlateauReset {
            break "plateau_reset";
        }
        if outcome.stop_reason == StopReason::BudgetReached
            || total_spent >= ctx.leg_cap
            || live_budget.is_some_and(LivePoolBudget::refresh_and_exceeded)
        {
            break "budget_reached";
        }
        if outcome.stop_reason == StopReason::TimedOut
            || leg_started.elapsed().as_secs() >= opts.leg_timeout_secs
        {
            break "timeout";
        }
        if outcome.exit_code == Some(DRAIN_EXIT_CODE) {
            break "completed";
        }
        if outcome.telemetry.terminal_status() == Some("failed")
            || outcome.telemetry.run_error().is_some()
            || outcome.exit_code.is_some_and(|code| code != 0)
        {
            if looks_like_auth_error(outcome.telemetry.run_error(), &outcome.stderr_tail) {
                let detail = outcome
                    .telemetry
                    .run_error()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(&outcome.stderr_tail)
                    .trim()
                    .to_owned();
                return Err(Error::Auth(detail));
            }
            break "turn_error_reset";
        }

        if !opts.referee_enabled || session_id.is_none() {
            break "completed";
        }
        if !is_resumed_turn
            && outcome.telemetry.model_calls() == 0
            && outcome.telemetry.tool_calls() == 0
        {
            break "completed";
        }
        if is_resumed_turn && outcome.telemetry.tool_calls() == 0 {
            break "completed";
        }
        if ctx.leg_cap.saturating_sub(total_spent).nano() <= min_continue_nano {
            break "completed";
        }

        let should_reset = ref_state.evaluate_turn_boundary_reset(
            outcome.telemetry.live_context_tokens(),
            cumulative_telemetry_elapsed,
        );
        total_spent = cumulative_worker_spent.saturating_add(ref_state.referee_spent);
        if let Some(lb) = live_budget {
            lb.set_slot_inflight(ctx.slot_idx, hint_cost.saturating_add(total_spent).nano());
        }
        if should_reset {
            break "plateau_reset";
        }
        if total_spent >= ctx.leg_cap
            || live_budget.is_some_and(LivePoolBudget::refresh_and_exceeded)
        {
            break "budget_reached";
        }

        log_leg_resume(
            ctx,
            turns_executed,
            ref_state.prior_steps.len(),
            total_spent,
            log_lock,
        );
    };

    let total_spent = cumulative_worker_spent.saturating_add(ref_state.referee_spent);
    Ok((
        total_spent,
        stop_reason.to_owned(),
        ref_state.checks,
        turns_executed.max(1),
    ))
}

fn log_leg_resume(
    ctx: &StagedLeg<'_>,
    turns_executed: u32,
    total_steps: usize,
    spent_so_far: NanoUsd,
    log_lock: &Arc<Mutex<()>>,
) {
    let _guard = log_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut stderr = std::io::stderr();
    drop(writeln!(
        stderr,
        "nanoclimb: leg {:02} (island {:02}) turn {} ended early ({} steps, {}/{}) -> resuming session",
        ctx.leg_number,
        ctx.island_id,
        turns_executed,
        total_steps,
        spent_so_far.display_cents(),
        ctx.leg_cap.display_cents(),
    ));
}

fn leg_checkpoint_root(state_dir: &Path, leg_number: u32) -> PathBuf {
    state_dir
        .join("scratch")
        .join(format!("host-leg-{leg_number:04}"))
}

fn read_leg_checkpoint_score(checkpoint_root: &Path) -> Option<f64> {
    let bytes = fs::read(checkpoint_root.join("best_score.json")).ok()?;
    serde_json::from_slice::<SavedScore>(&bytes)
        .ok()
        .map(|saved| saved.score)
}

fn harvest_leg_candidates(
    state_dir: &Path,
    plan: &Plan,
    eval_checkpoint_dir: &Path,
    leg_root: &Path,
    seed_hash: Option<u64>,
    leg_number: u32,
    eval_semaphore: Option<&Arc<EvalSemaphore>>,
) -> Option<(f64, PathBuf, u64)> {
    let base_dir = state_dir.join("base");
    let verify_scratch = state_dir
        .join("scratch")
        .join(format!("host-verify-{leg_number:04}"));
    let mut sources = Vec::new();
    let checkpoint_dir = eval_checkpoint_dir.join("best_candidate");
    if checkpoint_dir.is_dir() {
        sources.push(checkpoint_dir);
    }
    let work_dir = leg_root.join("work");
    if work_dir.is_dir() {
        let work_hash = hash_keep_files(&work_dir, &plan.keep).ok();
        let same_as_seed = seed_hash.is_some() && work_hash == seed_hash;
        let same_as_checkpoint = sources
            .first()
            .is_some_and(|first| hash_keep_files(first, &plan.keep).ok() == work_hash);
        if !same_as_seed && !same_as_checkpoint {
            sources.push(work_dir);
        }
    }
    let mut best: Option<(f64, PathBuf, u64)> = None;
    for (idx, candidate_dir) in sources.iter().enumerate() {
        let Ok(eval) = evaluate_clean_with_gate(
            &base_dir,
            candidate_dir,
            &plan.keep,
            &plan.eval_command,
            &verify_scratch,
            plan.eval_timeout_secs,
            plan.max_keep_bytes,
            eval_semaphore,
            None,
        ) else {
            continue;
        };
        let take = best
            .as_ref()
            .is_none_or(|(prev, _, _)| plan.is_significant_improvement(eval.score, *prev));
        if take {
            if let Some(ref heldout_cmd) = plan.heldout_eval_command {
                let ho = verify_heldout_clean(
                    &base_dir,
                    candidate_dir,
                    &plan.keep,
                    heldout_cmd,
                    &verify_scratch,
                    plan.effective_heldout_timeout_secs(),
                    eval_semaphore,
                    None,
                );
                if !ho.is_ok_and(|res| res.passed) {
                    continue;
                }
            }
            let staged = state_dir
                .join("scratch")
                .join(format!("verified-winner-{leg_number:04}-{idx}"));
            drop(remove_tree_force(&staged));
            if fs::create_dir_all(&staged).is_ok()
                && overlay_keep_files(candidate_dir, &staged, &plan.keep).is_ok()
            {
                let h = hash_keep_files(&staged, &plan.keep).unwrap_or(0);
                if let Some((_, old_dir, _)) = best.replace((eval.score, staged, h)) {
                    drop(remove_tree_force(&old_dir));
                }
            }
        }
    }
    drop(remove_tree_force(&verify_scratch));
    best
}

fn looks_like_auth_error(run_error: Option<&str>, stderr_tail: &str) -> bool {
    let combined =
        format!("{}\n{}", run_error.unwrap_or_default(), stderr_tail).to_ascii_lowercase();
    combined.contains("oauth token has expired")
        || combined.contains("token expired")
        || combined.contains("authentication_error")
        || combined.contains("invalid_grant")
        || (combined.contains("401") && combined.contains("unauthorized"))
}

fn promote_new_incumbent(opts: &RunOptions<'_>, plan: &Plan, winner_dir: &Path) -> Result<()> {
    let best_dir = opts.state_dir.join("best");
    fs::create_dir_all(&best_dir)
        .map_err(|err| Error::io("create best snapshot dir", &best_dir, err))?;
    overlay_keep_files(winner_dir, &best_dir, &plan.keep)?;
    if opts.apply_to_workspace {
        overlay_keep_files(winner_dir, opts.workspace, &plan.keep)?;
    }
    Ok(())
}

fn build_worker_prompt(plan: &Plan, starting_score: f64, target: Option<f64>) -> String {
    let files = plan.keep.join(", ");
    let unit = unit_pad(&plan.unit);
    let start_str = format_score(starting_score);
    let target_block = match target {
        Some(goal_score) => {
            let goal_str = format_score(goal_score);
            format!(
                "Stretch target: push for a valid solution scoring {} {goal_str}{unit} \
                 (every verified improvement over {start_str}{unit} is automatically saved by \
                 `nanoclimb-eval`, and keep optimizing even further past {goal_str} if you beat it).",
                plan.direction.comparator_phrase(),
            )
        }
        None => format!(
            "Objective: {} the valid score as far as possible{unit}, \
             and keep iterating until this session ends.",
            plan.direction.as_str(),
        ),
    };

    format!(
        "Task: {}\n\n\
         Submission file(s): `{files}` (current verified score: {start_str}{unit}).\n\n\
         {target_block}\n\n\
         Rules:\n\
         - Run `nanoclimb-eval` (or `nanoclimb-eval path/to/candidate`) in your shell at any time to validate \
           correctness in a clean checkout, measure your official score, and automatically \
           checkpoint any new session best. Run `nanoclimb-eval` early to confirm your baseline and \
           immediately whenever any candidate improves your score—this session can reset at any \
           moment, and un-evaluated scratch files are discarded.\n\
         - Every candidate evaluated must be completely self-contained and must not import or \
           rely on temporary helper files.\n\
         - Feel free to build fast diagnostics, explore structural tradeoffs, or completely \
           rethink the architecture and data layout from scratch—do not wrap up early after a \
           modest improvement.",
        plan.goal,
    )
}

pub(crate) fn unit_pad(unit: &str) -> String {
    if unit.trim().is_empty() {
        String::new()
    } else {
        format!(" {}", unit.trim())
    }
}

pub(crate) const fn default_base_threshold() -> u8 {
    DEFAULT_BASE_PLATEAU_THRESHOLD
}
