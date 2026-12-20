use std::{
    fs::OpenOptions,
    io::{BufRead as _, BufReader, Read as _, Write as _},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, RecvTimeoutError},
    },
    thread,
    time::{Duration, Instant},
};

use crate::{
    cost::{NanoUsd, StepDigest, TurnTelemetry, default_context_window_tokens},
    error::{Error, Result},
    eval::{ChildGroupGuard, configure_process_group, tail_chars, terminate_process_group},
    plan::Plan,
    referee::{
        CONTEXT_CHECK_FRACTION_DIVISOR, MIN_CALLS_BEFORE_REFEREE, RefereeCheckRecord,
        RefereeEvalParams, evaluate_two_gate_referee, min_context_tokens_before_referee,
    },
    setup::load_plan,
    workspace::IsolatedAgentHome,
};

const STDOUT_CHANNEL_CAPACITY: usize = 16_384;
const POLL_TIMEOUT_MS: u64 = 50;
const TERMINAL_EXIT_WAIT_MS: u64 = 250;
const TERMINAL_EXIT_POLL_MS: u64 = 25;
const STDERR_DRAIN_WAIT_MS: u64 = 20;
const STDERR_TAIL_MAX: usize = 1_000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum StopReason {
    Completed,
    BudgetReached,
    PlateauReset,
    TimedOut,
}

pub(crate) struct LiveRefereeState<'a> {
    pub(crate) leg_number: u32,
    pub(crate) island_id: u32,
    pub(crate) log_lock: Option<&'a Mutex<()>>,
    pub(crate) nc_bin: &'a Path,
    /// Host-only directory strictly outside `leg_root` so referee state and verdicts never exist
    /// inside the worker's sandbox bind mount.
    pub(crate) host_leg_dir: &'a Path,
    pub(crate) eval_events_dir: &'a Path,
    pub(crate) plan: &'a Plan,
    pub(crate) starting_score: f64,
    pub(crate) model: Option<&'a str>,
    pub(crate) thinking: Option<&'a str>,
    pub(crate) extra_nc_args: &'a [String],
    pub(crate) context_window_override: Option<u64>,
    pub(crate) consecutive_stalls: u32,
    pub(crate) wall_interval_secs: u64,
    pub(crate) threshold: u8,
    pub(crate) leg_started: Instant,
    pub(crate) turn_time_offset_secs: f64,
    pub(crate) prior_steps: Vec<StepDigest>,
    pub(crate) last_observed_model: Option<String>,
    pub(crate) peak_ctx: u64,
    pub(crate) last_check_ctx: u64,
    pub(crate) last_check_steps: usize,
    pub(crate) last_check_time: Instant,
    pub(crate) checks: Vec<RefereeCheckRecord>,
    pub(crate) referee_spent: NanoUsd,
}

pub(crate) struct LivePoolBudget {
    state_dir: PathBuf,
    committed_nano: AtomicU64,
    slot_inflight_nano: Vec<AtomicU64>,
    cap_nano: AtomicU64,
}

impl LivePoolBudget {
    pub(crate) fn new(
        state_dir: PathBuf,
        worker_count: usize,
        initial_committed: NanoUsd,
        initial_cap: Option<NanoUsd>,
    ) -> Self {
        let mut slot_inflight_nano = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            slot_inflight_nano.push(AtomicU64::new(0));
        }
        Self {
            state_dir,
            committed_nano: AtomicU64::new(initial_committed.nano()),
            slot_inflight_nano,
            cap_nano: AtomicU64::new(initial_cap.map_or(u64::MAX, NanoUsd::nano)),
        }
    }

    pub(crate) fn set_cap(&self, cap: Option<NanoUsd>) {
        self.cap_nano
            .store(cap.map_or(u64::MAX, NanoUsd::nano), Ordering::Release);
    }

    pub(crate) fn cap_nano(&self) -> u64 {
        self.cap_nano.load(Ordering::Acquire)
    }

    pub(crate) fn committed_nano(&self) -> u64 {
        self.committed_nano.load(Ordering::Acquire)
    }

    pub(crate) fn set_slot_inflight(&self, slot_idx: usize, nano: u64) {
        if let Some(cell) = self.slot_inflight_nano.get(slot_idx) {
            cell.store(nano, Ordering::Release);
        }
    }

    pub(crate) fn slot_inflight(&self, slot_idx: usize) -> u64 {
        self.slot_inflight_nano
            .get(slot_idx)
            .map_or(0, |cell| cell.load(Ordering::Acquire))
    }

    pub(crate) fn sum_inflight_except(&self, skip_slot: usize) -> u64 {
        self.slot_inflight_nano
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx != skip_slot)
            .map(|(_, cell)| cell.load(Ordering::Acquire))
            .fold(0_u64, u64::saturating_add)
    }

    pub(crate) fn total_live_nano(&self) -> u64 {
        let inflight = self
            .slot_inflight_nano
            .iter()
            .map(|cell| cell.load(Ordering::Acquire))
            .fold(0_u64, u64::saturating_add);
        self.committed_nano
            .load(Ordering::Acquire)
            .saturating_add(inflight)
    }

    pub(crate) fn clear_slot(&self, slot_idx: usize) {
        self.set_slot_inflight(slot_idx, 0);
    }

    pub(crate) fn commit_slot(&self, slot_idx: usize, new_total_committed: NanoUsd) {
        self.set_slot_inflight(slot_idx, 0);
        self.committed_nano
            .store(new_total_committed.nano(), Ordering::Release);
    }

    pub(crate) fn refresh_and_exceeded(&self) -> bool {
        let mut pool_cap = self.cap_nano.load(Ordering::Acquire);
        if pool_cap < u64::MAX && self.total_live_nano() >= pool_cap {
            if let Ok(disk_plan) = load_plan(&self.state_dir)
                && let Some(disk_cap) = disk_plan.total_budget_usd
            {
                pool_cap = disk_cap.nano();
                self.cap_nano.store(pool_cap, Ordering::Release);
            }
            return self.total_live_nano() >= pool_cap;
        }
        false
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PoolBudgetWatch<'a> {
    pub(crate) budget: &'a LivePoolBudget,
    pub(crate) slot_idx: usize,
    pub(crate) base_leg_cost: NanoUsd,
}

pub(crate) struct AgentTurnRequest<'a, 'h, 'r> {
    pub(crate) nc_bin: &'a Path,
    pub(crate) work_dir: &'a Path,
    pub(crate) isolated_home: Option<&'a IsolatedAgentHome>,
    pub(crate) worker_slot: Option<usize>,
    pub(crate) prompt: &'a str,
    pub(crate) model: Option<&'a str>,
    pub(crate) thinking: Option<&'a str>,
    pub(crate) ephemeral: bool,
    pub(crate) resume_session_id: Option<&'a str>,
    pub(crate) extra_nc_args: &'a [String],
    pub(crate) extra_path_dir: Option<&'a Path>,
    pub(crate) prior_cost: NanoUsd,
    pub(crate) cost_cap: Option<NanoUsd>,
    pub(crate) pool_budget: Option<PoolBudgetWatch<'a>>,
    pub(crate) timeout_secs: u64,
    pub(crate) event_log_path: Option<&'a Path>,
    pub(crate) referee_hook: Option<&'h mut LiveRefereeState<'r>>,
}

#[derive(Clone, Debug)]
pub(crate) struct AgentTurnOutcome {
    pub(crate) stop_reason: StopReason,
    pub(crate) telemetry: TurnTelemetry,
    pub(crate) stderr_tail: String,
    pub(crate) exit_code: Option<i32>,
}

pub(crate) fn resolve_nanocode_binary(explicit: Option<&Path>) -> PathBuf {
    if let Some(bin) = explicit {
        return bin.to_path_buf();
    }
    if let Some(from_env) = std::env::var_os("NANOCLIMB_NC")
        .filter(|val| !val.is_empty())
        .or_else(|| std::env::var_os("NC_CLIMB_NC").filter(|val| !val.is_empty()))
    {
        return PathBuf::from(from_env);
    }
    if command_exists_on_path("nanocode") {
        return PathBuf::from("nanocode");
    }
    if let Some(home) = std::env::var_os("HOME").filter(|val| !val.is_empty()) {
        let candidate = PathBuf::from(home).join(".nanocode/bin/nanocode");
        if candidate.is_file() {
            return candidate;
        }
    }
    if command_exists_on_path("nc") {
        return PathBuf::from("nc");
    }
    PathBuf::from("nanocode")
}

fn command_exists_on_path(name: &str) -> bool {
    let Some(paths) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&paths).any(|dir| dir.join(name).is_file())
}

pub(crate) fn run_agent_turn(req: &mut AgentTurnRequest<'_, '_, '_>) -> Result<AgentTurnOutcome> {
    assert!(req.timeout_secs >= 1);
    let mut command = build_exec_command(req);
    configure_process_group(&mut command);
    let started = Instant::now();
    let child = command.spawn().map_err(|err| {
        Error::io(
            "spawn nanocode exec (set --nc or $NANOCLIMB_NC)",
            req.nc_bin,
            err,
        )
    })?;
    let mut child_guard = ChildGroupGuard::new(child);
    if let Some(mut stdin) = child_guard.child_mut().stdin.take() {
        let prompt_bytes = req.prompt.as_bytes().to_vec();
        thread::spawn(move || {
            drop(stdin.write_all(&prompt_bytes));
        });
    }
    let (tx, rx) = mpsc::sync_channel::<String>(STDOUT_CHANNEL_CAPACITY);
    let stdout_pipe = child_guard.child_mut().stdout.take();
    thread::spawn(move || {
        let Some(pipe) = stdout_pipe else {
            return;
        };
        let reader = BufReader::new(pipe);
        for line in reader.lines().map_while(std::result::Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let stderr_buf = Arc::new(Mutex::new(String::new()));
    let stderr_buf_writer = Arc::clone(&stderr_buf);
    let stderr_pipe = child_guard.child_mut().stderr.take();
    thread::spawn(move || {
        let Some(mut pipe) = stderr_pipe else {
            return;
        };
        let mut buf = [0_u8; 4_096];
        loop {
            match pipe.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let chunk = String::from_utf8_lossy(&buf[..n]);
                    let mut guard = stderr_buf_writer
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard.push_str(&chunk);
                    if guard.len() > STDERR_TAIL_MAX * 4 {
                        *guard = tail_chars(&guard, STDERR_TAIL_MAX * 2);
                    }
                }
            }
        }
    });
    let mut log_file = open_optional_log(req.event_log_path)?;
    let (stop_reason, telemetry, exit_code) = pump_events(
        child_guard.child_mut(),
        &rx,
        req,
        started,
        log_file.as_mut(),
    )?;
    child_guard.disarm();
    drop(rx);
    thread::sleep(Duration::from_millis(STDERR_DRAIN_WAIT_MS));
    let stderr_tail = {
        let guard = stderr_buf
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tail_chars(guard.trim(), STDERR_TAIL_MAX)
    };
    Ok(AgentTurnOutcome {
        stop_reason,
        telemetry,
        stderr_tail,
        exit_code,
    })
}

fn build_exec_command(req: &AgentTurnRequest<'_, '_, '_>) -> Command {
    let mut command = Command::new(req.nc_bin);
    command
        .arg("exec")
        .arg("--json")
        .arg("--no-subagents")
        .arg("-C")
        .arg(req.work_dir);
    if req.ephemeral {
        command.arg("--ephemeral");
    }
    if let Some(session_id) = req.resume_session_id.filter(|val| !val.is_empty()) {
        command.arg("--resume").arg(session_id);
    }
    if let Some(model) = req.model.filter(|val| !val.is_empty()) {
        command.arg("--model").arg(model);
    }
    if let Some(thinking) = req.thinking.filter(|val| !val.is_empty()) {
        command.arg("--thinking").arg(thinking);
    }
    for extra in req.extra_nc_args {
        command.arg(extra);
    }
    if req
        .extra_nc_args
        .iter()
        .any(|arg| arg == "--direct-tools" || arg.starts_with("--direct-tools="))
    {
        command.env("NANOCODE_CLAUDE_ORCHESTRATION", "direct");
        command.env("NANOCODE_CODEX_ORCHESTRATION", "direct");
    } else {
        command.env_remove("NANOCODE_CLAUDE_ORCHESTRATION");
        command.env_remove("NANOCODE_CODEX_ORCHESTRATION");
    }
    if let Some(bin_dir) = req.extra_path_dir {
        let merged_path = prepend_path_env(bin_dir);
        command.env("PATH", merged_path);
    }
    if let Some(home) = req.isolated_home {
        command
            .env("NANOCODE_HOME", &home.nanocode_home)
            .env("CLAUDE_CONFIG_DIR", &home.claude_config_dir)
            .env("TMPDIR", &home.tmp_dir)
            .env("TMP", &home.tmp_dir)
            .env("TEMP", &home.tmp_dir);
    }
    if let Some(slot) = req.worker_slot {
        let slot_str = slot.to_string();
        command
            .env("NANOCLIMB_WORKER_SLOT", &slot_str)
            .env("NC_WORKER_SLOT", slot_str);
    }
    command
        .env("GIT_CEILING_DIRECTORIES", req.work_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

fn prepend_path_env(prefix: &Path) -> std::ffi::OsString {
    let mut paths = vec![prefix.to_path_buf()];
    if let Some(existing) = std::env::var_os("PATH") {
        paths.extend(std::env::split_paths(&existing));
    }
    std::env::join_paths(paths).unwrap_or_else(|_| prefix.as_os_str().to_owned())
}

fn open_optional_log(path: Option<&Path>) -> Result<Option<std::fs::File>> {
    let Some(path) = path else {
        return Ok(None);
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|err| Error::io("create log parent directory", parent, err))?;
    }
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|err| Error::io("open turn event log", path, err))?;
    Ok(Some(file))
}

fn pump_events(
    child: &mut std::process::Child,
    rx: &mpsc::Receiver<String>,
    req: &mut AgentTurnRequest<'_, '_, '_>,
    started: Instant,
    mut log_file: Option<&mut std::fs::File>,
) -> Result<(StopReason, TurnTelemetry, Option<i32>)> {
    let mut telemetry = TurnTelemetry::new();
    let deadline = Duration::from_secs(req.timeout_secs);
    loop {
        match rx.recv_timeout(Duration::from_millis(POLL_TIMEOUT_MS)) {
            Ok(line) => {
                if let Some(file) = log_file.as_deref_mut() {
                    drop(writeln!(file, "{line}"));
                }
                telemetry.observe_json_line(&line);
                if exceeded_cost_cap(req, &telemetry) {
                    terminate_process_group(child);
                    return Ok((StopReason::BudgetReached, telemetry, None));
                }
                if maybe_trigger_referee_reset(&telemetry, req, started, false) {
                    terminate_process_group(child);
                    return Ok((StopReason::PlateauReset, telemetry, None));
                }
                if exceeded_cost_cap(req, &telemetry) {
                    terminate_process_group(child);
                    return Ok((StopReason::BudgetReached, telemetry, None));
                }
                if telemetry.terminal_status().is_some() {
                    let exit_code = wait_briefly_then_reap(child);
                    return Ok((StopReason::Completed, telemetry, exit_code));
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                // Also check wall-clock referee cadence while stdout is quiet (e.g. a worker
                // sleeping inside `sleep 590` while polling background SA sweep scripts).
                if maybe_trigger_referee_reset(&telemetry, req, started, true) {
                    terminate_process_group(child);
                    return Ok((StopReason::PlateauReset, telemetry, None));
                }
                if exceeded_cost_cap(req, &telemetry) {
                    terminate_process_group(child);
                    return Ok((StopReason::BudgetReached, telemetry, None));
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                let status = child
                    .wait()
                    .map_err(|err| Error::io("wait nanocode exec", req.nc_bin, err))?;
                terminate_process_group(child);
                return Ok((StopReason::Completed, telemetry, status.code()));
            }
        }
        if started.elapsed() >= deadline {
            terminate_process_group(child);
            return Ok((StopReason::TimedOut, telemetry, None));
        }
    }
}

fn wait_briefly_then_reap(child: &mut std::process::Child) -> Option<i32> {
    let wait_start = Instant::now();
    let mut observed_code = None;
    while wait_start.elapsed() < Duration::from_millis(TERMINAL_EXIT_WAIT_MS) {
        if let Ok(Some(status)) = child.try_wait() {
            observed_code = status.code();
            break;
        }
        thread::sleep(Duration::from_millis(TERMINAL_EXIT_POLL_MS));
    }
    terminate_process_group(child);
    if observed_code.is_none()
        && let Ok(Some(status)) = child.try_wait()
    {
        observed_code = status.code();
    }
    observed_code
}

fn exceeded_cost_cap(req: &AgentTurnRequest<'_, '_, '_>, telemetry: &TurnTelemetry) -> bool {
    let extra_ref_cost = req
        .referee_hook
        .as_ref()
        .map_or(NanoUsd::ZERO, |h| h.referee_spent);
    let worker_and_ref = req
        .prior_cost
        .saturating_add(telemetry.cost())
        .saturating_add(extra_ref_cost);
    if let Some(watch) = req.pool_budget {
        let slot_live = watch.base_leg_cost.saturating_add(worker_and_ref);
        watch
            .budget
            .set_slot_inflight(watch.slot_idx, slot_live.nano());
    }
    if req.cost_cap.is_some_and(|cap| worker_and_ref >= cap) {
        return true;
    }
    if let Some(watch) = req.pool_budget
        && watch.budget.refresh_and_exceeded()
    {
        return true;
    }
    false
}

impl LiveRefereeState<'_> {
    pub(crate) fn evaluate_turn_boundary_reset(
        &mut self,
        live_ctx: u64,
        cumulative_telemetry_elapsed: f64,
    ) -> bool {
        if live_ctx > self.peak_ctx {
            self.peak_ctx = live_ctx;
        }
        let total_steps = self.prior_steps.len();
        if total_steps < MIN_CALLS_BEFORE_REFEREE {
            return false;
        }
        let effective_model = self.model.or(self.last_observed_model.as_deref());
        let ctx_window = self
            .context_window_override
            .unwrap_or_else(|| default_context_window_tokens(effective_model));
        let min_ctx = min_context_tokens_before_referee(ctx_window, self.consecutive_stalls);
        if self.peak_ctx < min_ctx {
            return false;
        }
        if total_steps <= self.last_check_steps {
            return false;
        }
        let reported_ctx = if live_ctx > 0 {
            self.last_check_ctx = live_ctx;
            live_ctx
        } else {
            self.last_check_ctx
        };
        self.last_check_steps = total_steps;
        let elapsed_secs = self
            .leg_started
            .elapsed()
            .as_secs_f64()
            .max(cumulative_telemetry_elapsed);
        let steps_snapshot = self.prior_steps.clone();
        self.run_referee_evaluation(None, &steps_snapshot, reported_ctx, elapsed_secs)
    }

    fn run_referee_evaluation(
        &mut self,
        telemetry_model: Option<&str>,
        steps: &[StepDigest],
        live_ctx: u64,
        elapsed_secs: f64,
    ) -> bool {
        let effective_model = self
            .model
            .or(telemetry_model)
            .or(self.last_observed_model.as_deref());
        let referee_scratch = self.host_leg_dir.join("referee_tmp");
        let (record, should_reset) = evaluate_two_gate_referee(&RefereeEvalParams {
            nc_bin: self.nc_bin,
            host_scratch_parent: &referee_scratch,
            eval_events_dir: self.eval_events_dir,
            plan: self.plan,
            starting_score: self.starting_score,
            model: effective_model,
            thinking: self.thinking,
            extra_nc_args: self.extra_nc_args,
            steps,
            live_context_tokens: live_ctx,
            elapsed_secs,
            threshold: self.threshold,
        });
        self.last_check_time = Instant::now();
        self.referee_spent = self.referee_spent.saturating_add(record.check_cost_usd);
        append_live_referee_event(self.host_leg_dir, &record);
        log_live_referee_check(self, &record, should_reset);
        self.checks.push(record);
        should_reset
    }
}

fn maybe_trigger_referee_reset(
    telemetry: &TurnTelemetry,
    req: &mut AgentTurnRequest<'_, '_, '_>,
    started: Instant,
    wall_tick_only: bool,
) -> bool {
    let Some(hook) = req.referee_hook.as_deref_mut() else {
        return false;
    };
    if let Some(obs) = telemetry.observed_model()
        && hook.last_observed_model.is_none()
    {
        hook.last_observed_model = Some(obs.to_owned());
    }
    let current_steps = telemetry.steps();
    let total_steps = hook.prior_steps.len() + current_steps.len();
    let live_ctx = telemetry.live_context_tokens();
    if live_ctx > hook.peak_ctx {
        hook.peak_ctx = live_ctx;
    }
    if total_steps < MIN_CALLS_BEFORE_REFEREE {
        if live_ctx > 0 {
            hook.last_check_ctx = live_ctx;
        }
        return false;
    }
    let effective_model = hook
        .model
        .or_else(|| telemetry.observed_model())
        .or(hook.last_observed_model.as_deref());
    let ctx_window = hook
        .context_window_override
        .unwrap_or_else(|| default_context_window_tokens(effective_model));
    let interval = (ctx_window / CONTEXT_CHECK_FRACTION_DIVISOR).max(1);
    // If automatic context compaction shrinks `live_ctx` significantly below `last_check_ctx`,
    // re-anchor `last_check_ctx` to the compacted token count so +5% checks keep firing.
    if live_ctx > 0 && live_ctx.saturating_add(interval / 2) < hook.last_check_ctx {
        hook.last_check_ctx = live_ctx;
    }
    let min_ctx = min_context_tokens_before_referee(ctx_window, hook.consecutive_stalls);
    if hook.peak_ctx < min_ctx {
        return false;
    }

    let wall_due = hook.wall_interval_secs > 0
        && hook.last_check_time.elapsed() >= Duration::from_secs(hook.wall_interval_secs);
    let token_due = !wall_tick_only
        && live_ctx > 0
        && total_steps > hook.last_check_steps
        && live_ctx.saturating_sub(hook.last_check_ctx) >= interval;
    if !token_due && !wall_due {
        return false;
    }

    if live_ctx > 0 {
        hook.last_check_ctx = live_ctx;
    }
    hook.last_check_steps = total_steps;

    let elapsed_secs = hook
        .leg_started
        .elapsed()
        .as_secs_f64()
        .max(hook.turn_time_offset_secs + started.elapsed().as_secs_f64())
        .max(hook.turn_time_offset_secs + telemetry.elapsed_secs());
    let combined_storage: Vec<StepDigest>;
    let steps_slice: &[StepDigest] =
        if hook.prior_steps.is_empty() && hook.turn_time_offset_secs == 0.0 {
            current_steps
        } else {
            let mut merged = Vec::with_capacity(total_steps);
            merged.extend_from_slice(&hook.prior_steps);
            for step in current_steps {
                let mut shifted = step.clone();
                shifted.at_secs += hook.turn_time_offset_secs;
                merged.push(shifted);
            }
            combined_storage = merged;
            &combined_storage
        };
    hook.run_referee_evaluation(
        telemetry.observed_model(),
        steps_slice,
        live_ctx,
        elapsed_secs,
    )
}

fn append_live_referee_event(host_leg_dir: &Path, record: &RefereeCheckRecord) {
    let _ = std::fs::create_dir_all(host_leg_dir);
    let path = host_leg_dir.join("referee_events.jsonl");
    if let Ok(mut bytes) = serde_json::to_vec(record)
        && let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path)
    {
        bytes.push(b'\n');
        drop(file.write_all(&bytes));
    }
}

fn log_live_referee_check(
    hook: &LiveRefereeState<'_>,
    record: &RefereeCheckRecord,
    should_reset: bool,
) {
    let _guard = hook.log_lock.map(|lock| {
        lock.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    });
    let action_tag = if should_reset { " [TRIGGER_RESET]" } else { "" };
    let mut stderr = std::io::stderr();
    drop(writeln!(
        stderr,
        "nanoclimb: leg {:02} (island {:02}) referee @{}K tok ({} steps) -> {} ({}/{}{action_tag}) · {}",
        hook.leg_number,
        hook.island_id,
        record.live_context_tokens / 1_000,
        record.tool_calls,
        record.decision,
        record.plateau_score,
        record.threshold,
        record.reason,
    ));
}
