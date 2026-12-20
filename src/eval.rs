use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Component, Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    agent::LivePoolBudget,
    cost::NanoUsd,
    error::{Error, Result},
    plan::{Direction, format_score},
    workspace::{
        copy_clean_tree, make_tree_owner_writable, overlay_keep_files, remove_tree_force,
        set_readonly_file, total_keep_bytes, validate_keep_path, write_json_atomic,
    },
};

const POLL_INTERVAL_MS: u64 = 25;
const KILL_GRACE_MS: u64 = 1_500;
const DESCENDANT_GRACE_MS: u64 = 150;
const OUTPUT_TAIL_CHARS_MAX: usize = 1_200;
static VERIFY_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Bounded host-side concurrency semaphore for clean evaluations (e.g. `--eval-concurrency 1`
/// / `--eval-serial` on GPU or exclusive-hardware benchmarks).
pub(crate) struct EvalSemaphore {
    max_concurrent: usize,
    state: Mutex<usize>,
    cvar: Condvar,
}

pub(crate) struct EvalPermit {
    sem: Arc<EvalSemaphore>,
}

impl EvalSemaphore {
    pub(crate) fn new(max_concurrent: usize) -> Option<Arc<Self>> {
        if max_concurrent == 0 {
            return None;
        }
        Some(Arc::new(Self {
            max_concurrent,
            state: Mutex::new(0),
            cvar: Condvar::new(),
        }))
    }

    pub(crate) fn acquire(self: &Arc<Self>, cancel: Option<&AtomicBool>) -> Option<EvalPermit> {
        let mut active = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return None;
            }
            if *active < self.max_concurrent {
                *active += 1;
                return Some(EvalPermit {
                    sem: Arc::clone(self),
                });
            }
            if cancel.is_some() {
                let (guard, _) = self
                    .cvar
                    .wait_timeout(active, Duration::from_millis(POLL_INTERVAL_MS))
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                active = guard;
            } else {
                active = self
                    .cvar
                    .wait(active)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
    }
}

impl Drop for EvalPermit {
    fn drop(&mut self) {
        let mut active = self
            .sem
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *active = active.saturating_sub(1);
        self.sem.cvar.notify_one();
    }
}

/// RAII guard ensuring a spawned subprocess group is always terminated and reaped on early exit.
pub(crate) struct ChildGroupGuard {
    child: Option<Child>,
}

impl ChildGroupGuard {
    pub(crate) const fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    pub(crate) const fn child_mut(&mut self) -> &mut Child {
        self.child.as_mut().expect("child guard still active")
    }

    pub(crate) fn disarm(&mut self) {
        self.child = None;
    }
}

impl Drop for ChildGroupGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            terminate_process_group(&mut child);
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct EvalOutcome {
    pub(crate) score: f64,
    pub(crate) duration_ms: u64,
    pub(crate) output_tail: String,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct HeldoutOutcome {
    pub(crate) passed: bool,
    pub(crate) score: Option<f64>,
    pub(crate) duration_ms: u64,
}

/// Host-only evaluation policy kept strictly in host memory (never serialized inside `leg_root`).
#[derive(Clone, Default)]
pub(crate) struct HostEvalPolicy {
    pub(crate) heldout_eval_command: Option<String>,
    pub(crate) heldout_timeout_secs: u64,
    pub(crate) min_abs_delta: f64,
    pub(crate) min_rel_delta: f64,
    pub(crate) max_keep_bytes: Option<u64>,
    pub(crate) eval_semaphore: Option<Arc<EvalSemaphore>>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct WorkerEvalSpec {
    pub(crate) keep: Vec<String>,
    pub(crate) eval_command: String,
    pub(crate) direction: Direction,
    pub(crate) unit: String,
    pub(crate) timeout_secs: u64,
    #[serde(default)]
    pub(crate) started_unix_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) starting_score: Option<f64>,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if requires &bool"
)]
const fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub(crate) struct SavedScore {
    pub(crate) score: f64,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct LoggedEvalEvent {
    pub score: f64,
    pub improved: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_secs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heldout_passed: Option<bool>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub failed: bool,
}

#[derive(Clone)]
pub(crate) struct PoolEvalLogger {
    pub(crate) path: PathBuf,
    pub(crate) write_lock: Arc<Mutex<()>>,
    pub(crate) leg: u32,
    pub(crate) island: u32,
    pub(crate) slot_idx: usize,
    pub(crate) live_budget: Option<Arc<LivePoolBudget>>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PoolEvalEvent {
    pub unix_ms: u64,
    pub leg: u32,
    pub island: u32,
    pub score: f64,
    pub improved_leg: bool,
    pub eval_duration_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leg_elapsed_secs: Option<f64>,
    pub pool_committed_usd: NanoUsd,
    pub slot_inflight_usd: NanoUsd,
    pub pool_live_usd: NanoUsd,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heldout_passed: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heldout_score: Option<f64>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub eval_failed: bool,
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal evaluation helper taking explicit host gate parameters"
)]
pub(crate) fn evaluate_clean_with_gate(
    base_snapshot: &Path,
    candidate_source: &Path,
    keep: &[String],
    eval_command: &str,
    scratch_parent: &Path,
    timeout_secs: u64,
    max_keep_bytes: Option<u64>,
    eval_semaphore: Option<&Arc<EvalSemaphore>>,
    cancel: Option<&AtomicBool>,
) -> Result<EvalOutcome> {
    assert_ne!(keep.len(), 0);
    assert!(timeout_secs >= 1);
    if let Some(limit) = max_keep_bytes {
        let size = total_keep_bytes(candidate_source, keep)?;
        if size > limit {
            return Err(Error::EvalFailed {
                code: None,
                detail: format!(
                    "submission size {size} bytes exceeds --max-keep-bytes limit ({limit} bytes)"
                ),
            });
        }
    }
    let _permit = match eval_semaphore {
        Some(sem) => match sem.acquire(cancel) {
            Some(permit) => Some(permit),
            None => {
                return Err(Error::EvalFailed {
                    code: None,
                    detail: "evaluation cancelled while waiting for eval concurrency slot"
                        .to_owned(),
                });
            }
        },
        None => None,
    };
    fs::create_dir_all(scratch_parent)
        .map_err(|err| Error::io("create verify scratch parent", scratch_parent, err))?;
    let seq = VERIFY_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let verify_dir = scratch_parent.join(format!("verify-{pid}-{seq}"));
    let eval_tmp_dir = scratch_parent.join(format!("eval-tmp-{pid}-{seq}"));
    if verify_dir.exists() {
        remove_tree_force(&verify_dir)?;
    }
    if eval_tmp_dir.exists() {
        remove_tree_force(&eval_tmp_dir)?;
    }
    fs::create_dir_all(&eval_tmp_dir)
        .map_err(|err| Error::io("create verify tmp dir", &eval_tmp_dir, err))?;
    let stage_result = (|| -> Result<()> {
        copy_clean_tree(base_snapshot, &verify_dir, None)?;
        make_tree_owner_writable(&verify_dir);
        overlay_keep_files(candidate_source, &verify_dir, keep)
    })();
    if let Err(err) = stage_result {
        drop(remove_tree_force(&verify_dir));
        drop(remove_tree_force(&eval_tmp_dir));
        return Err(err);
    }
    let run_result = run_eval_command(
        &verify_dir,
        &eval_tmp_dir,
        eval_command,
        timeout_secs,
        false,
        cancel,
    );
    drop(remove_tree_force(&verify_dir));
    drop(remove_tree_force(&eval_tmp_dir));
    run_result
}

/// Runs the host-only hidden held-out verification command in an isolated clean tree.
/// Exit code `0` means PASS (numeric score optional); non-zero or timeout means FAIL.
/// Never returns stdout/stderr text so held-out diagnostics cannot leak into worker output.
#[expect(
    clippy::too_many_arguments,
    reason = "internal heldout verifier taking explicit host gate parameters"
)]
pub(crate) fn verify_heldout_clean(
    base_snapshot: &Path,
    candidate_source: &Path,
    keep: &[String],
    heldout_command: &str,
    scratch_parent: &Path,
    timeout_secs: u64,
    eval_semaphore: Option<&Arc<EvalSemaphore>>,
    cancel: Option<&AtomicBool>,
) -> Result<HeldoutOutcome> {
    assert_ne!(keep.len(), 0);
    assert!(timeout_secs >= 1);
    let _permit = match eval_semaphore {
        Some(sem) => match sem.acquire(cancel) {
            Some(permit) => Some(permit),
            None => {
                return Ok(HeldoutOutcome {
                    passed: false,
                    score: None,
                    duration_ms: 0,
                });
            }
        },
        None => None,
    };
    fs::create_dir_all(scratch_parent)
        .map_err(|err| Error::io("create heldout scratch parent", scratch_parent, err))?;
    let seq = VERIFY_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let verify_dir = scratch_parent.join(format!("heldout-{pid}-{seq}"));
    let eval_tmp_dir = scratch_parent.join(format!("heldout-tmp-{pid}-{seq}"));
    if verify_dir.exists() {
        remove_tree_force(&verify_dir)?;
    }
    if eval_tmp_dir.exists() {
        remove_tree_force(&eval_tmp_dir)?;
    }
    fs::create_dir_all(&eval_tmp_dir)
        .map_err(|err| Error::io("create heldout tmp dir", &eval_tmp_dir, err))?;
    let stage_result = (|| -> Result<()> {
        copy_clean_tree(base_snapshot, &verify_dir, None)?;
        make_tree_owner_writable(&verify_dir);
        overlay_keep_files(candidate_source, &verify_dir, keep)
    })();
    if let Err(err) = stage_result {
        drop(remove_tree_force(&verify_dir));
        drop(remove_tree_force(&eval_tmp_dir));
        return Err(err);
    }
    let res = run_heldout_command(
        &verify_dir,
        &eval_tmp_dir,
        heldout_command,
        timeout_secs,
        cancel,
    );
    drop(remove_tree_force(&verify_dir));
    drop(remove_tree_force(&eval_tmp_dir));
    res
}

fn run_heldout_command(
    verify_dir: &Path,
    eval_tmp_dir: &Path,
    heldout_command: &str,
    timeout_secs: u64,
    cancel: Option<&AtomicBool>,
) -> Result<HeldoutOutcome> {
    let mut command = Command::new("/bin/sh");
    command
        .arg("-c")
        .arg(heldout_command)
        .current_dir(verify_dir)
        .env("NANOCLIMB_VERIFY", "1")
        .env("NANOCLIMB_HELDOUT", "1")
        .env("NC_CLIMB_VERIFY", "1")
        .env("GIT_CEILING_DIRECTORIES", verify_dir)
        .env("TMPDIR", eval_tmp_dir)
        .env("TMP", eval_tmp_dir)
        .env("TEMP", eval_tmp_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    configure_process_group(&mut command);
    let started = Instant::now();
    let child = command
        .spawn()
        .map_err(|err| Error::io("spawn heldout evaluator shell", verify_dir, err))?;
    let mut guard = ChildGroupGuard::new(child);
    let stdout_handle = spawn_pipe_reader(guard.child_mut().stdout.take());
    let stderr_handle = spawn_pipe_reader(guard.child_mut().stderr.take());
    let deadline = Duration::from_secs(timeout_secs);
    let status = wait_with_deadline(guard.child_mut(), started, deadline, cancel)?;
    if status.is_some() {
        terminate_process_group(guard.child_mut());
        guard.disarm();
    }
    let stdout = join_pipe_reader(stdout_handle);
    let _stderr = join_pipe_reader(stderr_handle);
    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let passed = status.is_some_and(|st| st.success());
    let score = if passed { parse_score(&stdout) } else { None };
    Ok(HeldoutOutcome {
        passed,
        score,
        duration_ms,
    })
}

fn run_eval_command(
    verify_dir: &Path,
    eval_tmp_dir: &Path,
    eval_command: &str,
    timeout_secs: u64,
    is_heldout: bool,
    cancel: Option<&AtomicBool>,
) -> Result<EvalOutcome> {
    let mut command = Command::new("/bin/sh");
    command
        .arg("-c")
        .arg(eval_command)
        .current_dir(verify_dir)
        .env("NANOCLIMB_VERIFY", "1")
        .env("NC_CLIMB_VERIFY", "1")
        .env("GIT_CEILING_DIRECTORIES", verify_dir)
        .env("TMPDIR", eval_tmp_dir)
        .env("TMP", eval_tmp_dir)
        .env("TEMP", eval_tmp_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if is_heldout {
        command.env("NANOCLIMB_HELDOUT", "1");
    }
    configure_process_group(&mut command);
    let started = Instant::now();
    let child = command
        .spawn()
        .map_err(|err| Error::io("spawn evaluator shell", verify_dir, err))?;
    let mut guard = ChildGroupGuard::new(child);
    let stdout_handle = spawn_pipe_reader(guard.child_mut().stdout.take());
    let stderr_handle = spawn_pipe_reader(guard.child_mut().stderr.take());
    let deadline = Duration::from_secs(timeout_secs);
    let status = wait_with_deadline(guard.child_mut(), started, deadline, cancel)?;
    if status.is_some() {
        terminate_process_group(guard.child_mut());
        guard.disarm();
    }
    let stdout = join_pipe_reader(stdout_handle);
    let stderr = join_pipe_reader(stderr_handle);
    let combined = combine_output(&stdout, &stderr);
    let tail = tail_chars(&combined, OUTPUT_TAIL_CHARS_MAX);
    let Some(status) = status else {
        let reason = if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            "cancelled".to_owned()
        } else {
            format!("timed out after {timeout_secs}s\n{tail}")
        };
        return Err(Error::EvalFailed {
            code: None,
            detail: reason,
        });
    };
    if !status.success() {
        return Err(Error::EvalFailed {
            code: status.code(),
            detail: tail,
        });
    }
    let score = parse_score(&stdout).ok_or_else(|| Error::EvalFailed {
        code: Some(0),
        detail: format!("evaluator exited 0 but printed no finite numeric score\n{tail}"),
    })?;
    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(EvalOutcome {
        score,
        duration_ms,
        output_tail: tail,
    })
}

fn wait_with_deadline(
    child: &mut Child,
    started: Instant,
    deadline: Duration,
    cancel: Option<&AtomicBool>,
) -> Result<Option<std::process::ExitStatus>> {
    loop {
        if let Some(status) = child
            .try_wait()
            .map_err(|err| Error::io("poll evaluator process", Path::new("sh"), err))?
        {
            return Ok(Some(status));
        }
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) || started.elapsed() >= deadline
        {
            terminate_process_group(child);
            return Ok(None);
        }
        thread::sleep(Duration::from_millis(POLL_INTERVAL_MS));
    }
}

fn spawn_pipe_reader(
    pipe: Option<impl std::io::Read + Send + 'static>,
) -> thread::JoinHandle<String> {
    thread::spawn(move || {
        let Some(mut reader) = pipe else {
            return String::new();
        };
        let mut buf = Vec::new();
        drop(reader.read_to_end(&mut buf));
        String::from_utf8_lossy(&buf).into_owned()
    })
}

fn join_pipe_reader(handle: thread::JoinHandle<String>) -> String {
    handle.join().unwrap_or_default()
}

fn combine_output(stdout: &str, stderr: &str) -> String {
    match (stdout.trim().is_empty(), stderr.trim().is_empty()) {
        (true, true) => String::new(),
        (false, true) => stdout.trim().to_owned(),
        (true, false) => stderr.trim().to_owned(),
        (false, false) => format!("{}\n{}", stderr.trim(), stdout.trim()),
    }
}

pub(crate) fn tail_chars(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_owned();
    }
    let skip = total.saturating_sub(max_chars);
    text.chars().skip(skip).collect()
}

pub fn parse_score(stdout: &str) -> Option<f64> {
    for raw_line in stdout.lines().rev() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(score) = parse_tagged_score(line) {
            return Some(score);
        }
        if let Some(score) = parse_json_score(line) {
            return Some(score);
        }
    }
    let last_non_empty = stdout
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())?;
    parse_finite_f64(last_non_empty)
}

fn parse_tagged_score(line: &str) -> Option<f64> {
    let lower = line.to_ascii_lowercase();
    for prefix in [
        "nanoclimb_score=",
        "nanoclimb_score:",
        "nc_climb_score=",
        "nc_climb_score:",
        "nc_research_score=",
        "nc_research_score:",
        "score=",
        "score:",
    ] {
        if let Some(idx) = lower.find(prefix) {
            let after = line.get(idx + prefix.len()..)?.trim();
            let token = after.split_whitespace().next().unwrap_or(after);
            let cleaned = token.trim_end_matches([',', ';']);
            if let Some(val) = parse_finite_f64(cleaned) {
                return Some(val);
            }
        }
    }
    None
}

fn parse_json_score(line: &str) -> Option<f64> {
    if !line.starts_with('{') {
        return None;
    }
    let parsed = serde_json::from_str::<Value>(line).ok()?;
    let val = parsed.get("score")?.as_f64()?;
    val.is_finite().then_some(val)
}

fn parse_finite_f64(token: &str) -> Option<f64> {
    let val = token.trim().parse::<f64>().ok()?;
    val.is_finite().then_some(val)
}

#[cfg(unix)]
pub(crate) fn configure_process_group(command: &mut Command) {
    use std::os::unix::process::CommandExt as _;
    command.process_group(0);
}

#[cfg(not(unix))]
pub(crate) fn configure_process_group(_command: &mut Command) {}

#[cfg(unix)]
fn process_group_alive(group_arg: &str) -> bool {
    Command::new("/bin/kill")
        .args(["-s", "0", "--", group_arg])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

pub(crate) fn terminate_process_group(child: &mut Child) {
    #[cfg(unix)]
    {
        let pid = child.id();
        let group_arg = format!("-{pid}");
        drop(
            Command::new("/bin/kill")
                .args(["-s", "TERM", "--", &group_arg])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status(),
        );
        let mut leader_exited = false;
        let grace_start = Instant::now();
        while grace_start.elapsed() < Duration::from_millis(KILL_GRACE_MS) {
            if matches!(child.try_wait(), Ok(Some(_))) {
                leader_exited = true;
                break;
            }
            thread::sleep(Duration::from_millis(POLL_INTERVAL_MS));
        }
        if leader_exited {
            // Reap any surviving grandchildren in the same process group so background
            // subshells or eval helpers cannot outlive the leader.
            if process_group_alive(&group_arg) {
                let desc_start = Instant::now();
                while desc_start.elapsed() < Duration::from_millis(DESCENDANT_GRACE_MS) {
                    if !process_group_alive(&group_arg) {
                        return;
                    }
                    thread::sleep(Duration::from_millis(POLL_INTERVAL_MS));
                }
                drop(
                    Command::new("/bin/kill")
                        .args(["-s", "KILL", "--", &group_arg])
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status(),
                );
            }
            return;
        }
        drop(
            Command::new("/bin/kill")
                .args(["-s", "KILL", "--", &group_arg])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status(),
        );
    }
    drop(child.kill());
    drop(child.wait());
}

pub(crate) fn current_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |dur| u64::try_from(dur.as_millis()).unwrap_or(u64::MAX))
}

fn shell_single_quote(raw: &str) -> String {
    raw.replace('\'', "'\\''")
}

#[cfg(unix)]
pub(crate) fn set_executable(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt as _;
    fs::set_permissions(path, fs::Permissions::from_mode(0o755))
        .map_err(|err| Error::io("chmod executable", path, err))
}

#[cfg(not(unix))]
pub(crate) fn set_executable(_path: &Path) -> Result<()> {
    Ok(())
}

pub(crate) fn run_worker_eval(
    leg_root: &Path,
    candidate_override: Option<&Path>,
    out: &mut dyn Write,
    err_out: &mut dyn Write,
) -> Result<()> {
    let spec_path = leg_root.join("eval_spec.json");
    let spec_bytes =
        fs::read(&spec_path).map_err(|err| Error::io("read worker eval spec", &spec_path, err))?;
    let spec: WorkerEvalSpec = serde_json::from_slice(&spec_bytes)
        .map_err(|err| Error::json("parse worker eval spec", err))?;
    let base_dir = leg_root.join("base");
    let work_dir = leg_root.join("work");
    let (stdout_txt, stderr_txt) = execute_worker_eval_against_dirs(
        &base_dir,
        &work_dir,
        leg_root,
        &spec,
        &HostEvalPolicy::default(),
        candidate_override,
        None,
        None,
    )?;
    if !stdout_txt.is_empty() {
        write!(out, "{stdout_txt}")
            .map_err(|err| Error::io("write eval output", Path::new("stdout"), err))?;
    }
    write!(err_out, "{stderr_txt}")
        .map_err(|err| Error::io("write eval summary", Path::new("stderr"), err))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal IPC evaluation entry point with explicit host policy and cancel hook"
)]
fn execute_worker_eval_against_dirs(
    base_dir: &Path,
    work_dir: &Path,
    checkpoint_root: &Path,
    spec: &WorkerEvalSpec,
    policy: &HostEvalPolicy,
    candidate_override: Option<&Path>,
    pool_logger: Option<&PoolEvalLogger>,
    cancel: Option<&AtomicBool>,
) -> Result<(String, String)> {
    let scratch_dir = checkpoint_root.join("verify_tmp");
    let staged_override = if let Some(raw_cand) = candidate_override {
        Some(stage_candidate_override(
            raw_cand,
            work_dir,
            &scratch_dir,
            &spec.keep,
        )?)
    } else if policy.heldout_eval_command.is_some() {
        // Snapshot immutable keep files before primary eval so primary eval, held-out gate, and
        // checkpointing always verify the exact same bytes (no TOCTOU if work_dir changes).
        let seq = VERIFY_COUNTER.fetch_add(1, Ordering::Relaxed);
        let snap_dir = scratch_dir.join(format!("cand-snap-{}-{seq}", std::process::id()));
        remove_tree_force(&snap_dir)?;
        fs::create_dir_all(&snap_dir)
            .map_err(|err| Error::io("create candidate snapshot dir", &snap_dir, err))?;
        if let Err(err) = overlay_keep_files(work_dir, &snap_dir, &spec.keep) {
            drop(remove_tree_force(&snap_dir));
            return Err(err);
        }
        Some(snap_dir)
    } else {
        None
    };
    let candidate_source = staged_override.as_deref().unwrap_or(work_dir);

    let eval_started = Instant::now();
    let eval_res = evaluate_clean_with_gate(
        base_dir,
        candidate_source,
        &spec.keep,
        &spec.eval_command,
        &scratch_dir,
        spec.timeout_secs,
        policy.max_keep_bytes,
        policy.eval_semaphore.as_ref(),
        cancel,
    );
    let outcome = match eval_res {
        Ok(ok) => ok,
        Err(err) => {
            if let Some(ref stage) = staged_override {
                drop(remove_tree_force(stage));
            }
            if !cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                let fail_duration_ms =
                    u64::try_from(eval_started.elapsed().as_millis()).unwrap_or(u64::MAX);
                append_eval_event(checkpoint_root, spec, 0.0, false, None, true);
                if let Some(pl) = pool_logger {
                    append_pool_eval_event(
                        pl,
                        spec,
                        0.0,
                        false,
                        fail_duration_ms,
                        None,
                        None,
                        true,
                    );
                }
            }
            return Err(err);
        }
    };
    let stdout_txt = if outcome.output_tail.is_empty() {
        String::new()
    } else {
        format!("{}\n", outcome.output_tail)
    };
    let unit_suffix = if spec.unit.is_empty() {
        String::new()
    } else {
        format!(" {}", spec.unit)
    };

    // Snapshot candidate files before running an optional held-out verification outside the
    // checkpoint lock so we never hold the file lock across a slow held-out check and never lose
    // the candidate if the worker edits `work_dir` concurrently.
    let beats_preview = leg_score_beats_existing(checkpoint_root, spec, policy, outcome.score);
    let (heldout_result, heldout_score) =
        if beats_preview && let Some(ref heldout_cmd) = policy.heldout_eval_command {
            let heldout_timeout = if policy.heldout_timeout_secs > 0 {
                policy.heldout_timeout_secs
            } else {
                spec.timeout_secs
            };
            let res = verify_heldout_clean(
                base_dir,
                candidate_source,
                &spec.keep,
                heldout_cmd,
                &scratch_dir,
                heldout_timeout,
                policy.eval_semaphore.as_ref(),
                cancel,
            );
            match res {
                Ok(ho) => (Some(ho.passed), ho.score),
                Err(_) => (Some(false), None),
            }
        } else {
            (None, None)
        };

    let improved = {
        let _lock = acquire_leg_checkpoint_lock(checkpoint_root);
        let res = if heldout_result == Some(false) {
            Ok(false)
        } else {
            maybe_checkpoint_leg_best(
                checkpoint_root,
                candidate_source,
                spec,
                policy,
                outcome.score,
            )
        };
        if let Ok(imp) = res {
            append_eval_event(
                checkpoint_root,
                spec,
                outcome.score,
                imp,
                heldout_result,
                false,
            );
            if let Some(pl) = pool_logger {
                append_pool_eval_event(
                    pl,
                    spec,
                    outcome.score,
                    imp,
                    outcome.duration_ms,
                    heldout_result,
                    heldout_score,
                    false,
                );
            }
        }
        res
    };
    if let Some(ref stage) = staged_override {
        drop(remove_tree_force(stage));
    }
    let improved = improved?;
    let tag = if heldout_result == Some(false) {
        " (not promoted: failed hidden verification)"
    } else if improved {
        " (new session best — checkpointed)"
    } else {
        ""
    };
    let stderr_txt = format!(
        "nanoclimb-eval: valid submission · score = {}{unit_suffix} · {}ms{tag}\n",
        format_score(outcome.score),
        outcome.duration_ms
    );
    Ok((stdout_txt, stderr_txt))
}

#[derive(Deserialize, Serialize)]
struct IpcEvalRequest {
    req_id: String,
    #[serde(default)]
    staged_rel: Option<String>,
}

#[derive(Deserialize, Serialize)]
struct IpcEvalResponse {
    ok: bool,
    #[serde(default)]
    stdout: String,
    #[serde(default)]
    stderr: String,
    #[serde(default)]
    error: String,
}

pub(crate) struct WorkerEvalServer {
    ipc_dir: PathBuf,
    stopped: Arc<AtomicBool>,
    join_handle: Option<thread::JoinHandle<()>>,
    handler_handles: Arc<Mutex<Vec<thread::JoinHandle<()>>>>,
}

impl WorkerEvalServer {
    pub(crate) fn start(
        base_dir: PathBuf,
        leg_root: &Path,
        host_leg_dir: PathBuf,
        mut spec: WorkerEvalSpec,
        policy: HostEvalPolicy,
        pool_logger: Option<PoolEvalLogger>,
    ) -> Result<(Self, PathBuf)> {
        if spec.started_unix_ms == 0 {
            spec.started_unix_ms = current_unix_ms();
        }
        let bin_dir = leg_root.join("bin");
        fs::create_dir_all(&bin_dir)
            .map_err(|err| Error::io("create leg bin dir", &bin_dir, err))?;
        let ipc_dir = leg_root
            .join("agent_home")
            .join("tmp")
            .join(".nanoclimb-eval-ipc");
        remove_tree_force(&ipc_dir)?;
        fs::create_dir_all(&ipc_dir)
            .map_err(|err| Error::io("create nanoclimb-eval ipc dir", &ipc_dir, err))?;

        let exe = std::env::current_exe().map_err(|err| {
            Error::io("resolve nanoclimb executable", Path::new("nanoclimb"), err)
        })?;
        let exe_clean = exe
            .to_string_lossy()
            .trim_end_matches(" (deleted)")
            .to_owned();
        let script = format!(
            "#!/bin/sh\nexec '{}' worker-eval --ipc-dir '{}' \"$@\"\n",
            shell_single_quote(&exe_clean),
            shell_single_quote(&ipc_dir.to_string_lossy()),
        );
        for shim_name in ["nanoclimb-eval", "nc-eval"] {
            let shim_path = bin_dir.join(shim_name);
            fs::write(&shim_path, &script)
                .map_err(|err| Error::io("write nanoclimb-eval shim", &shim_path, err))?;
            set_executable(&shim_path)?;
            set_readonly_file(&shim_path);
        }

        let stopped = Arc::new(AtomicBool::new(false));
        let stopped_flag = Arc::clone(&stopped);
        let handler_handles: Arc<Mutex<Vec<thread::JoinHandle<()>>>> =
            Arc::new(Mutex::new(Vec::new()));
        let handles_loop = Arc::clone(&handler_handles);
        let work_dir = leg_root.join("work");
        let ipc_loop_dir = ipc_dir.clone();
        let spec_arc = Arc::new(spec);
        let policy_arc = Arc::new(policy);

        let join_handle = thread::spawn(move || {
            while !stopped_flag.load(Ordering::Acquire) {
                let mut dispatched = false;
                if let Ok(entries) = fs::read_dir(&ipc_loop_dir) {
                    for entry in entries.flatten() {
                        let fname = entry.file_name();
                        let Some(name_str) = fname.to_str() else {
                            continue;
                        };
                        if !name_str.starts_with("req-")
                            || !Path::new(name_str)
                                .extension()
                                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
                        {
                            continue;
                        }
                        let req_path = entry.path();
                        let claim_path =
                            ipc_loop_dir.join(format!("proc-{}", &name_str["req-".len()..]));
                        if fs::rename(&req_path, &claim_path).is_err() {
                            continue;
                        }
                        dispatched = true;
                        let base_c = base_dir.clone();
                        let work_c = work_dir.clone();
                        let ipc_c = ipc_loop_dir.clone();
                        let host_c = host_leg_dir.clone();
                        let spec_c = Arc::clone(&spec_arc);
                        let policy_c = Arc::clone(&policy_arc);
                        let pl_c = pool_logger.clone();
                        let cancel_c = Arc::clone(&stopped_flag);
                        let handle = thread::spawn(move || {
                            handle_ipc_eval_request(
                                &claim_path,
                                &base_c,
                                &work_c,
                                &ipc_c,
                                &host_c,
                                &spec_c,
                                &policy_c,
                                pl_c.as_ref(),
                                &cancel_c,
                            );
                        });
                        let mut guard = handles_loop
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        guard.retain(|h| !h.is_finished());
                        guard.push(handle);
                    }
                }
                if !dispatched {
                    thread::sleep(Duration::from_millis(10));
                }
            }
        });

        Ok((
            Self {
                ipc_dir,
                stopped,
                join_handle: Some(join_handle),
                handler_handles,
            },
            bin_dir,
        ))
    }
}

impl Drop for WorkerEvalServer {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        if let Some(handle) = self.join_handle.take() {
            drop(handle.join());
        }
        let handles = {
            let mut guard = self
                .handler_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut *guard)
        };
        for handle in handles {
            drop(handle.join());
        }
        drop(remove_tree_force(&self.ipc_dir));
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal IPC request dispatcher with explicit host policy and cancel flag"
)]
fn handle_ipc_eval_request(
    claim_path: &Path,
    base_dir: &Path,
    work_dir: &Path,
    ipc_dir: &Path,
    host_leg_dir: &Path,
    spec: &WorkerEvalSpec,
    policy: &HostEvalPolicy,
    pool_logger: Option<&PoolEvalLogger>,
    cancel: &AtomicBool,
) {
    let raw_bytes = fs::read(claim_path);
    drop(fs::remove_file(claim_path));
    let Ok(bytes) = raw_bytes else {
        return;
    };
    let Ok(req) = serde_json::from_slice::<IpcEvalRequest>(&bytes) else {
        return;
    };
    let resp_path = ipc_dir.join(format!("resp-{}.json", req.req_id));
    let resolved_override = match req.staged_rel.as_deref() {
        None => Ok(None),
        Some(rel) => resolve_safe_staged_rel(ipc_dir, rel).map(Some),
    };
    let resp = match resolved_override {
        Err(err) => IpcEvalResponse {
            ok: false,
            stdout: String::new(),
            stderr: String::new(),
            error: err.to_string(),
        },
        Ok(cand_opt) => match execute_worker_eval_against_dirs(
            base_dir,
            work_dir,
            host_leg_dir,
            spec,
            policy,
            cand_opt.as_deref(),
            pool_logger,
            Some(cancel),
        ) {
            Ok((stdout, stderr)) => IpcEvalResponse {
                ok: true,
                stdout,
                stderr,
                error: String::new(),
            },
            Err(err) => IpcEvalResponse {
                ok: false,
                stdout: String::new(),
                stderr: String::new(),
                error: err.to_string(),
            },
        },
    };
    drop(write_json_atomic(&resp_path, &resp));
}

fn resolve_safe_staged_rel(ipc_dir: &Path, raw_rel: &str) -> Result<PathBuf> {
    let rel_path = Path::new(raw_rel);
    if rel_path.is_absolute() {
        return Err(Error::Usage(
            "staged candidate path must be relative".to_owned(),
        ));
    }
    let mut clean = PathBuf::new();
    for comp in rel_path.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(part) => clean.push(part),
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(Error::Usage(
                    "staged candidate path cannot traverse parent directories".to_owned(),
                ));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(Error::Usage("staged candidate path is empty".to_owned()));
    }
    Ok(ipc_dir.join(clean))
}

pub(crate) fn run_worker_eval_via_ipc(
    ipc_dir: &Path,
    candidate_override: Option<&Path>,
    out: &mut dyn Write,
    err_out: &mut dyn Write,
) -> Result<()> {
    let cwd = std::env::current_dir().map_err(|err| {
        Error::io(
            "resolve current dir for nanoclimb-eval",
            Path::new("."),
            err,
        )
    })?;
    let abs_ipc = if ipc_dir.is_absolute() {
        ipc_dir.to_path_buf()
    } else {
        cwd.join(ipc_dir)
    };
    if !abs_ipc.is_dir() {
        return Err(Error::Usage(format!(
            "nanoclimb-eval IPC directory is not active: {}",
            abs_ipc.display()
        )));
    }
    let seq = VERIFY_COUNTER.fetch_add(1, Ordering::Relaxed);
    let req_id = format!("{}-{seq}-{}", std::process::id(), current_unix_ms());

    let mut cleanup_stage: Option<PathBuf> = None;
    let staged_rel = if let Some(raw_cand) = candidate_override {
        let resolved = if raw_cand.is_absolute() {
            raw_cand.to_path_buf()
        } else {
            cwd.join(raw_cand)
        };
        let meta = fs::metadata(&resolved)
            .map_err(|err| Error::io("inspect nanoclimb-eval candidate path", &resolved, err))?;
        let stage_name = format!("stage-{req_id}");
        let req_dir = abs_ipc.join(&stage_name);
        remove_tree_force(&req_dir)?;
        fs::create_dir_all(&req_dir)
            .map_err(|err| Error::io("create nanoclimb-eval staging dir", &req_dir, err))?;
        let rel = if meta.is_dir() {
            let dst_dir = req_dir.join("dir");
            copy_clean_tree(&resolved, &dst_dir, None)?;
            format!("{stage_name}/dir")
        } else if meta.is_file() {
            let fname = resolved
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|n| !n.is_empty())
                .unwrap_or("candidate");
            let file_parent = req_dir.join("file");
            fs::create_dir_all(&file_parent).map_err(|err| {
                Error::io("create nanoclimb-eval file stage dir", &file_parent, err)
            })?;
            let dst_file = file_parent.join(fname);
            fs::copy(&resolved, &dst_file)
                .map_err(|err| Error::io("copy nanoclimb-eval candidate file", &dst_file, err))?;
            format!("{stage_name}/file/{fname}")
        } else {
            drop(remove_tree_force(&req_dir));
            return Err(Error::Usage(format!(
                "nanoclimb-eval candidate path must be a regular file or directory: {}",
                resolved.display()
            )));
        };
        cleanup_stage = Some(req_dir);
        Some(rel)
    } else {
        None
    };

    let req_path = abs_ipc.join(format!("req-{req_id}.json"));
    let resp_path = abs_ipc.join(format!("resp-{req_id}.json"));
    let write_res = write_json_atomic(&req_path, &IpcEvalRequest { req_id, staged_rel });
    if let Err(err) = write_res {
        if let Some(ref stage) = cleanup_stage {
            drop(remove_tree_force(stage));
        }
        return Err(err);
    }

    let wait_started = Instant::now();
    let max_wait = Duration::from_secs(3_600);
    let resp_res = loop {
        if resp_path.is_file() {
            let bytes = fs::read(&resp_path)
                .map_err(|err| Error::io("read nanoclimb-eval response", &resp_path, err));
            drop(fs::remove_file(&resp_path));
            break bytes.and_then(|b| {
                serde_json::from_slice::<IpcEvalResponse>(&b)
                    .map_err(|err| Error::json("decode nanoclimb-eval response", err))
            });
        }
        if !abs_ipc.is_dir() || wait_started.elapsed() >= max_wait {
            drop(fs::remove_file(&req_path));
            break Err(Error::EvalFailed {
                code: None,
                detail: "host evaluation server closed before returning a response".to_owned(),
            });
        }
        thread::sleep(Duration::from_millis(10));
    };

    if let Some(ref stage) = cleanup_stage {
        drop(remove_tree_force(stage));
    }

    let resp = resp_res?;
    if !resp.ok {
        return Err(Error::EvalFailed {
            code: None,
            detail: resp.error,
        });
    }
    if !resp.stdout.is_empty() {
        write!(out, "{}", resp.stdout)
            .map_err(|err| Error::io("write eval output", Path::new("stdout"), err))?;
    }
    write!(err_out, "{}", resp.stderr)
        .map_err(|err| Error::io("write eval summary", Path::new("stderr"), err))
}

fn stage_candidate_override(
    raw_cand: &Path,
    work_dir: &Path,
    scratch_dir: &Path,
    keep: &[String],
) -> Result<PathBuf> {
    let resolved = if raw_cand.is_absolute() {
        raw_cand.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|err| Error::io("resolve current dir for nanoclimb-eval", raw_cand, err))?
            .join(raw_cand)
    };
    let meta = fs::metadata(&resolved)
        .map_err(|err| Error::io("inspect nanoclimb-eval candidate path", &resolved, err))?;
    let seq = VERIFY_COUNTER.fetch_add(1, Ordering::Relaxed);
    let stage_dir = scratch_dir.join(format!("cand-override-{}-{seq}", std::process::id()));
    remove_tree_force(&stage_dir)?;
    fs::create_dir_all(&stage_dir)
        .map_err(|err| Error::io("create candidate stage dir", &stage_dir, err))?;

    if meta.is_dir() {
        overlay_keep_files(&resolved, &stage_dir, keep)?;
        return Ok(stage_dir);
    }
    if !meta.is_file() {
        drop(remove_tree_force(&stage_dir));
        return Err(Error::Usage(format!(
            "nanoclimb-eval candidate path must be a regular file or directory: {}",
            resolved.display()
        )));
    }
    if keep.len() == 1 {
        let rel = validate_keep_path(&keep[0])?;
        let dst = stage_dir.join(&rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| Error::io("create candidate parent dir", parent, err))?;
        }
        fs::copy(&resolved, &dst)
            .map_err(|err| Error::io("stage single-file candidate", &dst, err))?;
        return Ok(stage_dir);
    }

    // Multi-file submission: overlay `work_dir` first and replace the matching `keep` filename.
    overlay_keep_files(work_dir, &stage_dir, keep)?;
    let cand_name = resolved.file_name();
    let matching: Vec<PathBuf> = keep
        .iter()
        .filter_map(|k| validate_keep_path(k).ok())
        .filter(|rel| rel.file_name() == cand_name)
        .collect();
    let [target_rel] = matching.as_slice() else {
        drop(remove_tree_force(&stage_dir));
        return Err(Error::Usage(format!(
            "multi-file submission ({}) requires `nanoclimb-eval <dir>` or a file matching one keep basename",
            keep.join(", ")
        )));
    };
    let dst = stage_dir.join(target_rel);
    fs::copy(&resolved, &dst).map_err(|err| Error::io("stage matched keep file", &dst, err))?;
    Ok(stage_dir)
}

pub(crate) fn read_eval_events(leg_root: &Path) -> Vec<LoggedEvalEvent> {
    let Ok(text) = fs::read_to_string(leg_root.join("eval_events.jsonl")) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|line| serde_json::from_str::<LoggedEvalEvent>(line.trim()).ok())
        .collect()
}

pub(crate) fn read_pool_eval_events(state_dir: &Path) -> Vec<PoolEvalEvent> {
    let Ok(text) = fs::read_to_string(state_dir.join("eval_events.jsonl")) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|line| serde_json::from_str::<PoolEvalEvent>(line.trim()).ok())
        .collect()
}

fn append_eval_event(
    leg_root: &Path,
    spec: &WorkerEvalSpec,
    score: f64,
    improved: bool,
    heldout_passed: Option<bool>,
    failed: bool,
) {
    let elapsed_secs = (spec.started_unix_ms > 0).then(|| {
        let elapsed_ms = current_unix_ms().saturating_sub(spec.started_unix_ms);
        #[expect(
            clippy::cast_precision_loss,
            reason = "unix milliseconds delta converted to f64 seconds for display"
        )]
        let secs = (elapsed_ms as f64) / 1_000.0;
        secs
    });
    let path = leg_root.join("eval_events.jsonl");
    if let Ok(mut bytes) = serde_json::to_vec(&LoggedEvalEvent {
        score,
        improved,
        elapsed_secs,
        heldout_passed,
        failed,
    }) && let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path)
    {
        bytes.push(b'\n');
        drop(file.write_all(&bytes));
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal pool telemetry writer taking explicit eval outcome fields"
)]
fn append_pool_eval_event(
    pl: &PoolEvalLogger,
    spec: &WorkerEvalSpec,
    score: f64,
    improved_leg: bool,
    eval_duration_ms: u64,
    heldout_passed: Option<bool>,
    heldout_score: Option<f64>,
    eval_failed: bool,
) {
    let now_ms = current_unix_ms();
    let leg_elapsed_secs = (spec.started_unix_ms > 0).then(|| {
        let elapsed_ms = now_ms.saturating_sub(spec.started_unix_ms);
        #[expect(
            clippy::cast_precision_loss,
            reason = "unix milliseconds delta converted to f64 seconds for telemetry"
        )]
        let secs = (elapsed_ms as f64) / 1_000.0;
        secs
    });
    let (committed_nano, slot_nano, total_nano) = pl.live_budget.as_ref().map_or((0, 0, 0), |lb| {
        (
            lb.committed_nano(),
            lb.slot_inflight(pl.slot_idx),
            lb.total_live_nano(),
        )
    });
    let event = PoolEvalEvent {
        unix_ms: now_ms,
        leg: pl.leg,
        island: pl.island,
        score,
        improved_leg,
        eval_duration_ms,
        leg_elapsed_secs,
        pool_committed_usd: NanoUsd::from_nano(committed_nano),
        slot_inflight_usd: NanoUsd::from_nano(slot_nano),
        pool_live_usd: NanoUsd::from_nano(total_nano),
        heldout_passed,
        heldout_score,
        eval_failed,
    };
    let _guard = pl
        .write_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Ok(mut bytes) = serde_json::to_vec(&event)
        && let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&pl.path)
    {
        bytes.push(b'\n');
        drop(file.write_all(&bytes));
    }
}

fn leg_score_beats_existing(
    leg_root: &Path,
    spec: &WorkerEvalSpec,
    policy: &HostEvalPolicy,
    score: f64,
) -> bool {
    let score_path = leg_root.join("best_score.json");
    match fs::read(&score_path) {
        Ok(bytes) => serde_json::from_slice::<SavedScore>(&bytes).map_or(true, |prev| {
            spec.direction.is_better_with_floor(
                score,
                prev.score,
                policy.min_abs_delta,
                policy.min_rel_delta,
            )
        }),
        Err(_) => spec.starting_score.is_none_or(|start| {
            spec.direction.is_better_with_floor(
                score,
                start,
                policy.min_abs_delta,
                policy.min_rel_delta,
            )
        }),
    }
}

fn maybe_checkpoint_leg_best(
    leg_root: &Path,
    work_dir: &Path,
    spec: &WorkerEvalSpec,
    policy: &HostEvalPolicy,
    score: f64,
) -> Result<bool> {
    if !leg_score_beats_existing(leg_root, spec, policy, score) {
        return Ok(false);
    }
    let score_path = leg_root.join("best_score.json");
    let best_dir = leg_root.join("best_candidate");
    fs::create_dir_all(&best_dir)
        .map_err(|err| Error::io("create leg best_candidate dir", &best_dir, err))?;
    overlay_keep_files(work_dir, &best_dir, &spec.keep)?;
    write_json_atomic(&score_path, &SavedScore { score })?;
    Ok(true)
}

pub(crate) struct LegCheckpointLock {
    path: PathBuf,
}

impl Drop for LegCheckpointLock {
    fn drop(&mut self) {
        drop(fs::remove_file(&self.path));
    }
}

pub(crate) fn acquire_leg_checkpoint_lock(leg_root: &Path) -> Option<LegCheckpointLock> {
    let lock_path = leg_root.join(".checkpoint.lock");
    for _ in 0..400 {
        if OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
            .is_ok()
        {
            return Some(LegCheckpointLock { path: lock_path });
        }
        if let Ok(meta) = fs::metadata(&lock_path)
            && let Ok(modified) = meta.modified()
            && modified
                .elapsed()
                .is_ok_and(|age| age > Duration::from_secs(15))
        {
            drop(fs::remove_file(&lock_path));
            continue;
        }
        thread::sleep(Duration::from_millis(10));
    }
    None
}
