use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use serde::Deserialize;

use crate::{
    agent::{AgentTurnRequest, run_agent_turn},
    cost::NanoUsd,
    error::{Error, Result},
    eval::{evaluate_clean_with_gate, set_executable, verify_heldout_clean},
    plan::{Direction, Plan},
    referee::extract_json_object,
    workspace::{
        copy_clean_tree, copy_clean_tree_with_excludes, overlay_keep_files, remove_tree_force,
        stage_isolated_agent_home, validate_keep_path, write_json_atomic,
    },
};

const SETUP_JSON_FILE: &str = "nanoclimb_setup.json";
const SETUP_EVAL_SCRIPT: &str = "nanoclimb_eval.sh";
const SETUP_TIMEOUT_SECS: u64 = 1_800;

#[derive(Clone, Debug)]
pub(crate) struct SetupOptions<'a> {
    pub(crate) workspace: &'a Path,
    pub(crate) state_dir: &'a Path,
    pub(crate) nc_bin: &'a Path,
    pub(crate) goal: Option<&'a str>,
    pub(crate) keep_override: &'a [String],
    pub(crate) eval_override: Option<&'a str>,
    pub(crate) heldout_eval_override: Option<&'a str>,
    pub(crate) heldout_timeout_secs: Option<u64>,
    pub(crate) min_abs_delta: f64,
    pub(crate) min_rel_delta: f64,
    pub(crate) max_keep_bytes: Option<u64>,
    pub(crate) exclude: &'a [String],
    pub(crate) direction_override: Option<Direction>,
    pub(crate) unit_override: Option<&'a str>,
    pub(crate) hint_first_leg_override: Option<bool>,
    pub(crate) model: Option<&'a str>,
    pub(crate) thinking: Option<&'a str>,
    pub(crate) extra_nc_args: &'a [String],
    pub(crate) leg_budget_usd: NanoUsd,
    pub(crate) total_budget_usd: Option<NanoUsd>,
    pub(crate) setup_budget_cap: Option<NanoUsd>,
    pub(crate) eval_timeout_secs: u64,
}

#[derive(Debug, Deserialize)]
struct RawSetupOutput {
    #[serde(default)]
    goal: String,
    #[serde(default)]
    keep: Vec<String>,
    #[serde(default)]
    direction: Option<Direction>,
    #[serde(default)]
    unit: String,
    #[serde(default)]
    hint_first_leg: bool,
    #[serde(default)]
    rationale: String,
}

pub(crate) fn initialize_research_plan(
    opts: &SetupOptions<'_>,
    err_out: &mut dyn Write,
) -> Result<(Plan, NanoUsd)> {
    for keep_path in opts.keep_override {
        validate_keep_path(keep_path)?;
    }
    let base_dir = opts.state_dir.join("base");
    let scratch_dir = opts.state_dir.join("scratch");
    remove_tree_force(&base_dir)?;
    copy_clean_tree_with_excludes(
        opts.workspace,
        &base_dir,
        Some(opts.state_dir),
        opts.exclude,
        true,
    )?;

    // Fast deterministic path: when keep, eval, and direction are all explicitly fixed, skip
    // spawning a Setup Agent altogether so zero agent-written benchmark code is ever introduced.
    if !opts.keep_override.is_empty()
        && let Some(eval_cmd) = opts.eval_override.filter(|cmd| !cmd.trim().is_empty())
        && let Some(direction) = opts.direction_override
    {
        return initialize_deterministic_plan(
            opts,
            &base_dir,
            &scratch_dir,
            eval_cmd.trim(),
            direction,
            err_out,
        );
    }

    let setup_work = scratch_dir.join("setup-work");
    let setup_home_dir = scratch_dir.join("setup-home");
    remove_tree_force(&setup_work)?;
    copy_clean_tree(&base_dir, &setup_work, None)?;
    let isolated_home = stage_isolated_agent_home(&setup_home_dir)?;

    writeln!(
        err_out,
        "nanoclimb: running setup agent to identify submission file(s) and existing test command..."
    )
    .map_err(|err| Error::io("write setup status", Path::new("stderr"), err))?;

    let prompt = build_setup_prompt(opts);
    let log_path = opts.state_dir.join("logs").join("setup.jsonl");
    drop(fs::remove_file(&log_path));
    let mut req = AgentTurnRequest {
        nc_bin: opts.nc_bin,
        work_dir: &setup_work,
        isolated_home: Some(&isolated_home),
        worker_slot: None,
        prompt: &prompt,
        model: opts.model,
        thinking: opts.thinking,
        ephemeral: true,
        resume_session_id: None,
        extra_nc_args: opts.extra_nc_args,
        extra_path_dir: None,
        prior_cost: NanoUsd::ZERO,
        cost_cap: opts.setup_budget_cap,
        pool_budget: None,
        timeout_secs: SETUP_TIMEOUT_SECS,
        event_log_path: Some(&log_path),
        referee_hook: None,
    };
    let turn = run_agent_turn(&mut req);
    drop(remove_tree_force(&setup_home_dir));
    let turn = match turn {
        Ok(done) => done,
        Err(err) => {
            drop(remove_tree_force(&setup_work));
            return Err(err);
        }
    };
    let setup_cost = turn.telemetry.cost();
    let finalized = finalize_setup_artifacts(opts, &base_dir, &scratch_dir, &setup_work, &turn);
    drop(remove_tree_force(&setup_work));
    let plan = finalized?;
    plan.validate()?;
    persist_initialized_state(opts.state_dir, &base_dir, &plan, true)?;
    Ok((plan, setup_cost))
}

fn initialize_deterministic_plan(
    opts: &SetupOptions<'_>,
    base_dir: &Path,
    scratch_dir: &Path,
    eval_command: &str,
    direction: Direction,
    err_out: &mut dyn Write,
) -> Result<(Plan, NanoUsd)> {
    writeln!(
        err_out,
        "nanoclimb: deterministic init using fixed keep={:?}, direction={direction}, and immutable eval command...",
        opts.keep_override
    )
    .map_err(|err| Error::io("write deterministic setup status", Path::new("stderr"), err))?;
    let baseline = evaluate_clean_with_gate(
        base_dir,
        base_dir,
        opts.keep_override,
        eval_command,
        &scratch_dir.join("verify"),
        opts.eval_timeout_secs,
        opts.max_keep_bytes,
        None,
        None,
    )?;
    let heldout_eval_command = opts
        .heldout_eval_override
        .map(str::trim)
        .filter(|cmd| !cmd.is_empty())
        .map(str::to_owned);
    if let Some(ref heldout_cmd) = heldout_eval_command {
        let heldout_timeout = opts.heldout_timeout_secs.unwrap_or(opts.eval_timeout_secs);
        let ho = verify_heldout_clean(
            base_dir,
            base_dir,
            opts.keep_override,
            heldout_cmd,
            &scratch_dir.join("verify-heldout"),
            heldout_timeout,
            None,
            None,
        )?;
        if !ho.passed {
            return Err(Error::EvalFailed {
                code: None,
                detail: "baseline submission failed --heldout-eval verification".to_owned(),
            });
        }
    }
    let goal = opts
        .goal
        .filter(|text| !text.trim().is_empty())
        .map_or_else(
            || format!("{} {}", direction.as_str(), opts.keep_override.join(", ")),
            |text| text.trim().to_owned(),
        );
    let plan = Plan {
        goal,
        keep: opts.keep_override.to_vec(),
        eval_command: eval_command.to_owned(),
        heldout_eval_command,
        heldout_timeout_secs: opts.heldout_timeout_secs,
        direction,
        unit: opts.unit_override.unwrap_or("").trim().to_owned(),
        baseline_score: baseline.score,
        min_abs_delta: opts.min_abs_delta,
        min_rel_delta: opts.min_rel_delta,
        max_keep_bytes: opts.max_keep_bytes,
        exclude: opts.exclude.to_vec(),
        hint_first_leg: opts.hint_first_leg_override.unwrap_or(false),
        targets: Vec::new(),
        rationale:
            "Deterministic ground-truth evaluator setup (zero agent-authored proxy scripts)."
                .to_owned(),
        leg_budget_usd: opts.leg_budget_usd,
        total_budget_usd: opts.total_budget_usd,
        eval_timeout_secs: opts.eval_timeout_secs,
    };
    plan.validate()?;
    persist_initialized_state(opts.state_dir, base_dir, &plan, false)?;
    Ok((plan, NanoUsd::ZERO))
}

fn finalize_setup_artifacts(
    opts: &SetupOptions<'_>,
    base_dir: &Path,
    scratch_dir: &Path,
    setup_work: &Path,
    turn: &crate::agent::AgentTurnOutcome,
) -> Result<Plan> {
    let raw = read_raw_setup(setup_work, turn.telemetry.assistant_text()).map_err(|err| {
        if let Some(run_err) = turn.telemetry.run_error() {
            Error::AgentFailed {
                phase: "setup",
                detail: format!("{run_err} ({err})"),
            }
        } else if turn.exit_code.is_some_and(|code| code != 0) || !turn.stderr_tail.is_empty() {
            Error::AgentFailed {
                phase: "setup",
                detail: format!("exit {:?}: {} ({err})", turn.exit_code, turn.stderr_tail),
            }
        } else {
            err
        }
    })?;
    let keep = if opts.keep_override.is_empty() {
        raw.keep
    } else {
        opts.keep_override.to_vec()
    };
    if keep.is_empty() {
        return Err(Error::PlanInvalid(
            "setup agent returned an empty `keep` submission file list".to_owned(),
        ));
    }
    let direction = opts
        .direction_override
        .or(raw.direction)
        .ok_or_else(|| Error::PlanInvalid("setup agent omitted `direction`".to_owned()))?;
    let eval_command = install_judge_command(opts, setup_work)?;
    let baseline = evaluate_clean_with_gate(
        base_dir,
        base_dir,
        &keep,
        &eval_command,
        &scratch_dir.join("verify"),
        opts.eval_timeout_secs,
        opts.max_keep_bytes,
        None,
        None,
    )?;
    let heldout_eval_command = opts
        .heldout_eval_override
        .map(str::trim)
        .filter(|cmd| !cmd.is_empty())
        .map(str::to_owned);
    if let Some(ref heldout_cmd) = heldout_eval_command {
        let heldout_timeout = opts.heldout_timeout_secs.unwrap_or(opts.eval_timeout_secs);
        let ho = verify_heldout_clean(
            base_dir,
            base_dir,
            &keep,
            heldout_cmd,
            &scratch_dir.join("verify-heldout"),
            heldout_timeout,
            None,
            None,
        )?;
        if !ho.passed {
            return Err(Error::EvalFailed {
                code: None,
                detail: "baseline submission failed --heldout-eval verification".to_owned(),
            });
        }
    }
    let goal = opts
        .goal
        .filter(|text| !text.trim().is_empty())
        .map_or_else(|| raw.goal.trim().to_owned(), |text| text.trim().to_owned());
    let unit = opts
        .unit_override
        .map_or_else(|| raw.unit.trim().to_owned(), |u| u.trim().to_owned());
    Ok(Plan {
        goal: if goal.is_empty() {
            format!("{} {}", direction.as_str(), keep.join(", "))
        } else {
            goal
        },
        keep,
        eval_command,
        heldout_eval_command,
        heldout_timeout_secs: opts.heldout_timeout_secs,
        direction,
        unit,
        baseline_score: baseline.score,
        min_abs_delta: opts.min_abs_delta,
        min_rel_delta: opts.min_rel_delta,
        max_keep_bytes: opts.max_keep_bytes,
        exclude: opts.exclude.to_vec(),
        hint_first_leg: opts.hint_first_leg_override.unwrap_or(raw.hint_first_leg),
        targets: Vec::new(),
        rationale: raw.rationale.trim().to_owned(),
        leg_budget_usd: opts.leg_budget_usd,
        total_budget_usd: opts.total_budget_usd,
        eval_timeout_secs: opts.eval_timeout_secs,
    })
}

fn install_judge_command(opts: &SetupOptions<'_>, setup_work: &Path) -> Result<String> {
    if let Some(explicit) = opts.eval_override.filter(|cmd| !cmd.trim().is_empty()) {
        return Ok(explicit.trim().to_owned());
    }
    let generated = setup_work.join(SETUP_EVAL_SCRIPT);
    if !generated.is_file() {
        return Err(Error::AgentFailed {
            phase: "setup",
            detail: format!("setup agent did not write {SETUP_EVAL_SCRIPT}"),
        });
    }
    let judge_dir = opts.state_dir.join("judge");
    remove_tree_force(&judge_dir)?;
    fs::create_dir_all(&judge_dir)
        .map_err(|err| Error::io("create judge directory", &judge_dir, err))?;
    let dest = judge_dir.join("eval.sh");
    fs::copy(&generated, &dest).map_err(|err| Error::io("copy judge script", &dest, err))?;
    set_executable(&dest)?;
    set_readonly_executable(&dest);
    let abs_dest = fs::canonicalize(&dest)
        .map_err(|err| Error::io("canonicalize judge script", &dest, err))?;
    Ok(format!(
        "/bin/sh '{}'",
        abs_dest.to_string_lossy().replace('\'', "'\\''")
    ))
}

#[cfg(unix)]
fn set_readonly_executable(path: &Path) {
    use std::os::unix::fs::PermissionsExt as _;
    drop(fs::set_permissions(path, fs::Permissions::from_mode(0o555)));
}

#[cfg(not(unix))]
fn set_readonly_executable(_path: &Path) {}

fn read_raw_setup(setup_work: &Path, assistant_text: &str) -> Result<RawSetupOutput> {
    let file_path = setup_work.join(SETUP_JSON_FILE);
    if let Ok(bytes) = fs::read(&file_path) {
        return serde_json::from_slice(&bytes)
            .map_err(|err| Error::json("parse nanoclimb_setup.json", err));
    }
    extract_json_object(assistant_text).ok_or_else(|| Error::AgentFailed {
        phase: "setup",
        detail: format!("setup agent did not write {SETUP_JSON_FILE}"),
    })
}

fn persist_initialized_state(
    state_dir: &Path,
    base_dir: &Path,
    plan: &Plan,
    preserve_setup_log: bool,
) -> Result<()> {
    remove_tree_force(&state_dir.join("islands"))?;
    remove_tree_force(&state_dir.join("scratch"))?;
    remove_tree_force(&state_dir.join("history.jsonl"))?;
    let logs_dir = state_dir.join("logs");
    if preserve_setup_log {
        if let Ok(entries) = fs::read_dir(&logs_dir) {
            for entry in entries.flatten() {
                if entry.file_name().as_os_str() != "setup.jsonl" {
                    drop(remove_tree_force(&entry.path()));
                }
            }
        }
    } else {
        remove_tree_force(&logs_dir)?;
    }
    let best_dir = state_dir.join("best");
    remove_tree_force(&best_dir)?;
    fs::create_dir_all(&best_dir)
        .map_err(|err| Error::io("create best directory", &best_dir, err))?;
    overlay_keep_files(base_dir, &best_dir, &plan.keep)?;
    write_json_atomic(&state_dir.join("plan.json"), plan)
}

fn build_setup_prompt(opts: &SetupOptions<'_>) -> String {
    let goal_line = opts.goal.map_or_else(
        || {
            "User goal: infer the primary quantitative optimization objective \
             from this repository."
                .to_owned()
        },
        |goal| format!("User goal: {goal}"),
    );
    let keep_line = if opts.keep_override.is_empty() {
        "Identify the minimal relative file path(s) that constitute a standalone submission \
         (`keep`). Everything else in the workspace will be deleted between runs."
            .to_owned()
    } else {
        format!(
            "Submission files (`keep`) are fixed to: {:?}.",
            opts.keep_override
        )
    };
    let eval_line = opts.eval_override.map_or_else(
        || {
            format!(
                "Write a thin POSIX shell wrapper `{SETUP_EVAL_SCRIPT}` in the repo root that \
                 runs the repository's EXISTING official test/evaluation command unmodified \
                 (exiting non-zero on any failure) and prints `SCORE: <number>` as its final \
                 stdout line. IMPORTANT: NEVER invent a custom proxy metric, subsampled seed set, \
                 or simplified benchmark — strictly wrap the repository's real ground-truth \
                 validator. Run `sh {SETUP_EVAL_SCRIPT}` once right now to verify it exits 0."
            )
        },
        |cmd| {
            format!(
                "Evaluator command is fixed to `{cmd}`. Run it once right now to verify it exits \
                 0 and prints a numeric score, and do not modify immutable tests."
            )
        },
    );
    let dir_line = opts.direction_override.map_or_else(
        || "Determine whether the metric direction is `\"minimize\"` or `\"maximize\"`.".to_owned(),
        |dir| format!("Metric direction is fixed to `\"{}\"`.", dir.as_str()),
    );
    format!(
        "You are the Setup Agent preparing an automated multi-session optimization harness \
         for this repository.\n\n\
         {goal_line}\n\
         - {keep_line}\n\
         - {eval_line}\n\
         - {dir_line}\n\
         - Check whether the current submission is an unoptimized starter/reference template \
           (`\"hint_first_leg\": false` so session 1 explores freely without anchoring) or an \
           already-optimized checkpoint (`\"hint_first_leg\": true` so session 1 gets an immediate \
           stretch goal).\n\n\
         Write `{SETUP_JSON_FILE}` in the workspace root with this exact JSON structure:\n\
         ```json\n\
         {{\n  \
           \"goal\": \"concise 1-sentence objective\",\n  \
           \"keep\": [\"path/to/submission_file\"],\n  \
           \"direction\": \"minimize\",\n  \
           \"unit\": \"metric unit name\",\n  \
           \"hint_first_leg\": false,\n  \
           \"rationale\": \"1 sentence naming the official evaluator wrapped and baseline state\"\n\
         }}\n\
         ```\n\
         Do not modify source or test files other than creating `{SETUP_EVAL_SCRIPT}` \
         (when needed) and `{SETUP_JSON_FILE}`."
    )
}

pub(crate) fn load_plan(state_dir: &Path) -> Result<Plan> {
    let path: PathBuf = state_dir.join("plan.json");
    let bytes = fs::read(&path).map_err(|err| {
        Error::io(
            "read .nanoclimb/plan.json (run `nanoclimb init` first)",
            &path,
            err,
        )
    })?;
    let plan: Plan =
        serde_json::from_slice(&bytes).map_err(|err| Error::json("parse plan.json", err))?;
    plan.validate()?;
    Ok(plan)
}
