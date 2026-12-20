use std::{
    collections::BTreeMap,
    fs,
    io::{self, BufRead as _, IsTerminal as _, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use serde_json::json;

use crate::{
    agent::resolve_nanocode_binary,
    cost::NanoUsd,
    error::{Error, Result},
    eval::{
        evaluate_clean_with_gate, read_pool_eval_events, run_worker_eval, run_worker_eval_via_ipc,
        verify_heldout_clean,
    },
    plan::{Direction, Plan, SwarmMode, TargetChoice, format_score},
    referee::{DEFAULT_REFEREE_THINKING, DEFAULT_REFEREE_WALL_INTERVAL_SECS},
    runner::{
        RunOptions, RunState, default_base_threshold, load_or_init_state, run_research_loop,
        unit_pad,
    },
    setup::{SetupOptions, initialize_research_plan, load_plan},
    workspace::write_json_atomic,
};

const DEFAULT_LEG_SAFETY_USD: &str = "45";
const DEFAULT_SOLO_LEGS: u32 = 5;
const DEFAULT_EVAL_TIMEOUT_SECS: u64 = 300;
const DEFAULT_LEG_TIMEOUT_SECS: u64 = 7_200;

const BOOLEAN_FLAGS: [&str; 16] = [
    "help",
    "version",
    "yes",
    "no-apply",
    "reinit",
    "best",
    "min",
    "max",
    "no-referee",
    "hint-first-leg",
    "direct-tools",
    "code-mode",
    "no-codesign",
    "codesign",
    "eval-serial",
    "heldout",
];

const VERSION_BANNER: &str = concat!("nanoclimb ", env!("CARGO_PKG_VERSION"));

const HELP: &str = "\
nanoclimb: automated clean-reset & parallel swarm optimization runner for nanocode

usage:
  nanoclimb [OPTIONS] [GOAL...]         setup (if needed) and run dynamic clean-reset legs
  nanoclimb init [OPTIONS] [GOAL...]    initialize .nanoclimb/plan.json (deterministic when --keep/--eval/--min|max given)
  nanoclimb run [OPTIONS]               run single-agent or multi-worker swarm legs from .nanoclimb/plan.json
  nanoclimb eval [OPTIONS]              evaluate workspace (or --best) submission in a clean copy
  nanoclimb status [OPTIONS]            print JSON status of incumbent best, slots, and completed legs

options:
  -C, --cd DIR                     workspace root directory (default: .)
      --state-dir DIR              harness state directory (default: <workspace>/.nanoclimb)
      --nc BIN                     nanocode binary path (default: $NANOCLIMB_NC, nanocode, or nc)
      --model MODEL                worker/referee/hint model (repeatable to round-robin across legs)
      --setup-model MODEL          model for the upfront Setup Agent if needed (default: first --model)
      --thinking LEVEL             thinking level forwarded to worker nanocode exec
      --referee-thinking LVL       thinking level for stateless referee & stretch-hint calls (default: medium)
      --direct-tools               offer Edit,Write,Read,Bash directly (enabled by default)
      --code-mode                  use nanocode JS Code-Mode instead of direct native tools
      --no-codesign                strip one-shot SWE prompt & wrap-up nudges in nanocode exec (enabled by default)
      --codesign                   keep nanocode's default codesign prompt & finish-check additions
      --nc-arg ARG                 extra flag forwarded to nanocode exec (repeatable)
      --workers N                  parallel worker slots (default: 1; >1 runs asynchronous greedy swarm)
      --eval-concurrency N         max concurrent clean evaluations across workers (default: 0=unlimited; 1=serial)
      --eval-serial                shorthand for --eval-concurrency 1 (exclusive GPU / hardware-timing evals)
      --swarm-mode MODE            swarm topology: greedy (default, shared global best) or isolated (independent chains)
      --seed-dir DIR               verify and initialize slot lineages from directory containing keep file(s) (repeatable)
      --budget-usd USD             total USD cap across all legs (saved to plan.json; hot-editable mid-run without restart)
      --leg-usd USD                per-leg outer safety USD ceiling (default: 45; referee resets earlier on plateau)
      --legs N                     optional cap on number of legs to launch
      --plateau-threshold N        Two-Gate referee confidence bar 0..100 (default: 80; stalls add +10% context headroom)
      --referee-interval-secs SECS max wall-clock seconds between referee checks on quiet sleep loops (default: 720; 0=off)
      --context-window TOKENS      override model context window for +5% referee check cadence
      --no-referee                 disable live Two-Gate referee checks (run fixed --leg-usd legs)
      --keep PATH                  fix submission file path (repeatable; skips Setup Agent when combined with --eval & --min/--max)
      --eval CMD                   fix read-only evaluator command
      --heldout-eval CMD           host-only opaque promotion gate command (exit 0=pass; never shown to workers)
      --heldout-timeout SECS       per-heldout-evaluation timeout in seconds (default: --eval-timeout)
      --min-abs-delta FLOAT        minimum absolute score improvement required to promote (default: 0; floor 1e-9)
      --min-rel-delta FLOAT        minimum relative score improvement fraction required to promote (e.g. 0.003 for 0.3%)
      --max-keep-bytes N           reject submissions whose combined keep file size exceeds N bytes
      --exclude PAT                extra relative path or glob pattern excluded from workspace snapshot (repeatable; .gitignore honored automatically)
      --direction DIR              fix minimize or maximize (also --min or --max)
      --unit NAME                  metric unit label (e.g., cycles, avgEdge)
      --hint-first-leg             generate a stretch target on leg 1 as well (useful when starting from pre-optimized seeds)
      --eval-timeout SECS          per-evaluation timeout in seconds (default: 300)
      --leg-timeout SECS           per-leg wall-clock safety limit in seconds (default: 7200)
      --heldout                    for `nanoclimb eval`: also run --heldout-eval and report heldout_passed
      --no-apply                   do not copy new record submissions back into workspace
      --reinit                     re-initialize .nanoclimb/plan.json even if it already exists
  -y, --yes                        start optimization legs immediately after setup without prompting
  -V, --version                    print version banner
  -h, --help                       print this help text";

#[derive(Debug, Default)]
struct ParsedArgs {
    flags: BTreeMap<String, Vec<String>>,
    bools: BTreeMap<String, bool>,
    words: Vec<String>,
}

impl ParsedArgs {
    fn parse<I: IntoIterator<Item = String>>(args: I) -> Result<Self> {
        let mut parsed = Self::default();
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            if arg == "--" {
                parsed.words.extend(iter);
                break;
            }
            if matches!(arg.as_str(), "-h" | "--help") {
                parsed.bools.insert("help".to_owned(), true);
            } else if matches!(arg.as_str(), "-V" | "--version") {
                parsed.bools.insert("version".to_owned(), true);
            } else if arg == "-y" {
                parsed.bools.insert("yes".to_owned(), true);
            } else if arg == "-C" {
                let val = iter
                    .next()
                    .ok_or_else(|| Error::Usage("-C requires a directory".to_owned()))?;
                parsed.flags.entry("cd".to_owned()).or_default().push(val);
            } else if let Some(rest) = arg.strip_prefix("--") {
                parsed.parse_long_flag(rest, &mut iter)?;
            } else {
                parsed.words.push(arg);
            }
        }
        Ok(parsed)
    }

    fn parse_long_flag(
        &mut self,
        rest: &str,
        iter: &mut impl Iterator<Item = String>,
    ) -> Result<()> {
        if let Some((name, inline_val)) = rest.split_once('=') {
            if BOOLEAN_FLAGS.contains(&name) {
                return Err(Error::Usage(format!("--{name} takes no value")));
            }
            self.flags
                .entry(name.to_owned())
                .or_default()
                .push(inline_val.to_owned());
            return Ok(());
        }
        if BOOLEAN_FLAGS.contains(&rest) {
            self.bools.insert(rest.to_owned(), true);
            return Ok(());
        }
        let value = iter
            .next()
            .ok_or_else(|| Error::Usage(format!("--{rest} requires a value")))?;
        self.flags.entry(rest.to_owned()).or_default().push(value);
        Ok(())
    }

    fn allow(&self, allowed_flags: &[&str], allowed_bools: &[&str]) -> Result<()> {
        for key in self.flags.keys() {
            if !allowed_flags.contains(&key.as_str()) {
                return Err(Error::Usage(format!(
                    "unknown or unsupported option --{key}; see nanoclimb --help"
                )));
            }
        }
        for key in self.bools.keys() {
            if key != "help" && key != "version" && !allowed_bools.contains(&key.as_str()) {
                return Err(Error::Usage(format!(
                    "option --{key} is not supported for this subcommand; see nanoclimb --help"
                )));
            }
        }
        Ok(())
    }

    fn flag(&self, name: &str) -> bool {
        self.bools.get(name).copied().unwrap_or(false)
    }

    fn one(&self, name: &str) -> Result<Option<String>> {
        match self.flags.get(name).map(Vec::as_slice) {
            None => Ok(None),
            Some([single]) => Ok(Some(single.clone())),
            Some(_) => Err(Error::Usage(format!("--{name} given more than once"))),
        }
    }

    fn many(&self, name: &str) -> Vec<String> {
        self.flags.get(name).cloned().unwrap_or_default()
    }

    fn parse_u64(&self, name: &str, default: u64) -> Result<u64> {
        match self.one(name)? {
            None => Ok(default),
            Some(raw) => raw
                .parse::<u64>()
                .map_err(|err| Error::Usage(format!("--{name} {raw:?}: {err}"))),
        }
    }

    fn parse_opt_u64(&self, name: &str) -> Result<Option<u64>> {
        self.one(name)?
            .map(|raw| {
                raw.parse::<u64>()
                    .map_err(|err| Error::Usage(format!("--{name} {raw:?}: {err}")))
            })
            .transpose()
    }

    fn parse_u32(&self, name: &str) -> Result<Option<u32>> {
        self.one(name)?
            .map(|raw| {
                raw.parse::<u32>()
                    .map_err(|err| Error::Usage(format!("--{name} {raw:?}: {err}")))
            })
            .transpose()
    }

    fn parse_non_negative_f64(&self, name: &str) -> Result<Option<f64>> {
        let Some(raw) = self.one(name)? else {
            return Ok(None);
        };
        let parsed = raw
            .parse::<f64>()
            .map_err(|err| Error::Usage(format!("--{name} {raw:?}: {err}")))?;
        if !parsed.is_finite() || parsed < 0.0 {
            return Err(Error::Usage(format!(
                "--{name} must be a finite number >= 0, got {raw:?}"
            )));
        }
        Ok(Some(parsed))
    }

    fn parse_eval_concurrency(&self) -> Result<usize> {
        let explicit = self.parse_u32("eval-concurrency")?;
        if self.flag("eval-serial") {
            if let Some(n) = explicit
                && n != 1
            {
                return Err(Error::Usage(
                    "cannot combine --eval-serial with --eval-concurrency != 1".to_owned(),
                ));
            }
            return Ok(1);
        }
        Ok(usize::try_from(explicit.unwrap_or(0)).unwrap_or(0))
    }

    fn parse_u8_range(&self, name: &str, default: u8, max_val: u8) -> Result<u8> {
        let Some(raw) = self.one(name)? else {
            return Ok(default);
        };
        let parsed = raw
            .parse::<u8>()
            .map_err(|err| Error::Usage(format!("--{name} {raw:?}: {err}")))?;
        if parsed > max_val {
            return Err(Error::Usage(format!(
                "--{name} must be between 0 and {max_val}, got {parsed}"
            )));
        }
        Ok(parsed)
    }

    fn direction_override(&self) -> Result<Option<Direction>> {
        if self.flag("min") && self.flag("max") {
            return Err(Error::Usage("cannot set both --min and --max".to_owned()));
        }
        if let Some(explicit) = self.one("direction")? {
            return Direction::parse(&explicit).map(Some);
        }
        if self.flag("min") {
            return Ok(Some(Direction::Minimize));
        }
        if self.flag("max") {
            return Ok(Some(Direction::Maximize));
        }
        Ok(None)
    }

    fn collect_nc_args(&self) -> Result<Vec<String>> {
        if self.flag("direct-tools") && self.flag("code-mode") {
            return Err(Error::Usage(
                "cannot set both --direct-tools and --code-mode".to_owned(),
            ));
        }
        if self.flag("no-codesign") && self.flag("codesign") {
            return Err(Error::Usage(
                "cannot set both --no-codesign and --codesign".to_owned(),
            ));
        }
        let mut args = self.many("nc-arg");
        let already_sets_direct = args
            .iter()
            .any(|arg| arg == "--direct-tools" || arg.starts_with("--direct-tools="));
        if !self.flag("code-mode") && !already_sets_direct {
            args.push("--direct-tools".to_owned());
            args.push("Edit,Write,Read,Bash".to_owned());
        }
        let already_sets_codesign = args.iter().any(|arg| {
            arg == "--no-codesign"
                || arg.starts_with("--no-codesign=")
                || arg == "--codesign"
                || arg.starts_with("--codesign=")
        });
        if !self.flag("codesign") && !already_sets_codesign {
            args.push("--no-codesign".to_owned());
        }
        Ok(args)
    }
}

pub fn main_entry() -> ExitCode {
    let args = std::env::args().skip(1);
    let mut stdout = io::stdout();
    let mut stderr = io::stderr();
    match dispatch(args, &mut stdout, &mut stderr) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            drop(writeln!(stderr, "nanoclimb: {err}"));
            ExitCode::FAILURE
        }
    }
}

/// Parses CLI arguments and executes the requested `nanoclimb` subcommand.
///
/// # Errors
///
/// Returns [`Error`] on invalid flags, failed setup/evaluation, or I/O failures.
pub fn dispatch<I: IntoIterator<Item = String>>(
    args: I,
    out: &mut dyn Write,
    err_out: &mut dyn Write,
) -> Result<()> {
    let parsed = ParsedArgs::parse(args)?;
    if parsed.flag("help") {
        writeln!(out, "{HELP}").map_err(|err| Error::io("write help", Path::new("stdout"), err))?;
        return Ok(());
    }
    if parsed.flag("version") {
        writeln!(out, "{VERSION_BANNER}")
            .map_err(|err| Error::io("write version", Path::new("stdout"), err))?;
        return Ok(());
    }
    let subcmd = parsed.words.first().map(String::as_str);
    match subcmd {
        Some("worker-eval") => cmd_worker_eval(&parsed, out, err_out),
        Some("init") => cmd_init(&parsed, &parsed.words[1..], out, err_out),
        Some("run") => cmd_run(&parsed, err_out),
        Some("eval") => cmd_eval(&parsed, out),
        Some("status") => cmd_status(&parsed, out),
        _ => cmd_auto(&parsed, &parsed.words, out, err_out),
    }
}

fn cmd_worker_eval(
    parsed: &ParsedArgs,
    out: &mut dyn Write,
    err_out: &mut dyn Write,
) -> Result<()> {
    parsed.allow(&["leg-root", "ipc-dir"], &[])?;
    if parsed.words.len() > 2 {
        return Err(Error::Usage(
            "nanoclimb-eval accepts at most one optional candidate path: `nanoclimb-eval [path/to/candidate]`"
                .to_owned(),
        ));
    }
    let candidate_override = parsed.words.get(1).map(Path::new);
    if let Some(ipc_dir) = parsed.one("ipc-dir")? {
        return run_worker_eval_via_ipc(Path::new(&ipc_dir), candidate_override, out, err_out);
    }
    let leg_root = parsed.one("leg-root")?.ok_or_else(|| {
        Error::Usage("worker-eval requires --ipc-dir DIR or --leg-root DIR".to_owned())
    })?;
    run_worker_eval(Path::new(&leg_root), candidate_override, out, err_out)
}

const fn common_allowed_flags() -> &'static [&'static str] {
    &[
        "cd",
        "state-dir",
        "nc",
        "model",
        "setup-model",
        "thinking",
        "referee-thinking",
        "nc-arg",
        "workers",
        "eval-concurrency",
        "swarm-mode",
        "seed-dir",
        "leg-usd",
        "budget-usd",
        "legs",
        "plateau-threshold",
        "referee-interval-secs",
        "context-window",
        "keep",
        "eval",
        "heldout-eval",
        "heldout-timeout",
        "min-abs-delta",
        "min-rel-delta",
        "max-keep-bytes",
        "exclude",
        "direction",
        "unit",
        "eval-timeout",
        "leg-timeout",
    ]
}

const fn init_and_auto_allowed_bools() -> &'static [&'static str] {
    &[
        "yes",
        "no-apply",
        "reinit",
        "min",
        "max",
        "no-referee",
        "hint-first-leg",
        "direct-tools",
        "code-mode",
        "no-codesign",
        "codesign",
        "eval-serial",
    ]
}

const fn run_allowed_bools() -> &'static [&'static str] {
    &[
        "yes",
        "no-apply",
        "no-referee",
        "hint-first-leg",
        "direct-tools",
        "code-mode",
        "no-codesign",
        "codesign",
        "eval-serial",
    ]
}

fn resolve_paths(parsed: &ParsedArgs) -> Result<(PathBuf, PathBuf)> {
    let raw_cd = parsed.one("cd")?.unwrap_or_else(|| ".".to_owned());
    let workspace = fs::canonicalize(&raw_cd)
        .map_err(|err| Error::io("resolve workspace --cd", &raw_cd, err))?;
    let state_dir = match parsed.one("state-dir")? {
        Some(custom) => PathBuf::from(custom),
        None => workspace.join(".nanoclimb"),
    };
    Ok((workspace, state_dir))
}

fn cmd_init(
    parsed: &ParsedArgs,
    goal_words: &[String],
    out: &mut dyn Write,
    err_out: &mut dyn Write,
) -> Result<()> {
    parsed.allow(common_allowed_flags(), init_and_auto_allowed_bools())?;
    let (workspace, state_dir) = resolve_paths(parsed)?;
    let (plan, setup_cost) = execute_setup(parsed, &workspace, &state_dir, goal_words, err_out)?;
    let state = RunState::initial(plan.baseline_score, setup_cost);
    write_json_atomic(&state_dir.join("state.json"), &state)?;
    print_plan_summary(&plan, &state_dir, setup_cost, err_out)?;
    let rendered =
        serde_json::to_string_pretty(&plan).map_err(|err| Error::json("format plan", err))?;
    writeln!(out, "{rendered}").map_err(|err| Error::io("write plan", Path::new("stdout"), err))
}

fn cmd_run(parsed: &ParsedArgs, err_out: &mut dyn Write) -> Result<()> {
    parsed.allow(common_allowed_flags(), run_allowed_bools())?;
    if parsed.words.len() > 1 {
        return Err(Error::Usage(
            "`nanoclimb run` takes no positional arguments; \
             pass GOAL to `init` or default `nanoclimb`"
                .to_owned(),
        ));
    }
    let (workspace, state_dir) = resolve_paths(parsed)?;
    let mut plan = load_plan(&state_dir)?;
    if apply_runtime_plan_overrides(parsed, &mut plan)? {
        plan.validate()?;
        write_json_atomic(&state_dir.join("plan.json"), &plan)?;
    }
    let mut state = load_or_init_state(&state_dir, plan.baseline_score, NanoUsd::ZERO)?;
    execute_legs(parsed, &workspace, &state_dir, &plan, &mut state, err_out)
}

fn apply_runtime_plan_overrides(parsed: &ParsedArgs, plan: &mut Plan) -> Result<bool> {
    let mut plan_changed = false;
    if parsed.flag("hint-first-leg") && !plan.hint_first_leg {
        plan.hint_first_leg = true;
        plan_changed = true;
    }
    if let Some(raw_budget) = parsed.one("budget-usd")? {
        let cap = parse_positive_usd("budget-usd", &raw_budget)?;
        if plan.total_budget_usd != Some(cap) {
            plan.total_budget_usd = Some(cap);
            plan_changed = true;
        }
    }
    if let Some(raw_heldout) = parsed.one("heldout-eval")? {
        let trimmed = raw_heldout.trim().to_owned();
        if trimmed.is_empty() {
            return Err(Error::Usage("--heldout-eval must not be empty".to_owned()));
        }
        if plan.heldout_eval_command.as_deref() != Some(trimmed.as_str()) {
            plan.heldout_eval_command = Some(trimmed);
            plan_changed = true;
        }
    }
    if let Some(heldout_timeout) = parsed.parse_opt_u64("heldout-timeout")? {
        if heldout_timeout == 0 {
            return Err(Error::Usage("--heldout-timeout must be >= 1".to_owned()));
        }
        if plan.heldout_timeout_secs != Some(heldout_timeout) {
            plan.heldout_timeout_secs = Some(heldout_timeout);
            plan_changed = true;
        }
    }
    if let Some(min_abs) = parsed.parse_non_negative_f64("min-abs-delta")?
        && (plan.min_abs_delta - min_abs).abs() > f64::EPSILON
    {
        plan.min_abs_delta = min_abs;
        plan_changed = true;
    }
    if let Some(min_rel) = parsed.parse_non_negative_f64("min-rel-delta")?
        && (plan.min_rel_delta - min_rel).abs() > f64::EPSILON
    {
        plan.min_rel_delta = min_rel;
        plan_changed = true;
    }
    if let Some(max_bytes) = parsed.parse_opt_u64("max-keep-bytes")? {
        if max_bytes == 0 {
            return Err(Error::Usage("--max-keep-bytes must be >= 1".to_owned()));
        }
        if plan.max_keep_bytes != Some(max_bytes) {
            plan.max_keep_bytes = Some(max_bytes);
            plan_changed = true;
        }
    }
    Ok(plan_changed)
}

fn cmd_auto(
    parsed: &ParsedArgs,
    goal_words: &[String],
    _out: &mut dyn Write,
    err_out: &mut dyn Write,
) -> Result<()> {
    parsed.allow(common_allowed_flags(), init_and_auto_allowed_bools())?;
    let (workspace, state_dir) = resolve_paths(parsed)?;
    let plan_exists = state_dir.join("plan.json").is_file();
    let (mut plan, mut state) = if !plan_exists || parsed.flag("reinit") {
        let (plan, setup_cost) =
            execute_setup(parsed, &workspace, &state_dir, goal_words, err_out)?;
        let state = RunState::initial(plan.baseline_score, setup_cost);
        write_json_atomic(&state_dir.join("state.json"), &state)?;
        print_plan_summary(&plan, &state_dir, setup_cost, err_out)?;
        maybe_confirm_interactive(parsed.flag("yes"), err_out)?;
        (plan, state)
    } else {
        let plan = load_plan(&state_dir)?;
        let state = load_or_init_state(&state_dir, plan.baseline_score, NanoUsd::ZERO)?;
        (plan, state)
    };
    if apply_runtime_plan_overrides(parsed, &mut plan)? {
        plan.validate()?;
        write_json_atomic(&state_dir.join("plan.json"), &plan)?;
    }
    execute_legs(parsed, &workspace, &state_dir, &plan, &mut state, err_out)
}

fn execute_setup(
    parsed: &ParsedArgs,
    workspace: &Path,
    state_dir: &Path,
    goal_words: &[String],
    err_out: &mut dyn Write,
) -> Result<(Plan, NanoUsd)> {
    let nc_override = parsed.one("nc")?.map(PathBuf::from);
    let nc_bin = resolve_nanocode_binary(nc_override.as_deref());
    let models = parsed.many("model");
    let setup_model = parsed
        .one("setup-model")?
        .or_else(|| models.first().cloned());
    let thinking = parsed.one("thinking")?;
    let extra_nc_args = parsed.collect_nc_args()?;
    let keep_override = parsed.many("keep");
    let eval_override = parsed.one("eval")?;
    let heldout_eval_override = parsed.one("heldout-eval")?;
    let heldout_timeout_secs = parsed.parse_opt_u64("heldout-timeout")?;
    if heldout_timeout_secs == Some(0) {
        return Err(Error::Usage("--heldout-timeout must be >= 1".to_owned()));
    }
    let min_abs_delta = parsed
        .parse_non_negative_f64("min-abs-delta")?
        .unwrap_or(0.0);
    let min_rel_delta = parsed
        .parse_non_negative_f64("min-rel-delta")?
        .unwrap_or(0.0);
    let max_keep_bytes = parsed.parse_opt_u64("max-keep-bytes")?;
    if max_keep_bytes == Some(0) {
        return Err(Error::Usage("--max-keep-bytes must be >= 1".to_owned()));
    }
    let exclude = parsed.many("exclude");
    let direction_override = parsed.direction_override()?;
    let unit_override = parsed.one("unit")?;
    let hint_first_override = parsed.flag("hint-first-leg").then_some(true);
    let leg_usd_raw = parsed
        .one("leg-usd")?
        .unwrap_or_else(|| DEFAULT_LEG_SAFETY_USD.to_owned());
    let leg_budget_usd = parse_positive_usd("leg-usd", &leg_usd_raw)?;
    let total_budget_cap = parsed
        .one("budget-usd")?
        .map(|raw| parse_positive_usd("budget-usd", &raw))
        .transpose()?;
    let eval_timeout_secs = parsed.parse_u64("eval-timeout", DEFAULT_EVAL_TIMEOUT_SECS)?;
    if eval_timeout_secs == 0 {
        return Err(Error::Usage("--eval-timeout must be >= 1".to_owned()));
    }
    let joined_goal = goal_words.join(" ");
    let goal_opt = (!joined_goal.trim().is_empty()).then_some(joined_goal.trim());

    initialize_research_plan(
        &SetupOptions {
            workspace,
            state_dir,
            nc_bin: &nc_bin,
            goal: goal_opt,
            keep_override: &keep_override,
            eval_override: eval_override.as_deref(),
            heldout_eval_override: heldout_eval_override.as_deref(),
            heldout_timeout_secs,
            min_abs_delta,
            min_rel_delta,
            max_keep_bytes,
            exclude: &exclude,
            direction_override,
            unit_override: unit_override.as_deref(),
            hint_first_leg_override: hint_first_override,
            model: setup_model.as_deref(),
            thinking: thinking.as_deref(),
            extra_nc_args: &extra_nc_args,
            leg_budget_usd,
            total_budget_usd: total_budget_cap,
            setup_budget_cap: total_budget_cap,
            eval_timeout_secs,
        },
        err_out,
    )
}

fn execute_legs(
    parsed: &ParsedArgs,
    workspace: &Path,
    state_dir: &Path,
    plan: &Plan,
    state: &mut RunState,
    err_out: &mut dyn Write,
) -> Result<()> {
    let nc_override = parsed.one("nc")?.map(PathBuf::from);
    let nc_bin = resolve_nanocode_binary(nc_override.as_deref());
    let models = parsed.many("model");
    let thinking = parsed.one("thinking")?;
    let referee_thinking = parsed
        .one("referee-thinking")?
        .unwrap_or_else(|| DEFAULT_REFEREE_THINKING.to_owned());
    let extra_nc_args = parsed.collect_nc_args()?;
    let workers = parsed.parse_u32("workers")?.unwrap_or(1);
    if workers == 0 {
        return Err(Error::Usage("--workers must be at least 1".to_owned()));
    }
    let eval_concurrency = parsed.parse_eval_concurrency()?;
    let swarm_mode = match parsed.one("swarm-mode")? {
        Some(raw) => SwarmMode::parse(&raw)?,
        None => SwarmMode::Greedy,
    };
    let seed_dirs: Vec<PathBuf> = parsed
        .many("seed-dir")
        .into_iter()
        .map(PathBuf::from)
        .collect();
    let leg_budget_override = parsed
        .one("leg-usd")?
        .map(|raw| parse_positive_usd("leg-usd", &raw))
        .transpose()?;
    let total_budget_cap = parsed
        .one("budget-usd")?
        .map(|raw| parse_positive_usd("budget-usd", &raw))
        .transpose()?
        .or(plan.total_budget_usd);
    let explicit_legs = parsed.parse_u32("legs")?;
    if explicit_legs == Some(0) {
        return Err(Error::Usage("--legs must be at least 1".to_owned()));
    }
    let max_legs = match (explicit_legs, total_budget_cap) {
        (Some(n), _) => Some(n),
        (None, Some(_)) => None,
        (None, None) => Some(DEFAULT_SOLO_LEGS.saturating_mul(workers)),
    };
    let base_plateau_threshold =
        parsed.parse_u8_range("plateau-threshold", default_base_threshold(), 100)?;
    let referee_wall_interval_secs =
        parsed.parse_u64("referee-interval-secs", DEFAULT_REFEREE_WALL_INTERVAL_SECS)?;
    let context_window_override = parsed.parse_opt_u64("context-window")?;
    if context_window_override == Some(0) {
        return Err(Error::Usage("--context-window must be >= 1".to_owned()));
    }
    let leg_timeout_secs = parsed.parse_u64("leg-timeout", DEFAULT_LEG_TIMEOUT_SECS)?;
    if leg_timeout_secs == 0 {
        return Err(Error::Usage("--leg-timeout must be >= 1".to_owned()));
    }

    run_research_loop(
        &RunOptions {
            workspace,
            state_dir,
            nc_bin: &nc_bin,
            models: &models,
            thinking: thinking.as_deref(),
            referee_thinking: Some(referee_thinking.as_str()),
            extra_nc_args: &extra_nc_args,
            workers,
            eval_concurrency,
            swarm_mode,
            seed_dirs: &seed_dirs,
            max_legs,
            leg_budget_override,
            total_budget_cap,
            base_plateau_threshold,
            referee_enabled: !parsed.flag("no-referee"),
            referee_wall_interval_secs,
            context_window_override,
            leg_timeout_secs,
            apply_to_workspace: !parsed.flag("no-apply"),
        },
        plan,
        state,
        err_out,
    )
}

fn parse_positive_usd(flag_name: &str, raw: &str) -> Result<NanoUsd> {
    let parsed = NanoUsd::parse_decimal(raw)?;
    if parsed.is_zero() {
        return Err(Error::Usage(format!(
            "--{flag_name} must be greater than $0"
        )));
    }
    Ok(parsed)
}

fn cmd_eval(parsed: &ParsedArgs, out: &mut dyn Write) -> Result<()> {
    parsed.allow(&["cd", "state-dir", "eval-timeout"], &["best", "heldout"])?;
    if parsed.words.len() > 1 {
        return Err(Error::Usage(
            "`nanoclimb eval` takes no positional arguments (evaluates workspace or --best)"
                .to_owned(),
        ));
    }
    let (workspace, state_dir) = resolve_paths(parsed)?;
    let plan = load_plan(&state_dir)?;
    let timeout = parsed.parse_u64("eval-timeout", plan.eval_timeout_secs)?;
    if timeout == 0 {
        return Err(Error::Usage("--eval-timeout must be >= 1".to_owned()));
    }
    let candidate_dir = if parsed.flag("best") {
        state_dir.join("best")
    } else {
        workspace
    };
    let outcome = evaluate_clean_with_gate(
        &state_dir.join("base"),
        &candidate_dir,
        &plan.keep,
        &plan.eval_command,
        &state_dir.join("scratch").join("cli-eval"),
        timeout,
        plan.max_keep_bytes,
        None,
        None,
    )?;
    let heldout_outcome = if parsed.flag("heldout") {
        if let Some(ref heldout_cmd) = plan.heldout_eval_command {
            Some(verify_heldout_clean(
                &state_dir.join("base"),
                &candidate_dir,
                &plan.keep,
                heldout_cmd,
                &state_dir.join("scratch").join("cli-heldout"),
                plan.effective_heldout_timeout_secs(),
                None,
                None,
            )?)
        } else {
            return Err(Error::Usage(
                "--heldout requested but plan.json has no heldout_eval_command".to_owned(),
            ));
        }
    } else {
        None
    };
    let mut report = json!({
        "score": outcome.score,
        "formatted_score": format_score(outcome.score),
        "unit": plan.unit,
        "direction": plan.direction,
        "duration_ms": outcome.duration_ms,
        "source": if parsed.flag("best") { "best" } else { "workspace" },
    });
    let heldout_failed = heldout_outcome.as_ref().is_some_and(|ho| !ho.passed);
    if let Some(ho) = heldout_outcome
        && let Some(obj) = report.as_object_mut()
    {
        obj.insert("heldout_passed".to_owned(), json!(ho.passed));
        obj.insert("heldout_duration_ms".to_owned(), json!(ho.duration_ms));
        if let Some(hscore) = ho.score {
            obj.insert("heldout_score".to_owned(), json!(hscore));
        }
    }
    let text = serde_json::to_string_pretty(&report)
        .map_err(|err| Error::json("serialize eval report", err))?;
    writeln!(out, "{text}")
        .map_err(|err| Error::io("write eval report", Path::new("stdout"), err))?;
    if heldout_failed {
        return Err(Error::EvalFailed {
            code: None,
            detail: "held-out verification failed".to_owned(),
        });
    }
    Ok(())
}

fn cmd_status(parsed: &ParsedArgs, out: &mut dyn Write) -> Result<()> {
    parsed.allow(&["cd", "state-dir"], &[])?;
    if parsed.words.len() > 1 {
        return Err(Error::Usage(
            "`nanoclimb status` takes no positional arguments".to_owned(),
        ));
    }
    let (_workspace, state_dir) = resolve_paths(parsed)?;
    let plan = load_plan(&state_dir)?;
    let state = load_or_init_state(&state_dir, plan.baseline_score, NanoUsd::ZERO)?;
    let next_idx = u32::try_from(state.completed_legs.len()).unwrap_or(u32::MAX);
    let next_target_policy = match plan.select_target(next_idx, state.incumbent_score) {
        TargetChoice::Unhinted => json!("unhinted"),
        TargetChoice::Milestone(val) => json!(val),
        TargetChoice::DynamicStretch => json!("multi_tier_llm_stretch_hint"),
    };
    let pool_events = read_pool_eval_events(&state_dir);
    let evals_attempted = pool_events.len();
    let evals_failed = pool_events.iter().filter(|ev| ev.eval_failed).count();
    let evals_passed = evals_attempted.saturating_sub(evals_failed);
    let heldout_checks = pool_events
        .iter()
        .filter(|ev| ev.heldout_passed.is_some())
        .count();
    let heldout_passed = pool_events
        .iter()
        .filter(|ev| ev.heldout_passed == Some(true))
        .count();
    let heldout_rejections = pool_events
        .iter()
        .filter(|ev| ev.heldout_passed == Some(false))
        .count();
    let last_heldout_score = pool_events.iter().rev().find_map(|ev| ev.heldout_score);

    let status = json!({
        "goal": plan.goal,
        "keep": plan.keep,
        "direction": plan.direction,
        "unit": plan.unit,
        "baseline_score": plan.baseline_score,
        "incumbent_score": state.incumbent_score,
        "incumbent_leg": state.incumbent_leg,
        "pool_consecutive_stalls": state.pool_consecutive_stalls,
        "next_leg": next_idx.saturating_add(1),
        "next_target_policy": next_target_policy,
        "targets": plan.targets,
        "leg_safety_budget_usd": plan.leg_budget_usd,
        "total_budget_usd": plan.total_budget_usd,
        "total_spent_usd": state.total_spent_usd,
        "heldout_eval_enabled": plan.heldout_eval_command.is_some(),
        "eval_telemetry": {
            "evals_attempted": evals_attempted,
            "evals_passed": evals_passed,
            "evals_failed": evals_failed,
            "heldout_checks": heldout_checks,
            "heldout_passed": heldout_passed,
            "heldout_rejections": heldout_rejections,
            "last_heldout_score": last_heldout_score,
        },
        "min_abs_delta": plan.min_abs_delta,
        "min_rel_delta": plan.min_rel_delta,
        "max_keep_bytes": plan.max_keep_bytes,
        "islands": state.islands,
        "completed_legs": state.completed_legs,
    });
    let text =
        serde_json::to_string_pretty(&status).map_err(|err| Error::json("format status", err))?;
    writeln!(out, "{text}").map_err(|err| Error::io("write status", Path::new("stdout"), err))
}

fn print_plan_summary(
    plan: &Plan,
    state_dir: &Path,
    setup_cost: NanoUsd,
    err_out: &mut dyn Write,
) -> Result<()> {
    let unit = unit_pad(&plan.unit);
    let hint_mode = if !plan.targets.is_empty() {
        let rungs: Vec<String> = plan.targets.iter().copied().map(format_score).collect();
        format!("fixed ladder [{}]", rungs.join(" -> "))
    } else if plan.hint_first_leg {
        "multi-tier stateless LLM stretch hint on every leg (tight / medium / bold)".to_owned()
    } else {
        "unhinted leg 1, multi-tier stateless LLM stretch hint on leg 2+ (tight / medium / bold)"
            .to_owned()
    };
    writeln!(
        err_out,
        "nanoclimb: plan saved to {} (setup {}):\n  \
         goal:         {}\n  \
         keep:         {}\n  \
         baseline:     {}{unit} ({})\n  \
         hint policy:  {hint_mode}\n  \
         referee:      +5% context / 12m wall-clock Two-Gate referee (bar {}; +10% token headroom per stall)\n  \
         leg ceiling:  {}\n  \
         rationale:    {}",
        state_dir.join("plan.json").display(),
        setup_cost.display_cents(),
        plan.goal,
        plan.keep.join(", "),
        format_score(plan.baseline_score),
        plan.direction.as_str(),
        default_base_threshold(),
        plan.leg_budget_usd.display_cents(),
        if plan.rationale.is_empty() {
            "(none)"
        } else {
            &plan.rationale
        },
    )
    .map_err(|err| Error::io("write plan summary", Path::new("stderr"), err))
}

fn maybe_confirm_interactive(auto_yes: bool, err_out: &mut dyn Write) -> Result<()> {
    if auto_yes || !io::stdin().is_terminal() || !io::stderr().is_terminal() {
        return Ok(());
    }
    write!(
        err_out,
        "Press Enter to start clean-reset optimization legs (or Ctrl-C to edit plan.json)... "
    )
    .map_err(|err| Error::io("write confirmation prompt", Path::new("stderr"), err))?;
    err_out
        .flush()
        .map_err(|err| Error::io("flush confirmation prompt", Path::new("stderr"), err))?;
    let mut line = String::new();
    io::stdin()
        .lock()
        .read_line(&mut line)
        .map_err(|err| Error::io("read confirmation newline", Path::new("stdin"), err))?;
    Ok(())
}
