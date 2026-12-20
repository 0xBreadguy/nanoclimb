use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

use nanoclimb::{
    HintTier, NanoUsd, SwarmMode,
    cost::{StepDigest, TurnTelemetry, default_context_window_tokens},
    dispatch,
    eval::{LoggedEvalEvent, parse_score},
    min_context_tokens_before_referee,
    plan::{Direction, Plan, TargetChoice},
    referee::build_two_gate_referee_prompt,
    select_hint_tier,
    workspace::{remove_tree_force, stage_isolated_agent_home, validate_keep_path},
};
use serde_json::Value;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn make_temp_dir(label: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "nanoclimb-test-{label}-{}-{seq}",
        std::process::id()
    ));
    drop(remove_tree_force(&dir));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn target_policy_multi_tier_hints_and_mechanical_stall_headroom() {
    let plan = Plan {
        goal: "Minimize VLIW kernel cycles".to_owned(),
        keep: vec!["perf_takehome.py".to_owned()],
        eval_command: "python3 eval.py".to_owned(),
        heldout_eval_command: None,
        heldout_timeout_secs: None,
        direction: Direction::Minimize,
        unit: "cycles".to_owned(),
        baseline_score: 147_734.0,
        min_abs_delta: 0.0,
        min_rel_delta: 0.0,
        max_keep_bytes: None,
        exclude: Vec::new(),
        hint_first_leg: false,
        targets: Vec::new(),
        rationale: "Multi-tier LLM stretch target mode".to_owned(),
        leg_budget_usd: NanoUsd::parse_decimal("45").expect("parse $45"),
        total_budget_usd: None,
        eval_timeout_secs: 60,
    };
    plan.validate().expect("valid plan");

    assert_eq!(plan.select_target(0, 147_734.0), TargetChoice::Unhinted);
    assert_eq!(plan.select_target(1, 953.0), TargetChoice::DynamicStretch);

    // Parallel greedy swarm slots at 0 stalls span Medium, Bold, and Tight simultaneously:
    assert_eq!(select_hint_tier(0, 1, 0, true), HintTier::Medium);
    assert_eq!(select_hint_tier(1, 1, 0, true), HintTier::Bold);
    assert_eq!(select_hint_tier(2, 1, 0, true), HintTier::Tight);
    // After >=2 stalled waves, tiers tighten automatically near unknown floors:
    assert_eq!(select_hint_tier(1, 3, 2, true), HintTier::Tight);

    // Single-agent and isolated lineages never gamble solo generations on Bold:
    assert_eq!(select_hint_tier(0, 1, 0, false), HintTier::Medium);
    assert_eq!(select_hint_tier(1, 1, 0, false), HintTier::Medium);
    assert_eq!(select_hint_tier(0, 2, 0, false), HintTier::Medium);
    assert_eq!(select_hint_tier(0, 2, 1, false), HintTier::Tight);

    // Mechanical context-token headroom on stalls (`0 -> 100K -> 200K -> 300K -> 400K` on 1M window):
    assert_eq!(min_context_tokens_before_referee(1_000_000, 0), 0);
    assert_eq!(min_context_tokens_before_referee(1_000_000, 1), 100_000);
    assert_eq!(min_context_tokens_before_referee(1_000_000, 2), 200_000);
    assert_eq!(min_context_tokens_before_referee(1_000_000, 9), 400_000);

    assert_eq!(
        default_context_window_tokens(Some("claude-opus-5-5")),
        1_000_000
    );
    assert_eq!(
        default_context_window_tokens(Some("gpt-6.2-astra")),
        500_000
    );
    assert_eq!(SwarmMode::default(), SwarmMode::Greedy);
    assert_eq!(SwarmMode::parse("greedy").unwrap(), SwarmMode::Greedy);
    assert_eq!(SwarmMode::parse("isolated").unwrap(), SwarmMode::Isolated);
    assert!(SwarmMode::parse("islands").is_err());
}

#[test]
fn path_validation_and_score_parsing() {
    assert!(validate_keep_path("src/strategy.rs").is_ok());
    assert!(validate_keep_path("../outside.py").is_err());
    assert!(validate_keep_path("/etc/passwd").is_err());
    assert!(validate_keep_path(".git/config").is_err());
    assert!(validate_keep_path(".claude/memory.md").is_err());
    assert!(validate_keep_path(".nanoclimb/plan.json").is_err());
    assert!(validate_keep_path(".nc-climb/plan.json").is_err());
    assert!(validate_keep_path(".nc-research/plan.json").is_err());

    assert_eq!(
        parse_score("running tests...\nNANOCLIMB_SCORE=910\n"),
        Some(910.0)
    );
    assert_eq!(
        parse_score("running tests...\nSCORE: 912 cycles\n"),
        Some(912.0)
    );
    assert_eq!(
        parse_score("{\"valid\":true,\"score\":706.15}\n"),
        Some(706.15)
    );
    assert_eq!(parse_score("log line\n890\n"), Some(890.0));
    assert_eq!(parse_score("no score here\n"), None);
}

#[test]
fn live_cost_context_tokens_and_content_blocks_extraction() {
    let mut telemetry = TurnTelemetry::new();
    telemetry.observe_json_line(
        r#"{"protocol_version":1,"request_id":"r1","seq":1,"type":"input.accepted","payload":{"session_id":"sess-abc","turn_id":"t1","item_id":"i1","kind":"prompt"}}"#,
    );
    telemetry.observe_json_line(
        r#"{"protocol_version":1,"request_id":"r1","seq":2,"type":"model.call.completed","payload":{"call_index":1,"model":"claude-opus-5-5","usage":{"input_tokens":350000,"input_tokens_details":{"cached_tokens":200000,"cache_write_tokens":50000},"output_tokens":15500}}}"#,
    );
    assert_eq!(telemetry.session_id(), Some("sess-abc"));
    assert_eq!(telemetry.live_context_tokens(), 350_000);
    assert_eq!(telemetry.cost(), NanoUsd::parse_decimal("1.0").expect("$1"));

    telemetry.observe_json_line(
        r#"{"protocol_version":1,"request_id":"r1","seq":3,"type":"run.completed","payload":{"status":"completed","cost_usd":1.05,"cost_status":"reported_by_provider"}}"#,
    );
    assert_eq!(
        telemetry.cost(),
        NanoUsd::parse_decimal("1.05").expect("$1.05")
    );
    assert_eq!(telemetry.terminal_status(), Some("completed"));

    // Verify Code-Mode `exec` wrapper deduplication + `Thought` inheritance + wall-clock timing + `content_blocks`:
    let mut cm = TurnTelemetry::new();
    cm.observe_json_line(
        r#"{"protocol_version":1,"request_id":"r2","seq":0,"type":"assistant.delta","payload":{"text":"Testing fused schedule pass before integrating."}}"#,
    );
    cm.observe_json_line(
        r#"{"protocol_version":1,"request_id":"r2","seq":1,"type":"model.call.completed","payload":{"call_index":1,"duration_ns":3000000000,"model":"claude-opus-5-5","usage":{"input_tokens":1000,"output_tokens":100}}}"#,
    );
    cm.observe_json_line(
        r#"{"protocol_version":1,"request_id":"r2","seq":2,"type":"tool.call","payload":{"call_id":"toolu_abc","tool":"exec","arguments":{"code":"await tools.Bash({command:'python3 sim.py'})"}}}"#,
    );
    cm.observe_json_line(
        r#"{"protocol_version":1,"request_id":"r2","seq":3,"type":"tool.call","payload":{"call_id":"toolu_abc/code-1","tool":"Bash","arguments":{"command":"python3 sim.py"}}}"#,
    );
    cm.observe_json_line(
        r#"{"protocol_version":1,"request_id":"r2","seq":4,"type":"tool.result","payload":{"call_id":"toolu_abc/code-1","parent_call_id":"toolu_abc","started_after_ns":100000000,"duration_ns":12500000000,"tool":"Bash","result":"SCORE: 904"}}"#,
    );
    cm.observe_json_line(
        r#"{"protocol_version":1,"request_id":"r2","seq":5,"type":"tool.result","payload":{"call_id":"toolu_abc","duration_ns":12700000000,"tool":"exec","result":{"content_blocks":[{"type":"text","text":"Script completed\nWall time 12.7s\nOutput:\n"}]}}}"#,
    );
    assert_eq!(cm.tool_calls(), 1);
    assert_eq!(cm.steps().len(), 1);
    assert_eq!(cm.steps()[0].tool, "Bash");
    assert_eq!(
        cm.steps()[0].note,
        "Testing fused schedule pass before integrating."
    );
    assert_eq!(cm.steps()[0].command_summary, "python3 sim.py");
    assert_eq!(cm.steps()[0].output_summary, "SCORE: 904");
    assert_eq!(cm.steps()[0].duration_secs, Some(12.5));
    // Parent `exec` (12.7s) + model call (3.0s) = 15.7s total without double-counting child 12.5s!
    assert!((cm.telemetry_elapsed_secs() - 15.7).abs() < 0.05);

    cm.observe_json_line(
        r#"{"protocol_version":1,"request_id":"r2","seq":6,"type":"tool.call","payload":{"call_id":"toolu_wait","tool":"wait","arguments":{"cell_id":"12","yield_time_ms":60000}}}"#,
    );
    cm.observe_json_line(
        r#"{"protocol_version":1,"request_id":"r2","seq":7,"type":"tool.result","payload":{"call_id":"toolu_wait","duration_ns":590000000000,"tool":"wait","result":{"content_blocks":[{"type":"text","text":"Script completed\nWall time 0.0s"},{"type":"text","text":"sweep seed=44 -> 887 cycles"}]}}}"#,
    );
    assert_eq!(cm.tool_calls(), 2);
    assert_eq!(cm.steps()[1].tool, "wait");
    assert_eq!(cm.steps()[1].output_summary, "sweep seed=44 -> 887 cycles");
    assert_eq!(cm.steps()[1].duration_secs, Some(590.0));

    // Verify referee prompt renders Thought notes, evaluation @Xm timestamps, step durations, and in-flight running time:
    let plan = Plan {
        goal: "Minimize VLIW cycles".to_owned(),
        keep: vec!["perf_takehome.py".to_owned()],
        eval_command: "python3 eval.py".to_owned(),
        heldout_eval_command: None,
        heldout_timeout_secs: None,
        direction: Direction::Minimize,
        unit: "cycles".to_owned(),
        baseline_score: 147_734.0,
        min_abs_delta: 0.0,
        min_rel_delta: 0.0,
        max_keep_bytes: None,
        exclude: Vec::new(),
        hint_first_leg: false,
        targets: Vec::new(),
        rationale: "test".to_owned(),
        leg_budget_usd: NanoUsd::parse_decimal("45").unwrap(),
        total_budget_usd: None,
        eval_timeout_secs: 60,
    };
    let mut steps_vec = cm.steps().to_vec();
    steps_vec.push(StepDigest {
        call_id: "inflight".to_owned(),
        note: "Polling long SA run".to_owned(),
        tool: "Bash".to_owned(),
        command_summary: "sleep 900".to_owned(),
        output_summary: String::new(),
        is_code_write: false,
        at_secs: 3_600.0,
        duration_secs: None,
    });
    let evals = vec![LoggedEvalEvent {
        score: 882.0,
        improved: true,
        elapsed_secs: Some(2_550.0),
        heldout_passed: None,
        failed: false,
    }];
    let ref_prompt = build_two_gate_referee_prompt(&plan, 887.0, &evals, &steps_vec, 4_320.0);
    assert!(ref_prompt.contains("(elapsed wall-clock: 72.0m)"));
    assert!(ref_prompt.contains("eval#1@42.5m:882 [NEW BEST]"));
    assert!(ref_prompt.contains("initial parameter fit for a newly added feature"));
    assert!(ref_prompt.contains("Thought: Testing fused schedule pass before integrating."));
    assert!(ref_prompt.contains("12.5s]"));
    assert!(ref_prompt.contains("9.8m]"));
    assert!(ref_prompt.contains("[Step 3 | @60.0m, running 12.0m]"));

    // Verify `[NEW BEST]` milestones are never dropped when >16 diagnostic evaluations follow!
    let mut many_evals = vec![
        LoggedEvalEvent {
            score: 885.0,
            improved: true,
            elapsed_secs: Some(600.0),
            heldout_passed: None,
            failed: false,
        },
        LoggedEvalEvent {
            score: 884.0,
            improved: false,
            elapsed_secs: Some(900.0),
            heldout_passed: None,
            failed: false,
        },
        LoggedEvalEvent {
            score: 882.0,
            improved: true,
            elapsed_secs: Some(1_800.0),
            heldout_passed: None,
            failed: false,
        },
    ];
    for i in 0..20 {
        many_evals.push(LoggedEvalEvent {
            score: 883.0 + f64::from(i % 3),
            improved: false,
            elapsed_secs: Some(1_920.0 + f64::from(i) * 60.0),
            heldout_passed: None,
            failed: false,
        });
    }
    let long_prompt = build_two_gate_referee_prompt(&plan, 887.0, &many_evals, &steps_vec, 4_320.0);
    assert!(
        long_prompt.contains("eval#1@10.0m:885 [NEW BEST]"),
        "dropped eval#1 [NEW BEST]: {long_prompt}"
    );
    assert!(
        long_prompt.contains("eval#2@15.0m:884 [NEW BEST]"),
        "dropped eval#2 [NEW BEST]: {long_prompt}"
    );
    assert!(
        long_prompt.contains("eval#3@30.0m:882 [NEW BEST]"),
        "dropped eval#3 [NEW BEST]: {long_prompt}"
    );
    assert!(
        long_prompt.contains("..., eval#16@"),
        "missing gap marker before recent 8 evals: {long_prompt}"
    );
    assert!(
        long_prompt.contains("eval#23@51.0m:"),
        "missing latest evaluation: {long_prompt}"
    );

    // Also test >8 earlier `[NEW BEST]` milestones (e.g. 12 incremental steps + 10 diagnostic evals):
    // both the first and the most recent earlier `[NEW BEST]` must be preserved!
    let mut staircase_evals = Vec::new();
    for i in 0..12 {
        staircase_evals.push(LoggedEvalEvent {
            score: 880.0 - f64::from(i),
            improved: true,
            elapsed_secs: Some(300.0 + f64::from(i) * 120.0),
            heldout_passed: None,
            failed: false,
        });
    }
    for i in 0..10 {
        staircase_evals.push(LoggedEvalEvent {
            score: 875.0 + f64::from(i % 2),
            improved: false,
            elapsed_secs: Some(1_800.0 + f64::from(i) * 60.0),
            heldout_passed: None,
            failed: false,
        });
    }
    let staircase_prompt =
        build_two_gate_referee_prompt(&plan, 887.0, &staircase_evals, &steps_vec, 4_320.0);
    assert!(staircase_prompt.contains("eval#1@5.0m:880 [NEW BEST]"));
    assert!(staircase_prompt.contains("eval#12@27.0m:869 [NEW BEST]"));
    assert!(staircase_prompt.contains("eval#22@39.0m:"));
}

#[test]
fn isolated_home_strips_oauth_refresh_token_and_creates_readonly_copy() {
    let root = make_temp_dir("oauth-strip");
    let fake_host_claude = root.join("host_claude");
    fs::create_dir_all(&fake_host_claude).unwrap();
    let creds_path = fake_host_claude.join(".credentials.json");
    fs::write(
        &creds_path,
        r#"{"claudeAiOauth":{"accessToken":"sk-ant-oat01-valid-token","refreshToken":"sk-ant-ort01-single-use-secret","expiresAt":9999999999999,"scopes":["user:inference"]}}"#,
    )
    .unwrap();

    let home_src_check = root.join("staged_check");
    let _ = stage_isolated_agent_home(&home_src_check).unwrap();

    let repo = stage_sample_repo(&root);
    let mock_nc = root.join("check_creds_nc.py");
    fs::write(
        &mock_nc,
        r#"#!/usr/bin/env python3
import json, os, pathlib, subprocess, sys
args = sys.argv[1:]
assert "--ephemeral" not in args and "--no-codesign" in args, f"unexpected worker args: {args}"
work_dir = args[args.index("-C") + 1]
os.chdir(work_dir)
_ = sys.stdin.read()
cl_dir = pathlib.Path(os.environ["CLAUDE_CONFIG_DIR"])
cred_file = cl_dir / ".credentials.json"
assert cred_file.is_file(), "missing staged .credentials.json"
assert not cred_file.is_symlink(), ".credentials.json must NOT be a symlink!"
assert not os.access(cred_file, os.W_OK), ".credentials.json must be read-only (0400)!"
assert (cred_file.stat().st_mode & 0o777) == 0o400, f"expected 0400 creds, got {oct(cred_file.stat().st_mode & 0o777)}"
data = json.loads(cred_file.read_text())
assert data["claudeAiOauth"]["accessToken"] == "sk-ant-oat01-valid-token"
assert "refreshToken" not in data["claudeAiOauth"], "refreshToken leaked into worker home!"
tmp_dir = pathlib.Path(os.environ["TMPDIR"])
assert tmp_dir.is_dir() and "agent_home" in str(tmp_dir), f"TMPDIR not isolated: {tmp_dir}"

assert os.environ.get("NANOCLIMB_WORKER_SLOT") == "0", f"missing NANOCLIMB_WORKER_SLOT: {os.environ.get('NANOCLIMB_WORKER_SLOT')}"
assert os.environ.get("NC_WORKER_SLOT") == "0", f"missing NC_WORKER_SLOT: {os.environ.get('NC_WORKER_SLOT')}"
marker = pathlib.Path(sys.argv[0]).parent / "transient_once.flag"
if not marker.exists():
    marker.write_text("1")
    sys.stderr.write("transient upstream 502\n")
    sys.exit(1)
open("solver.py", "w").write("def answer():\n    return 42\n\ndef cycles():\n    return 150\n")
subprocess.run(["nanoclimb-eval"], check=True)
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
print(json.dumps({"protocol_version":1,"request_id":"r1","seq":1,"type":"input.accepted","payload":{"session_id":"s-bad"}}), flush=True)
print(json.dumps({"protocol_version":1,"request_id":"r1","seq":2,"type":"tool.call","payload":{"call_id":"c1","tool":"Bash","arguments":{"command":"nanoclimb-eval"}}}), flush=True)
print(json.dumps({"protocol_version":1,"request_id":"r1","seq":3,"type":"run.failed","payload":{"status":"failed","cost_usd":1.25}}), flush=True)
sys.exit(1)
"#,
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_nc, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let started = std::time::Instant::now();
    let bin = env!("CARGO_BIN_EXE_nanoclimb");
    let run_out = Command::new(bin)
        .env("CLAUDE_CONFIG_DIR", &fake_host_claude)
        .args([
            "--cd",
            repo.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--unit",
            "cycles",
            "--legs",
            "1",
            "--no-referee",
            "--yes",
            "Minimize cycles",
        ])
        .output()
        .expect("run robustness e2e test");
    let elapsed = started.elapsed();
    assert!(
        run_out.status.success(),
        "robustness e2e failed:\nstderr:\n{}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    assert!(
        elapsed.as_secs() < 10,
        "pump_events hung on orphaned child holding pipe open! elapsed={elapsed:?}"
    );
    let st = read_status_json(&repo);
    assert_eq!(st["incumbent_score"].as_f64(), Some(150.0));
    let legs = st["completed_legs"].as_array().unwrap();
    assert_eq!(legs.len(), 1);
    assert_eq!(legs[0]["turns"].as_u64(), Some(1));
    assert_eq!(legs[0]["stop_reason"].as_str(), Some("turn_error_reset"));

    drop(remove_tree_force(&root));
}

#[test]
fn end_to_end_nanoclimb_eval_path_checkpoint_sandbox_lockdown_and_token_stall_headroom() {
    let root = make_temp_dir("e2e-referee");
    let repo = stage_sample_repo(&root);
    let mock_nc = root.join("mock_nanocode.py");
    write_mock_nanocode(&mock_nc);

    let bin = env!("CARGO_BIN_EXE_nanoclimb");
    // Deterministic init + 3 legs:
    // - Leg 1 (unhinted): evaluates `/tmp/out_of_tree_200.py` via `nanoclimb-eval <path>` without writing
    //   `work/solver.py`, gets killed by +5% referee (score=84 >= 82), and `200.0` is preserved!
    // - Leg 2 (stalls=0, tier=medium -> target=120, min_ctx=0): killed by referee at 60K -> stalls=1!
    // - Leg 3 (stalls=1, tier=tight -> target=180, min_ctx=100K): referee holds off at 60K < 100K -> lands 80!
    let run_out = Command::new(bin)
        .args([
            "--cd",
            repo.to_str().expect("utf8 path"),
            "--nc",
            mock_nc.to_str().expect("utf8 mock path"),
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--unit",
            "cycles",
            "--leg-usd",
            "45",
            "--legs",
            "3",
            "--yes",
            "Minimize cycles in solver.py",
        ])
        .output()
        .expect("run nanoclimb binary");
    assert!(
        run_out.status.success(),
        "nanoclimb failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr)
    );

    let status = read_status_json(&repo);
    assert_eq!(status["baseline_score"].as_f64(), Some(1_000.0));
    assert_eq!(status["incumbent_score"].as_f64(), Some(80.0));
    let legs = status["completed_legs"].as_array().expect("completed_legs");
    assert_eq!(legs.len(), 3);

    // Leg 1: unhinted, out-of-tree `nanoclimb-eval /tmp/out_of_tree_200.py` auto-checkpointed 200!
    assert!(legs[0]["target_hint"].is_null());
    assert_eq!(legs[0]["plateau_threshold"].as_u64(), Some(80));
    assert_eq!(legs[0]["stop_reason"].as_str(), Some("plateau_reset"));
    assert_eq!(legs[0]["leg_best_score"].as_f64(), Some(200.0));

    // Leg 2: medium tier stretch target = 120, halted early at 60K -> stall!
    assert_eq!(legs[1]["hint_tier"].as_str(), Some("medium"));
    assert_eq!(legs[1]["target_hint"].as_f64(), Some(120.0));
    assert_eq!(legs[1]["plateau_threshold"].as_u64(), Some(80));
    assert_eq!(legs[1]["stop_reason"].as_str(), Some("plateau_reset"));
    assert_eq!(legs[1]["improved_incumbent"].as_bool(), Some(false));

    // Leg 3: bar stays fixed at 80, consecutive_stalls_at_start == 1 (+100K token headroom + stepped-down
    // single-lineage tier medium -> tight = 180) held off the referee at 60K tokens so Leg 3 reached 80 cycles!
    assert_eq!(legs[2]["plateau_threshold"].as_u64(), Some(80));
    assert_eq!(legs[2]["consecutive_stalls_at_start"].as_u64(), Some(1));
    assert_eq!(legs[2]["hint_tier"].as_str(), Some("tight"));
    assert_eq!(legs[2]["target_hint"].as_f64(), Some(180.0));
    assert_eq!(legs[2]["stop_reason"].as_str(), Some("completed"));
    assert_eq!(legs[2]["leg_best_score"].as_f64(), Some(80.0));

    drop(remove_tree_force(&root));
}

#[test]
fn wall_clock_referee_resets_quiet_sleeping_worker_without_token_growth() {
    let root = make_temp_dir("wall-clock-referee");
    let repo = stage_sample_repo(&root);
    let mock_nc = root.join("mock_sleep_nc.py");
    fs::write(
        &mock_nc,
        r#"#!/usr/bin/env python3
import json, os, sys, time
args = sys.argv[1:]
os.chdir(args[args.index("-C") + 1])
prompt = sys.stdin.read()

def emit(seq, kind, payload):
    print(json.dumps({"protocol_version":1,"request_id":"rw","seq":seq,"type":kind,"payload":payload}), flush=True)

emit(1, "input.accepted", {"session_id":"sw","turn_id":"t1","item_id":"i1","kind":"prompt"})
if "Recommend `\"decision\": \"RESET\"` ONLY when BOTH are clearly true" in prompt:
    reply = json.dumps({"plateau_score": 85, "decision": "RESET", "reason": "Locked in background sleep polling loop."})
    emit(2, "assistant.message", {"model_call_index": 1, "text": reply})
    emit(3, "run.completed", {"status": "completed", "cost_usd": 0.01})
    sys.exit(0)

# Worker: emit 8 sweep steps with only 10K context tokens (< 50K token interval!) and then sleep 20s!
seq = 2
for step_i in range(8):
    emit(seq, "tool.call", {"call_id": f"c{step_i}", "tool": "Bash", "arguments": {"command": f"sleep 590; tail sa_{step_i}.log"}})
    seq += 1
emit(seq, "model.call.completed", {"call_index": 1, "model": "claude-opus-5-5", "usage": {"input_tokens": 10000, "output_tokens": 200, "cost": 0.5}})
time.sleep(20.0)
"#,
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_nc, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let started = std::time::Instant::now();
    let bin = env!("CARGO_BIN_EXE_nanoclimb");
    let out = Command::new(bin)
        .args([
            "--cd",
            repo.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--legs",
            "1",
            "--referee-interval-secs",
            "1",
            "--leg-timeout",
            "30",
            "--yes",
            "Minimize cycles",
        ])
        .output()
        .expect("run wall-clock referee test");
    assert!(out.status.success());
    assert!(
        started.elapsed().as_secs() < 10,
        "1s wall-clock referee should kill 20s sleep loop promptly!"
    );
    let st = read_status_json(&repo);
    let legs = st["completed_legs"].as_array().unwrap();
    assert_eq!(legs[0]["stop_reason"].as_str(), Some("plateau_reset"));
    assert_eq!(legs[0]["referee_checks"].as_array().unwrap().len(), 1);

    drop(remove_tree_force(&root));
}

#[test]
fn greedy_vs_isolated_modes_multi_tier_portfolio_and_live_budget_reload() {
    let root = make_temp_dir("e2e-swarm-modes");
    let mock_nc = root.join("mock_nanocode.py");
    write_mock_nanocode(&mock_nc);
    let bin = env!("CARGO_BIN_EXE_nanoclimb");

    let seed1 = root.join("seed1");
    let seed2 = root.join("seed2");
    fs::create_dir_all(&seed1).unwrap();
    fs::create_dir_all(&seed2).unwrap();
    fs::write(
        seed1.join("solver.py"),
        "def answer():\n    return 42\n\ndef cycles():\n    return 300  # STALL_IGNORE_PEER\n",
    )
    .unwrap();
    fs::write(
        seed2.join("solver.py"),
        "def answer():\n    return 42\n\ndef cycles():\n    return 180  # FAST_LEADER\n",
    )
    .unwrap();

    // 1. Isolated mode: Slot 0 (`STALL_IGNORE_PEER` at 300) stays completely independent at 300!
    let repo_iso = stage_sample_repo(&root.join("isolated"));
    let out_iso = Command::new(bin)
        .args([
            "--cd",
            repo_iso.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--unit",
            "cycles",
            "--workers",
            "2",
            "--swarm-mode",
            "isolated",
            "--seed-dir",
            seed1.to_str().unwrap(),
            "--seed-dir",
            seed2.to_str().unwrap(),
            "--legs",
            "4",
            "--yes",
            "Minimize cycles in solver.py",
        ])
        .output()
        .expect("run isolated mode test");
    assert!(out_iso.status.success());
    let st_iso = read_status_json(&repo_iso);
    let iso_islands = st_iso["islands"].as_array().unwrap();
    assert_eq!(iso_islands[0]["best_score"].as_f64(), Some(300.0));
    assert_eq!(iso_islands[1]["best_score"].as_f64(), Some(90.0));
    let iso_legs = st_iso["completed_legs"].as_array().unwrap();
    assert!(
        iso_legs
            .iter()
            .all(|l| l["hint_tier"].as_str() != Some("bold")),
        "isolated lineages must not gamble solo legs on bold stretch targets"
    );

    // 1b. Conflicting `--direct-tools` + `--code-mode` is rejected cleanly:
    let conflict = Command::new(bin)
        .args([
            "run",
            "--cd",
            repo_iso.to_str().unwrap(),
            "--direct-tools",
            "--code-mode",
        ])
        .output()
        .expect("run conflicting tool-mode flags");
    assert!(!conflict.status.success());

    // 2. Default Greedy mode (direct tools on by default) + multi-tier hints across 3 workers + wave-scaled stalls:
    let repo_greedy = stage_sample_repo(&root.join("greedy"));
    let out_greedy = Command::new(bin)
        .args([
            "--cd",
            repo_greedy.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--unit",
            "cycles",
            "--hint-first-leg",
            "--workers",
            "3",
            "--seed-dir",
            seed2.to_str().unwrap(),
            "--budget-usd",
            "200",
            "--legs",
            "3",
            "--yes",
            "Minimize cycles in solver.py",
        ])
        .output()
        .expect("run default greedy mode test");
    assert!(
        out_greedy.status.success(),
        "greedy failed: {}",
        String::from_utf8_lossy(&out_greedy.stderr)
    );
    let st_greedy = read_status_json(&repo_greedy);
    assert_eq!(st_greedy["total_budget_usd"].as_str(), Some("200"));
    let legs_greedy = st_greedy["completed_legs"].as_array().unwrap();
    let mut tiers: Vec<&str> = legs_greedy
        .iter()
        .filter_map(|l| l["hint_tier"].as_str())
        .collect();
    tiers.sort_unstable();
    assert_eq!(
        tiers,
        vec!["bold", "medium", "tight"],
        "3 parallel swarm slots should span bold, medium, and tight numeric stretch targets!"
    );

    // 3. Wave-scaled stalls in Greedy mode: 3 stalled Wave-1 legs (`pool_consecutive_stalls = 3`)
    //    equal `3 / 3 = 1` stalled wave (not 3!), so Leg 4 gets `consecutive_stalls_at_start == 1`.
    let repo_wave = stage_sample_repo(&root.join("greedy-wave"));
    let out_wave = Command::new(bin)
        .args([
            "--cd",
            repo_wave.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--unit",
            "cycles",
            "--hint-first-leg",
            "--code-mode",
            "--workers",
            "3",
            "--seed-dir",
            seed1.to_str().unwrap(),
            "--legs",
            "3",
            "--yes",
            "Minimize cycles in solver.py",
        ])
        .output()
        .expect("run wave-1 greedy stall test");
    assert!(out_wave.status.success());
    let out_wave2 = Command::new(bin)
        .args([
            "run",
            "--cd",
            repo_wave.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--workers",
            "3",
            "--legs",
            "1",
        ])
        .output()
        .expect("run wave-2 leg after 1 stalled wave");
    assert!(out_wave2.status.success());
    let st_wave = read_status_json(&repo_wave);
    let wave_legs = st_wave["completed_legs"].as_array().unwrap();
    assert_eq!(st_wave["pool_consecutive_stalls"].as_u64(), Some(4));
    assert_eq!(
        wave_legs[3]["consecutive_stalls_at_start"].as_u64(),
        Some(1),
        "3 non-improving legs across 3 workers = 1 stalled wave (`3 / 3 == 1`), not 3"
    );

    drop(remove_tree_force(&root));
}

#[test]
fn live_inflight_seed_promotion_shares_nanoclimb_eval_record_before_leg_ends() {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("nanoclimb-live-promo-{ts}"));
    fs::create_dir_all(&root).expect("create test root");
    let repo = stage_sample_repo(&root);
    let mock_nc = root.join("mock_live_promo.py");
    let flag_path = root.join("slot0_checkpointed.flag");

    let script = format!(
        r#"#!/usr/bin/env python3
import json, os, re, subprocess, sys, time

args = sys.argv[1:]
work_dir = "."
i = 1
while i < len(args):
    if args[i] == "-C":
        work_dir = args[i + 1]
        i += 2
    elif args[i] in ("--model", "--thinking", "--direct-tools"):
        i += 2
    else:
        i += 1
os.chdir(work_dir)
prompt = sys.stdin.read()
flag = {flag:?}

def emit(seq, kind, payload):
    print(json.dumps({{"protocol_version": 1, "request_id": "req-lp", "seq": seq, "type": kind, "payload": payload}}), flush=True)

emit(1, "input.accepted", {{"session_id": f"s-{{os.getpid()}}", "turn_id": "t1", "item_id": "i1", "kind": "prompt"}})

if "numeric stretch goal" in prompt:
    m = re.search(r"current solution \(([0-9.]+)", prompt)
    cur = float(m.group(1)) if m else 200.0
    reply = json.dumps({{"target": max(55.0, round(cur * 0.8)), "direction": "below"}})
    emit(2, "assistant.message", {{"model_call_index": 1, "text": reply}})
    emit(3, "run.completed", {{"status": "completed", "usage": {{"input_tokens": 100, "output_tokens": 20, "cost": 0.01}}}})
    sys.exit(0)

slot = os.environ.get("NANOCLIMB_WORKER_SLOT", "0")
src = open("solver.py").read()

if slot == "0" and "return 1000" in src:
    cand_tmp = os.path.join(os.environ["TMPDIR"], "cand_120.py")
    open(cand_tmp, "w").write("def answer():\n    return 42\n\ndef cycles():\n    return 120\n")
    subprocess.run(["nanoclimb-eval", cand_tmp], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    open(flag, "w").write("ready\n")
    time.sleep(0.9)
elif slot == "1" and "return 1000" in src:
    deadline = time.time() + 4.0
    while not os.path.exists(flag) and time.time() < deadline:
        time.sleep(0.03)
    open("solver.py", "w").write("def answer():\n    return 42\n\ndef cycles():\n    return 500\n")
    subprocess.run(["nanoclimb-eval"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
elif "return 120" in src:
    open("solver.py", "w").write("def answer():\n    return 42\n\ndef cycles():\n    return 85\n")
    subprocess.run(["nanoclimb-eval"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

emit(2, "model.call.completed", {{"call_index": 1, "model": "claude-opus-5-5", "usage": {{"input_tokens": 500, "output_tokens": 50, "cost": 0.25}}}})
emit(3, "run.completed", {{"status": "completed", "usage": {{"input_tokens": 500, "output_tokens": 50, "cost": 0.25}}}})
"#,
        flag = flag_path.to_string_lossy()
    );
    fs::write(&mock_nc, script).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_nc, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let bin = env!("CARGO_BIN_EXE_nanoclimb");
    let out = Command::new(bin)
        .args([
            "--cd",
            repo.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--unit",
            "cycles",
            "--workers",
            "2",
            "--no-referee",
            "--legs",
            "3",
            "--yes",
            "Minimize cycles in solver.py",
        ])
        .output()
        .expect("run live promotion test");
    assert!(
        out.status.success(),
        "live promo run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let st = read_status_json(&repo);
    assert_eq!(
        st["incumbent_score"].as_f64(),
        Some(85.0),
        "Leg 3 must inherit Slot 0's in-flight `nanoclimb-eval <tmp_path>` 120 seed before Slot 0 finishes, reaching 85"
    );
    assert_eq!(
        st["pool_consecutive_stalls"].as_u64(),
        Some(0),
        "live-promoted leg finishing after promotion must not inflate pool_consecutive_stalls"
    );
    let legs = st["completed_legs"].as_array().unwrap();
    let leg3 = legs.iter().find(|l| l["leg"].as_u64() == Some(3)).unwrap();
    assert_eq!(leg3["starting_score"].as_f64(), Some(120.0));

    drop(remove_tree_force(&root));
}

fn read_status_json(repo: &Path) -> Value {
    let mut status_out = Vec::new();
    let mut status_err = Vec::new();
    dispatch(
        [
            "status".to_owned(),
            "--cd".to_owned(),
            repo.to_string_lossy().into_owned(),
        ],
        &mut status_out,
        &mut status_err,
    )
    .expect("status command");
    serde_json::from_slice(&status_out).expect("parse status json")
}

fn stage_sample_repo(root: &Path) -> PathBuf {
    let repo = root.join("repo");
    fs::create_dir_all(repo.join(".git")).expect("create .git");
    fs::write(repo.join(".git/HEAD"), "ref: refs/heads/main\n").expect("write fake git HEAD");
    fs::create_dir_all(repo.join(".claude")).expect("create .claude");
    fs::write(repo.join(".claude/CLAUDE.md"), "hidden repo memory\n").expect("write .claude");
    fs::create_dir_all(repo.join("tests")).expect("create tests dir");
    fs::write(
        repo.join("problem.md"),
        "Minimize positive cycle cost of solver.py while keeping answer() == 42.\n",
    )
    .expect("write problem.md");
    fs::write(
        repo.join("solver.py"),
        "def answer():\n    return 42\n\ndef cycles():\n    return 1000\n",
    )
    .expect("write initial solver.py");
    fs::write(
        repo.join("tests/verify.py"),
        "import solver\nassert solver.answer() == 42, 'wrong answer'\nc = int(solver.cycles())\nassert c >= 50\nprint(f'SCORE: {c}')\n",
    )
    .expect("write tests/verify.py");
    repo
}

fn write_mock_nanocode(path: &Path) {
    let script = include_str!("fixtures/mock_nanocode.py");
    fs::write(path, script).expect("write mock nanocode");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod mock nanocode");
    }
}

#[test]
fn parallel_direct_tools_telemetry_and_cli_validation_guards() {
    // 1. Parallel top-level `--direct-tools` calls in one model turn must take parallel wall-clock
    //    span (`max(started_after_ns + duration_ns)`), NOT sum `4 * 300s = 1200s`.
    let mut dt = TurnTelemetry::new();
    dt.observe_json_line(
        r#"{"protocol_version":1,"request_id":"rd","seq":1,"type":"model.call.completed","payload":{"call_index":1,"duration_ns":3000000000,"model":"claude-opus-5-5","usage":{"input_tokens":5000,"output_tokens":300}}}"#,
    );
    for idx in 1..=4 {
        dt.observe_json_line(&format!(
            r#"{{"protocol_version":1,"request_id":"rd","seq":{},"type":"tool.call","payload":{{"call_id":"par_{idx}","tool":"Bash","arguments":{{"command":"python3 bench_{idx}.py"}}}}}}"#,
            idx + 1
        ));
    }
    for idx in 1..=4 {
        dt.observe_json_line(&format!(
            r#"{{"protocol_version":1,"request_id":"rd","seq":{},"type":"tool.result","payload":{{"call_id":"par_{idx}","duration_ns":300000000000,"tool":"Bash","result":"ok"}}}}"#,
            idx + 10
        ));
    }
    assert_eq!(dt.tool_calls(), 4);
    assert!(
        (dt.telemetry_elapsed_secs() - 303.0).abs() < 0.1,
        "4 parallel 300s direct tool calls + 3s model call must be ~303s, got {}",
        dt.telemetry_elapsed_secs()
    );

    // MultiEdit with `edits` array renders actual edit content rather than empty `(len=0): `:
    dt.observe_json_line(
        r#"{"protocol_version":1,"request_id":"rd","seq":20,"type":"tool.call","payload":{"call_id":"me_1","tool":"MultiEdit","arguments":{"file_path":"solver.py","edits":[{"old_string":"1000","new_string":"850"}]}}}"#,
    );
    assert!(dt.steps().last().unwrap().command_summary.contains("850"));

    // 2. CLI validation: zero timeouts, zero budgets, unsupported boolean flags, duplicate keep paths.
    let root = make_temp_dir("cli-guards");
    let repo = stage_sample_repo(&root);
    let repo_str = repo.to_string_lossy().into_owned();

    let mut out = Vec::new();
    let mut err = Vec::new();
    assert!(
        dispatch(
            [
                "init".to_owned(),
                "--cd".to_owned(),
                repo_str.clone(),
                "--keep".to_owned(),
                "solver.py".to_owned(),
                "--keep".to_owned(),
                "./solver.py".to_owned(),
                "--eval".to_owned(),
                "PYTHONPATH=. python3 tests/verify.py".to_owned(),
                "--min".to_owned(),
            ],
            &mut out,
            &mut err,
        )
        .is_err(),
        "duplicate normalized keep paths must be rejected"
    );

    for bad_args in [
        vec![
            "init",
            "--cd",
            &repo_str,
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--eval-timeout",
            "0",
        ],
        vec![
            "init",
            "--cd",
            &repo_str,
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--leg-usd",
            "0",
        ],
        vec![
            "init",
            "--cd",
            &repo_str,
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--budget-usd",
            "0",
        ],
    ] {
        out.clear();
        err.clear();
        assert!(
            dispatch(bad_args.iter().map(|s| (*s).to_owned()), &mut out, &mut err).is_err(),
            "expected error for args {bad_args:?}"
        );
    }

    // Valid deterministic init so we can test `run`, `eval`, `status`, and `worker-eval` guards:
    out.clear();
    err.clear();
    dispatch(
        [
            "init",
            "--cd",
            &repo_str,
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
        ]
        .into_iter()
        .map(str::to_owned),
        &mut out,
        &mut err,
    )
    .expect("valid init");

    for bad_subcmd in [
        vec!["run", "--cd", &repo_str, "--leg-timeout", "0"],
        vec!["run", "--cd", &repo_str, "--budget-usd", "0"],
        vec!["run", "--cd", &repo_str, "--reinit"],
        vec!["run", "--cd", &repo_str, "--best"],
        vec!["status", "--cd", &repo_str, "--reinit"],
        vec!["status", "--cd", &repo_str, "extra_pos"],
        vec!["eval", "--cd", &repo_str, "--eval-timeout", "0"],
        vec!["eval", "--cd", &repo_str, "extra_pos"],
        vec!["worker-eval", "--leg-root", &repo_str, "--best"],
    ] {
        out.clear();
        err.clear();
        assert!(
            dispatch(
                bad_subcmd.iter().map(|s| (*s).to_owned()),
                &mut out,
                &mut err
            )
            .is_err(),
            "expected CLI error for {bad_subcmd:?}"
        );
    }

    // Ensure failed `--budget-usd 0` did NOT corrupt `.nanoclimb/plan.json`:
    let st = read_status_json(&repo);
    assert_eq!(st["baseline_score"].as_f64(), Some(1_000.0));

    drop(remove_tree_force(&root));
}

#[test]
fn executable_eval_script_subdir_writes_parallel_nanoclimb_eval_and_repeated_wall_referee() {
    let root = make_temp_dir("exec-eval-and-wall");
    let repo = stage_sample_repo(&root);

    // Evaluator is an executable script `./run_verify.sh` that ALSO writes temporary artifacts inside
    // `tests/sub_cache/` during evaluation (would fail with EACCES if `make_tree_readonly` stripped
    // `+x` or leaked `0o555` directory modes into `verify_dir`!).
    let eval_sh = repo.join("run_verify.sh");
    fs::write(
        &eval_sh,
        "#!/bin/sh\nset -eu\nmkdir -p tests/sub_cache\necho ok > tests/sub_cache/probe.txt\nPYTHONPATH=. python3 tests/verify.py\n",
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&eval_sh, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let check_counter = root.join("ref_checks.count");
    let mock_nc = root.join("mock_parallel_eval_and_hang.py");
    let script = format!(
        r#"#!/usr/bin/env python3
import json, os, pathlib, subprocess, sys, time

args = sys.argv[1:]
os.chdir(args[args.index("-C") + 1])
prompt = sys.stdin.read()
counter_path = pathlib.Path({counter:?})

# `--code-mode` must clear any inherited NANOCODE_CLAUDE_ORCHESTRATION=direct from host shell!
assert os.environ.get("NANOCODE_CLAUDE_ORCHESTRATION") != "direct", "NANOCODE_CLAUDE_ORCHESTRATION leaked into --code-mode!"

def emit(seq, kind, payload):
    print(json.dumps({{"protocol_version":1,"request_id":"rp","seq":seq,"type":kind,"payload":payload}}), flush=True)

emit(1, "input.accepted", {{"session_id":"sp","turn_id":"t1","item_id":"i1","kind":"prompt"}})

if "Recommend `\"decision\": \"RESET\"` ONLY when BOTH are clearly true" in prompt:
    n = int(counter_path.read_text()) + 1 if counter_path.exists() else 1
    counter_path.write_text(str(n))
    if n == 1:
        # First 1s wall-clock check returns CONTINUE (score 65 < 80):
        reply = json.dumps({{"plateau_score": 65, "decision": "CONTINUE", "reason": "Still early in long command."}})
    else:
        # Second 1s wall-clock check during the SAME hanging step must fire and trigger RESET!
        reply = json.dumps({{"plateau_score": 88, "decision": "RESET", "reason": "Hung command exceeded 2nd wall-clock interval."}})
    emit(2, "assistant.message", {{"model_call_index": 1, "text": reply}})
    emit(3, "run.completed", {{"status": "completed", "cost_usd": 0.01}})
    sys.exit(0)

# Spawn 6 concurrent `nanoclimb-eval` calls racing on `best_score.json` & `best_candidate/`!
procs = []
for sc in [310, 95, 420, 88, 260, 150]:
    cand = os.path.join(os.environ["TMPDIR"], f"cand_{{sc}}.py")
    open(cand, "w").write(f"def answer():\n    return 42\n\ndef cycles():\n    return {{sc}}\n")
    procs.append(subprocess.Popen(["nanoclimb-eval", cand], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
for p in procs:
    assert p.wait() == 0, "nanoclimb-eval failed on executable ./run_verify.sh or subdir write!"

seq = 2
for step_i in range(8):
    emit(seq, "tool.call", {{"call_id": f"c{{step_i}}", "tool": "Bash", "arguments": {{"command": f"python3 long_job.py --step {{step_i}}"}}}})
    seq += 1
emit(seq, "model.call.completed", {{"call_index": 1, "model": "claude-opus-5-5", "usage": {{"input_tokens": 20000, "output_tokens": 200, "cost": 0.5}}}})
# Hang inside step 8 with zero further stdout events so Check #1 (CONTINUE) and Check #2 (RESET) must both fire!
time.sleep(25.0)
"#,
        counter = check_counter.to_string_lossy()
    );
    fs::write(&mock_nc, script).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_nc, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let started = std::time::Instant::now();
    let bin = env!("CARGO_BIN_EXE_nanoclimb");
    let out = Command::new(bin)
        .env("NANOCODE_CLAUDE_ORCHESTRATION", "direct")
        .args([
            "--cd",
            repo.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "./run_verify.sh",
            "--min",
            "--code-mode",
            "--legs",
            "1",
            "--referee-interval-secs",
            "1",
            "--leg-timeout",
            "30",
            "--yes",
            "Minimize cycles",
        ])
        .output()
        .expect("run exec-eval + repeated wall-clock referee test");
    assert!(
        out.status.success(),
        "failed:\nstderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        started.elapsed().as_secs() < 15,
        "2nd wall-clock referee check should reset hanging command after ~2s!"
    );

    let st = read_status_json(&repo);
    assert_eq!(
        st["incumbent_score"].as_f64(),
        Some(88.0),
        "best of 6 concurrent `nanoclimb-eval` processes (88.0) must win without TOCTOU clobber!"
    );
    let pool_eval_log = fs::read_to_string(repo.join(".nanoclimb/eval_events.jsonl"))
        .expect("durable pool eval_events.jsonl must be persisted across leg resets");
    let pool_events: Vec<Value> = pool_eval_log
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .collect();
    assert_eq!(
        pool_events.len(),
        6,
        "all 6 concurrent verified nanoclimb-eval calls must be durably logged to .nanoclimb/eval_events.jsonl"
    );
    assert!(
        pool_events
            .iter()
            .any(|ev| ev["score"].as_f64() == Some(88.0) && ev["unix_ms"].as_u64().unwrap_or(0) > 0),
        "durable eval_events.jsonl must record score=88.0 with unix_ms and pool_live_usd"
    );
    let legs = st["completed_legs"].as_array().unwrap();
    assert_eq!(legs[0]["stop_reason"].as_str(), Some("plateau_reset"));
    assert_eq!(
        legs[0]["referee_checks"].as_array().unwrap().len(),
        2,
        "wall-clock referee must re-fire on the same long-hanging step after Check #1 returned CONTINUE"
    );

    drop(remove_tree_force(&root));
}

#[test]
fn wave2_greedy_tier_bijection_under_out_of_order_completion_and_clean_reinit() {
    let root = make_temp_dir("wave2-and-reinit");
    let repo = stage_sample_repo(&root);
    let mock_nc = root.join("mock_wave_order_nc.py");

    // 1. Setup-Agent init creates read-only `.nanoclimb/judge/eval.sh`; Wave 1 slots finish in order
    //    `slot 1 -> slot 0 -> slot 2` WITHOUT beating baseline (1000) so we test BOTH:
    //    - Leg 2+ / Wave 2 still receives stretch hints even when Wave 1 failed to beat baseline!
    //    - Wave 2 across 3 slots still spans `["bold", "medium", "tight"]` (or stepped-down
    //      `["medium", "tight", "tight"]` after 1 stalled wave) rather than collapsing all 3 slots
    //      onto the same phase!
    fs::write(
        &mock_nc,
        r##"#!/usr/bin/env python3
import json, os, re, subprocess, sys, time

args = sys.argv[1:]
os.chdir(args[args.index("-C") + 1])
prompt = sys.stdin.read()

def emit(seq, kind, payload):
    print(json.dumps({"protocol_version":1,"request_id":"rw2","seq":seq,"type":kind,"payload":payload}), flush=True)

emit(1, "input.accepted", {"session_id":f"s-{os.getpid()}","turn_id":"t1","item_id":"i1","kind":"prompt"})

if "nanoclimb_setup.json" in prompt:
    open("nanoclimb_eval.sh", "w").write("#!/bin/sh\nset -eu\nPYTHONPATH=. python3 tests/verify.py\n")
    open("nanoclimb_setup.json", "w").write(json.dumps({
        "goal": "Minimize solver.py cycles",
        "keep": ["solver.py"],
        "direction": "minimize",
        "unit": "cycles",
        "hint_first_leg": False,
        "rationale": "Official verify.py"
    }))
    emit(2, "run.completed", {"status": "completed", "cost_usd": 0.05})
    sys.exit(0)

if "numeric stretch goal" in prompt:
    m = re.search(r"current solution \(([0-9.]+)", prompt)
    cur = float(m.group(1)) if m else 500.0
    reply = json.dumps({"target": max(55.0, round(cur * 0.85)), "direction": "below", "hint": "Push lower."})
    emit(2, "assistant.message", {"model_call_index": 1, "text": reply})
    emit(3, "run.completed", {"status": "completed", "cost_usd": 0.01})
    sys.exit(0)

slot = int(os.environ.get("NANOCLIMB_WORKER_SLOT", "0"))
# Force Wave 1 completion order: slot 1 (20ms) -> slot 0 (160ms) -> slot 2 (300ms)!
delays = {1: 0.02, 0: 0.16, 2: 0.30}
if "Stretch target:" not in prompt:
    time.sleep(delays.get(slot, 0.05))
    # Slot 2 improves slightly to 500 so Wave 2 has 0 stalled waves (`0/3 == 0`) and tests full 3-tier bijection!
    if slot == 2:
        open("solver.py", "w").write("def answer():\n    return 42\n\ndef cycles():\n    return 500\n")
        subprocess.run(["nanoclimb-eval"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
else:
    # Hold Wave 2 legs until all 3 Wave 1 slots (including slot 2's nanoclimb-eval + harvest) have finished and entered Wave 2!
    time.sleep(0.75)

emit(2, "run.completed", {"status": "completed", "cost_usd": 0.20})
"##,
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_nc, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let bin = env!("CARGO_BIN_EXE_nanoclimb");
    let out1 = Command::new(bin)
        .args([
            "--cd",
            repo.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--workers",
            "3",
            "--no-referee",
            "--legs",
            "6",
            "--yes",
        ])
        .output()
        .expect("run 2-wave out-of-order completion test");
    assert!(
        out1.status.success(),
        "wave2 test failed:\nstderr:\n{}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let st1 = read_status_json(&repo);
    let legs1 = st1["completed_legs"].as_array().unwrap();
    assert_eq!(legs1.len(), 6);
    let mut wave2_tiers: Vec<&str> = legs1[3..6]
        .iter()
        .filter_map(|l| l["hint_tier"].as_str())
        .collect();
    wave2_tiers.sort_unstable();
    assert_eq!(
        wave2_tiers,
        vec!["bold", "medium", "tight"],
        "Wave 2 must span [bold, medium, tight] even when Wave 1 slots finish in order (1, 0, 2)!"
    );

    // 2. Also verify single-agent Leg 2 gets a stretch hint even when Leg 1 did NOT beat baseline,
    //    AND `--reinit` overwrites read-only `judge/eval.sh` cleanly while wiping stale `logs/`,
    //    `history.jsonl`, and `islands/` so leg numbering restarts at 1!
    fs::write(
        repo.join("solver.py"),
        "def answer():\n    return 42\n\ndef cycles():\n    return 1000\n",
    )
    .unwrap();
    let out_reinit = Command::new(bin)
        .args([
            "--cd",
            repo.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--reinit",
            "--workers",
            "1",
            "--no-referee",
            "--legs",
            "2",
            "--yes",
        ])
        .output()
        .expect("run Setup-Agent --reinit after prior 6-leg run");
    assert!(
        out_reinit.status.success(),
        "--reinit failed (read-only judge/eval.sh or stale state?):\nstderr:\n{}",
        String::from_utf8_lossy(&out_reinit.stderr)
    );
    let st2 = read_status_json(&repo);
    let legs2 = st2["completed_legs"].as_array().unwrap();
    assert_eq!(legs2.len(), 2);
    assert_eq!(
        legs2[0]["leg"].as_u64(),
        Some(1),
        "--reinit must clear stale logs/leg-*.jsonl so leg numbering restarts at 1!"
    );
    assert!(legs2[0]["target_hint"].is_null());
    assert!(
        legs2[1]["target_hint"].is_f64(),
        "Leg 2 must receive a stretch target even when Leg 1 failed to beat baseline!"
    );
    let history_lines = fs::read_to_string(repo.join(".nanoclimb/history.jsonl")).unwrap();
    assert_eq!(
        history_lines.lines().count(),
        2,
        "--reinit must clear stale history.jsonl from previous runs!"
    );

    drop(remove_tree_force(&root));
}

#[test]
fn context_compaction_resumes_referee_heavy_stderr_never_deadlocks_and_midrun_budget_waits() {
    // 1. Context compaction (120K -> 20K -> 75K on a 1M window, interval=50K) must NOT silence
    //    token-driven referee checks, and >600 stderr chunks (~2.5MB) must NOT deadlock!
    let root = make_temp_dir("compaction-and-budget");
    let repo = stage_sample_repo(&root);
    let mock_nc = root.join("mock_compaction_nc.py");
    fs::write(
        &mock_nc,
        r#"#!/usr/bin/env python3
import json, os, sys, time

args = sys.argv[1:]
os.chdir(args[args.index("-C") + 1])
prompt = sys.stdin.read()

def emit(seq, kind, payload):
    print(json.dumps({"protocol_version":1,"request_id":"rc","seq":seq,"type":kind,"payload":payload}), flush=True)

emit(1, "input.accepted", {"session_id":"sc","turn_id":"t1","item_id":"i1","kind":"prompt"})

if "Recommend `\"decision\": \"RESET\"` ONLY when BOTH are clearly true" in prompt:
    # Check #1 at 120K returns CONTINUE; Check #2 at 75K (after compaction 120K -> 20K -> 75K) returns RESET!
    if "POST_COMPACTION_SWEEP" in prompt:
        reply = json.dumps({"plateau_score": 86, "decision": "RESET", "reason": "Post-compaction sweep plateau."})
    else:
        reply = json.dumps({"plateau_score": 30, "decision": "CONTINUE", "reason": "Still exploring."})
    emit(2, "assistant.message", {"model_call_index": 1, "text": reply})
    emit(3, "run.completed", {"status": "completed", "cost_usd": 0.01})
    sys.exit(0)

# Write >3MB to stderr across 800 flushes (would deadlock a 256-slot undrained sync_channel!):
chunk = "stderr-diagnostic-line-" + ("x" * 4096) + "\n"
for _ in range(800):
    sys.stderr.write(chunk)
    sys.stderr.flush()

seq = 2
for i in range(8):
    emit(seq, "tool.call", {"call_id": f"pre_{i}", "tool": "Bash", "arguments": {"command": f"python3 step_{i}.py"}})
    seq += 1
# First check at 120K tokens -> CONTINUE (`last_check_ctx` becomes 120_000):
emit(seq, "model.call.completed", {"call_index": 1, "model": "claude-opus-5-5", "usage": {"input_tokens": 120000, "output_tokens": 200, "cost": 1.0}})
seq += 1

# Simulate context compaction shrinking input_tokens from 120K down to 20K:
emit(seq, "tool.call", {"call_id": "comp_1", "tool": "Bash", "arguments": {"command": "echo compacted"}})
seq += 1
emit(seq, "model.call.completed", {"call_index": 2, "model": "claude-opus-5-5", "usage": {"input_tokens": 20000, "output_tokens": 100, "cost": 0.2}})
seq += 1

# Grow by +55K tokens post-compaction to 75K (still < old 120K peak, >= 20K + 50K interval!):
emit(seq, "tool.call", {"call_id": "post_1", "tool": "Bash", "arguments": {"command": "python3 sweep.py # POST_COMPACTION_SWEEP"}})
seq += 1
emit(seq, "model.call.completed", {"call_index": 3, "model": "claude-opus-5-5", "usage": {"input_tokens": 75000, "output_tokens": 100, "cost": 0.5}})
time.sleep(5.0)
"#,
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_nc, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let bin = env!("CARGO_BIN_EXE_nanoclimb");
    let out = Command::new(bin)
        .args([
            "--cd",
            repo.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--legs",
            "1",
            "--referee-interval-secs",
            "0",
            "--leg-timeout",
            "20",
            "--yes",
            "Minimize cycles",
        ])
        .output()
        .expect("run compaction + stderr test");
    assert!(
        out.status.success(),
        "compaction test failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let st = read_status_json(&repo);
    let legs = st["completed_legs"].as_array().unwrap();
    assert_eq!(legs[0]["stop_reason"].as_str(), Some("plateau_reset"));
    assert_eq!(
        legs[0]["referee_checks"].as_array().unwrap().len(),
        2,
        "referee must re-anchor after 120K -> 20K compaction and fire at 75K!"
    );

    // 2. Concurrent budget reservation guard: with `--budget-usd 50 --leg-usd 40 --workers 2`,
    //    when Slot 0 reserves $40 (`unreserved = $10 < $20 = leg_usd / 2`), Slot 1 must WAIT for
    //    Slot 0 to finish (at $10 actual spend, leaving $40!) and then get a full $40 cap rather
    //    than immediately launching an amputated $10 leg concurrently!
    let repo_bud = stage_sample_repo(&root.join("bud"));
    let mock_bud = root.join("mock_bud_nc.py");
    fs::write(
        &mock_bud,
        r#"#!/usr/bin/env python3
import json, os, sys, time

args = sys.argv[1:]
os.chdir(args[args.index("-C") + 1])
prompt = sys.stdin.read()

def emit(seq, kind, payload):
    print(json.dumps({"protocol_version":1,"request_id":"rb","seq":seq,"type":kind,"payload":payload}), flush=True)

emit(1, "input.accepted", {"session_id":f"sb-{os.getpid()}","turn_id":"t1","item_id":"i1","kind":"prompt"})
if "numeric stretch goal" in prompt:
    emit(2, "assistant.message", {"model_call_index": 1, "text": '{"target": 500, "direction": "below", "hint": "go"}'})
    emit(3, "run.completed", {"status": "completed", "cost_usd": 0.01})
    sys.exit(0)

time.sleep(0.15)
# Spend $15 — an amputated $10 concurrent cap would kill this leg with `budget_reached`, whereas
# waiting for Slot 0's unused reservation gives Leg 2 a $35 cap so it completes cleanly!
emit(2, "model.call.completed", {"call_index": 1, "model": "claude-opus-5-5", "usage": {"input_tokens": 1000, "output_tokens": 100, "cost": 15.0}})
time.sleep(0.05)
emit(3, "run.completed", {"status": "completed", "cost_usd": 15.0})
"#,
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_bud, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let out_bud = Command::new(bin)
        .args([
            "--cd",
            repo_bud.to_str().unwrap(),
            "--nc",
            mock_bud.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--workers",
            "2",
            "--leg-usd",
            "40",
            "--budget-usd",
            "50",
            "--legs",
            "2",
            "--no-referee",
            "--yes",
            "Minimize cycles",
        ])
        .output()
        .expect("run budget wait test");
    assert!(out_bud.status.success());
    let st_bud = read_status_json(&repo_bud);
    let bud_legs = st_bud["completed_legs"].as_array().unwrap();
    assert_eq!(bud_legs.len(), 2);
    assert!(
        bud_legs
            .iter()
            .all(|l| l["stop_reason"].as_str() == Some("completed")),
        "Leg 2 should wait for Slot 0's unused reservation ($35 cap) instead of launching with a $10 crumb cap: {bud_legs:?}"
    );

    drop(remove_tree_force(&root));
}

#[test]
fn worker_leg_root_hides_eval_spec_checkpoints_and_supports_ipc_overrides() {
    let root = make_temp_dir("host-eval-isolation");
    let repo = stage_sample_repo(&root);
    let mock_nc = root.join("mock_ipc_audit_nc.py");
    fs::write(
        &mock_nc,
        r#"#!/usr/bin/env python3
import json, os, pathlib, shutil, subprocess, sys

args = sys.argv[1:]
work_dir = pathlib.Path(args[args.index("-C") + 1]).resolve()
os.chdir(work_dir)
_ = sys.stdin.read()

leg_root = work_dir.parent
shim = pathlib.Path(shutil.which("nanoclimb-eval")).resolve()
shim_txt = shim.read_text()
assert "--ipc-dir" in shim_txt, f"expected --ipc-dir shim, got: {shim_txt}"
assert "verify.py" not in shim_txt, f"eval_command leaked in shim: {shim_txt}"
assert "host-leg-" not in shim_txt, f"host-leg path leaked in shim: {shim_txt}"

FORBIDDEN = {"eval_spec.json", "best_score.json", "best_candidate", "eval_events.jsonl", "base"}

def assert_leg_root_clean(stage_label: str):
    top_names = {p.name for p in leg_root.iterdir()}
    leaked = top_names & FORBIDDEN
    assert not leaked, f"{stage_label}: forbidden host eval files visible in leg_root: {leaked} (all={top_names})"

assert_leg_root_clean("before nanoclimb-eval")

# 1. Default workspace evaluation (`nanoclimb-eval`)
open("solver.py", "w").write("def answer():\n    return 42\n\ndef cycles():\n    return 140\n")
res1 = subprocess.run(["nanoclimb-eval"], capture_output=True, text=True, check=True)
assert "score = 140 cycles" in res1.stderr and "new session best" in res1.stderr, res1.stderr

# 2. Out-of-tree file override (`nanoclimb-eval $TMPDIR/cand.py`)
cand_file = pathlib.Path(os.environ["TMPDIR"]) / "cand_file.py"
cand_file.write_text("def answer():\n    return 42\n\ndef cycles():\n    return 95\n")
res2 = subprocess.run(["nanoclimb-eval", str(cand_file)], capture_output=True, text=True, check=True)
assert "score = 95 cycles" in res2.stderr and "new session best" in res2.stderr, res2.stderr

# 3. Out-of-tree directory override (`nanoclimb-eval $TMPDIR/cand_dir`) + `nc-eval` compat alias
cand_dir = pathlib.Path(os.environ["TMPDIR"]) / "cand_dir"
cand_dir.mkdir(exist_ok=True)
(cand_dir / "solver.py").write_text("def answer():\n    return 42\n\ndef cycles():\n    return 72\n")
res3 = subprocess.run(["nc-eval", str(cand_dir)], capture_output=True, text=True, check=True)
assert "score = 72 cycles" in res3.stderr and "new session best" in res3.stderr, res3.stderr

assert_leg_root_clean("after 3 nanoclimb-eval checkpoints")

print(json.dumps({"protocol_version":1,"request_id":"rs","seq":1,"type":"input.accepted","payload":{"session_id":"s-sock"}}), flush=True)
print(json.dumps({"protocol_version":1,"request_id":"rs","seq":2,"type":"model.call.completed","payload":{"call_index":1,"model":"claude-opus-5-5","usage":{"input_tokens":1000,"output_tokens":100,"cost":0.5}}}), flush=True)
print(json.dumps({"protocol_version":1,"request_id":"rs","seq":3,"type":"run.completed","payload":{"status":"completed","cost_usd":0.5}}), flush=True)
"#,
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_nc, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let bin = env!("CARGO_BIN_EXE_nanoclimb");
    let out = Command::new(bin)
        .args([
            "--cd",
            repo.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--unit",
            "cycles",
            "--legs",
            "1",
            "--no-referee",
            "--yes",
            "Minimize cycles",
        ])
        .output()
        .expect("run socket isolation e2e test");
    assert!(
        out.status.success(),
        "socket isolation e2e failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    let st = read_status_json(&repo);
    assert_eq!(st["incumbent_score"].as_f64(), Some(72.0));
    assert!(
        fs::read_to_string(repo.join("solver.py"))
            .unwrap()
            .contains("return 72")
    );

    drop(remove_tree_force(&root));
}

#[test]
fn v4_high_width_swarm_concurrency_live_pool_cap_bar80_and_no_false_island_credit() {
    // 0. `--version` prints `nanoclimb 0.4.0`.
    let mut v_out = Vec::new();
    let mut v_err = Vec::new();
    dispatch(["--version".to_owned()], &mut v_out, &mut v_err).expect("version flag");
    let v_str = String::from_utf8(v_out).unwrap();
    assert_eq!(
        v_str.trim(),
        "nanoclimb 0.4.0",
        "unexpected version banner: {v_str}"
    );

    let root = make_temp_dir("v4-scaling-and-bar80");

    // 1. High-width swarm concurrency (`--workers 12 --leg-usd 45 --budget-usd 180`):
    //    Previously, upfront `$45` reservations only allowed `4` workers (`4 * $45 = $180`) to run
    //    concurrently while slots 5..12 sat starved in `WaitForInflight`!
    //    In v4, all `12` workers launch concurrently in Wave 1 (`12 * $15 = $180`) AND share the
    //    live `$180` pool ceiling in real time.
    let repo_wide = stage_sample_repo(&root.join("wide12"));
    let barrier_dir = root.join("barrier12");
    fs::create_dir_all(&barrier_dir).unwrap();
    let eval_count_file = root.join("wide_eval.count");
    let count_eval_sh = repo_wide.join("count_eval.sh");
    fs::write(
        &count_eval_sh,
        format!(
            "#!/bin/sh\nset -eu\necho x >> '{}'\nPYTHONPATH=. python3 tests/verify.py\n",
            eval_count_file.display()
        ),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&count_eval_sh, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let mock_wide = root.join("mock_wide12.py");
    fs::write(
        &mock_wide,
        format!(
            r#"#!/usr/bin/env python3
import json, os, pathlib, subprocess, sys, time

args = sys.argv[1:]
os.chdir(args[args.index("-C") + 1])
prompt = sys.stdin.read()
bdir = pathlib.Path({bdir:?})

assert os.environ.get("NANOCODE_CLAUDE_ORCHESTRATION") == "direct"
assert os.environ.get("NANOCODE_CODEX_ORCHESTRATION") == "direct"
assert not os.path.exists(".nc_drain"), ".nc_drain leaked into workspace!"
assert not os.path.exists("nohup.out"), "nohup.out leaked into workspace!"

def emit(seq, kind, payload):
    print(json.dumps({{"protocol_version":1,"request_id":"rw12","seq":seq,"type":kind,"payload":payload}}), flush=True)

emit(1, "input.accepted", {{"session_id":f"s-{{os.getpid()}}","turn_id":"t1","item_id":"i1","kind":"prompt"}})

if "numeric stretch goal" in prompt:
    emit(2, "assistant.message", {{"model_call_index": 1, "text": '{{"target": 150, "direction": "below", "hint": "go"}}'}})
    emit(3, "run.completed", {{"status": "completed", "cost_usd": 0.01}})
    sys.exit(0)

slot = int(os.environ.get("NANOCLIMB_WORKER_SLOT", "0"))
if "Stretch target:" not in prompt:
    # Wave 1: register arrival and wait up to 2.5s for ALL 12 slots to be alive simultaneously!
    (bdir / f"slot_{{slot}}").write_text("1")
    deadline = time.time() + 2.5
    while len(list(bdir.glob("slot_*"))) < 12 and time.time() < deadline:
        time.sleep(0.02)
    simultaneous = len(list(bdir.glob("slot_*")))
    assert simultaneous == 12, f"expected all 12 workers active concurrently in Wave 1, only saw {{simultaneous}}!"
    if slot == 0:
        open("solver.py", "w").write("def answer():\n    return 42\n\ndef cycles():\n    return 250\n")
        subprocess.run(["nanoclimb-eval"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        (bdir / "eval_250_done").write_text("1")
    else:
        eval_wait = time.time() + 2.5
        while not (bdir / "eval_250_done").exists() and time.time() < eval_wait:
            time.sleep(0.02)
    # Slots 1..11 do NOT touch `solver.py` and do NOT call `nanoclimb-eval` -> harvest must skip untouched `work_dir`!
    emit(2, "model.call.completed", {{"call_index": 1, "model": "claude-opus-5-5", "usage": {{"input_tokens": 1000, "output_tokens": 50, "cost": 10.0}}}})
    emit(3, "run.completed", {{"status": "completed", "cost_usd": 10.0}})
else:
    # Wave 2 (`seed = 250`): evaluate unmodified inherited seed `250` once without improving ->
    # must NOT falsely credit `improved_island = true` on slots whose old island score was 1000!
    subprocess.run(["nanoclimb-eval"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    emit(2, "model.call.completed", {{"call_index": 1, "model": "claude-opus-5-5", "usage": {{"input_tokens": 1000, "output_tokens": 50, "cost": 10.0}}}})
    emit(3, "run.completed", {{"status": "completed", "cost_usd": 10.0}})
"#,
            bdir = barrier_dir.to_string_lossy()
        ),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_wide, fs::Permissions::from_mode(0o755)).unwrap();
    }

    fs::write(repo_wide.join(".nc_drain"), "1").unwrap();
    fs::write(repo_wide.join("nohup.out"), "old log").unwrap();

    let bin = env!("CARGO_BIN_EXE_nanoclimb");
    let out_wide = Command::new(bin)
        .args([
            "--cd",
            repo_wide.to_str().unwrap(),
            "--nc",
            mock_wide.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "./count_eval.sh",
            "--min",
            "--unit",
            "cycles",
            "--workers",
            "12",
            "--leg-usd",
            "45",
            "--budget-usd",
            "180",
            "--legs",
            "13",
            "--no-referee",
            "--yes",
            "Minimize cycles",
        ])
        .output()
        .expect("run 12-worker v4 concurrency test");
    assert!(
        out_wide.status.success(),
        "wide12 failed:\nstderr:\n{}",
        String::from_utf8_lossy(&out_wide.stderr)
    );
    let st_wide = read_status_json(&repo_wide);
    assert_eq!(st_wide["incumbent_score"].as_f64(), Some(250.0));
    let wide_legs = st_wide["completed_legs"].as_array().unwrap();
    assert_eq!(wide_legs.len(), 13);
    // Leg 13 (Wave 2) inherited 250 and evaluated 250 unmodified -> must NOT get `improved_island: true`!
    let leg13 = wide_legs
        .iter()
        .find(|l| l["leg"].as_u64() == Some(13))
        .unwrap();
    assert_eq!(leg13["starting_score"].as_f64(), Some(250.0));
    assert_eq!(leg13["leg_best_score"].as_f64(), Some(250.0));
    assert_eq!(
        leg13["improved_island"].as_bool(),
        Some(false),
        "evaluating unmodified inherited 250 global seed must not falsely credit improved_island!"
    );
    // Verify the 11 untouched Wave-1 `work_dir`s did NOT trigger 11 redundant end-of-leg `count_eval.sh` runs:
    let eval_invocations = fs::read_to_string(&eval_count_file)
        .unwrap()
        .lines()
        .count();
    assert!(
        eval_invocations <= 7,
        "untouched work_dirs caused redundant evaluations: got {eval_invocations} eval runs!"
    );

    // 2. Referee threshold 80 & decision guard:
    //    Check #1: `(80, "CONTINUE")` -> must NOT reset because decision is CONTINUE!
    //    Check #2: `(78, "RESET")` -> must NOT reset because 78 < 80!
    //    Check #3: `(80, "RESET")` -> MUST reset because decision == RESET and 80 >= 80!
    let repo_ref = stage_sample_repo(&root.join("bar80"));
    let ref_seq_file = root.join("bar80.seq");
    let mock_ref = root.join("mock_bar80.py");
    fs::write(
        &mock_ref,
        format!(
            r#"#!/usr/bin/env python3
import json, os, pathlib, sys, time

args = sys.argv[1:]
os.chdir(args[args.index("-C") + 1])
prompt = sys.stdin.read()
seq_file = pathlib.Path({sf:?})

def emit(seq, kind, payload):
    print(json.dumps({{"protocol_version":1,"request_id":"r80","seq":seq,"type":kind,"payload":payload}}), flush=True)

emit(1, "input.accepted", {{"session_id":"s80","turn_id":"t1","item_id":"i1","kind":"prompt"}})
if "Recommend `\"decision\": \"RESET\"` ONLY when BOTH are clearly true" in prompt:
    idx = int(seq_file.read_text()) + 1 if seq_file.exists() else 1
    seq_file.write_text(str(idx))
    if idx == 1:
        reply = json.dumps({{"plateau_score": 80, "decision": "CONTINUE", "reason": "Score 80 but explicit CONTINUE."}})
    elif idx == 2:
        reply = json.dumps({{"plateau_score": 78, "decision": "RESET", "reason": "78 below 80 bar."}})
    else:
        reply = json.dumps({{"plateau_score": 80, "decision": "RESET", "reason": "Claude quantized 80 RESET plateau."}})
    emit(2, "assistant.message", {{"model_call_index": 1, "text": reply}})
    emit(3, "run.completed", {{"status": "completed", "cost_usd": 0.01}})
    sys.exit(0)

seq = 2
for step_i in range(8):
    emit(seq, "tool.call", {{"call_id": f"s_{{step_i}}", "tool": "Bash", "arguments": {{"command": "echo step"}}}})
    seq += 1
for call_idx, ctx in [(1, 60000), (2, 120000), (3, 180000)]:
    emit(seq, "tool.call", {{"call_id": f"m_{{call_idx}}", "tool": "Bash", "arguments": {{"command": "echo sweep"}}}})
    seq += 1
    emit(seq, "model.call.completed", {{"call_index": call_idx, "model": "claude-opus-5-5", "usage": {{"input_tokens": ctx, "output_tokens": 100, "cost": 0.5}}}})
    seq += 1
    time.sleep(0.15)
time.sleep(5.0)
"#,
            sf = ref_seq_file.to_string_lossy()
        ),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_ref, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let out_ref = Command::new(bin)
        .args([
            "--cd",
            repo_ref.to_str().unwrap(),
            "--nc",
            mock_ref.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--legs",
            "1",
            "--referee-interval-secs",
            "0",
            "--leg-timeout",
            "20",
            "--yes",
            "Minimize cycles",
        ])
        .output()
        .expect("run bar80 referee test");
    assert!(out_ref.status.success());
    let st_ref = read_status_json(&repo_ref);
    let ref_legs = st_ref["completed_legs"].as_array().unwrap();
    assert_eq!(ref_legs[0]["stop_reason"].as_str(), Some("plateau_reset"));
    let checks = ref_legs[0]["referee_checks"].as_array().unwrap();
    assert_eq!(
        checks.len(),
        3,
        "Check 1 (80 CONTINUE) and Check 2 (78 RESET) must continue; Check 3 (80 RESET) must reset: {checks:?}"
    );

    // 3. Real-time shared pool budget ceiling (`LivePoolBudget`):
    //    4 concurrent workers each with `--leg-usd 45` and shared `--budget-usd 30`: when each worker
    //    streams `$10` (`4 * $10 = $40 >= $30`), `LivePoolBudget` halts active workers promptly at
    //    `budget_reached` rather than letting 4 workers burn `4 * $45 = $180`!
    let repo_cap = stage_sample_repo(&root.join("live-cap"));
    let mock_cap = root.join("mock_live_cap.py");
    fs::write(
        &mock_cap,
        r#"#!/usr/bin/env python3
import json, os, sys, time

args = sys.argv[1:]
os.chdir(args[args.index("-C") + 1])
_ = sys.stdin.read()

def emit(seq, kind, payload):
    print(json.dumps({"protocol_version":1,"request_id":"rlc","seq":seq,"type":kind,"payload":payload}), flush=True)

emit(1, "input.accepted", {"session_id":f"slc-{os.getpid()}","turn_id":"t1","item_id":"i1","kind":"prompt"})
for step_i in range(1, 10):
    emit(step_i + 1, "model.call.completed", {"call_index": step_i, "model": "claude-opus-5-5", "usage": {"input_tokens": 1000, "output_tokens": 100, "cost": 4.0}})
    time.sleep(0.08)
emit(20, "run.completed", {"status": "completed", "cost_usd": 36.0})
"#,
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_cap, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let out_cap = Command::new(bin)
        .args([
            "--cd",
            repo_cap.to_str().unwrap(),
            "--nc",
            mock_cap.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--workers",
            "4",
            "--leg-usd",
            "45",
            "--budget-usd",
            "30",
            "--no-referee",
            "--yes",
            "Minimize cycles",
        ])
        .output()
        .expect("run live shared pool cap test");
    assert!(out_cap.status.success());
    let st_cap = read_status_json(&repo_cap);
    let total_spent: f64 = st_cap["total_spent_usd"].as_str().unwrap().parse().unwrap();
    assert!(
        (30.0..=48.0).contains(&total_spent),
        "live shared pool cap ($30) should halt 4x$36 workers near ~$32-$44 instead of $144, got ${total_spent}"
    );

    drop(remove_tree_force(&root));
}

#[test]
fn no_codesign_default_and_referee_gated_resume_across_premature_worker_halts() {
    let root = make_temp_dir("resume-and-codesign");
    let bin = env!("CARGO_BIN_EXE_nanoclimb");

    // 1. Conflicting `--no-codesign` + `--codesign` must fail CLI validation cleanly:
    let repo_opt = stage_sample_repo(&root.join("codesign-opt"));
    let conflict = Command::new(bin)
        .args([
            "init",
            "--cd",
            repo_opt.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--codesign",
            "--no-codesign",
        ])
        .output()
        .expect("run conflicting codesign flags");
    assert!(!conflict.status.success());

    // 2. `--codesign` opt-in suppresses `--no-codesign`:
    let mock_codesign = root.join("mock_codesign_optin.py");
    fs::write(
        &mock_codesign,
        r#"#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
assert "--no-codesign" not in args, f"--codesign opt-in failed to suppress --no-codesign: {args}"
assert "--codesign" not in args, f"--codesign must not be forwarded literally to nanocode: {args}"
os.chdir(args[args.index("-C") + 1])
_ = sys.stdin.read()
print(json.dumps({"protocol_version":1,"request_id":"rcs","seq":1,"type":"input.accepted","payload":{"session_id":"scs"}}), flush=True)
print(json.dumps({"protocol_version":1,"request_id":"rcs","seq":2,"type":"run.completed","payload":{"status":"completed","cost_usd":0.10}}), flush=True)
"#,
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_codesign, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let out_cs = Command::new(bin)
        .args([
            "--cd",
            repo_opt.to_str().unwrap(),
            "--nc",
            mock_codesign.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--codesign",
            "--no-referee",
            "--legs",
            "1",
            "--yes",
            "Minimize cycles",
        ])
        .output()
        .expect("run --codesign opt-in test");
    assert!(
        out_cs.status.success(),
        "--codesign run failed:\n{}",
        String::from_utf8_lossy(&out_cs.stderr)
    );

    // 3. Multi-turn referee-gated `--resume` across premature worker exits + full cross-leg amnesia on reset:
    let repo_res = stage_sample_repo(&root.join("resume-e2e"));
    let mock_res = root.join("mock_resume_nc.py");
    fs::write(
        &mock_res,
        r##"#!/usr/bin/env python3
import json, os, pathlib, subprocess, sys

args = sys.argv[1:]
assert "--no-codesign" in args, f"expected default --no-codesign in {args}"
resume_id = args[args.index("--resume") + 1] if "--resume" in args else None
ephemeral = "--ephemeral" in args
os.chdir(args[args.index("-C") + 1])
prompt = sys.stdin.read()

def emit(seq, kind, payload):
    print(json.dumps({"protocol_version":1,"request_id":"rres","seq":seq,"type":kind,"payload":payload}), flush=True)

if "numeric stretch goal" in prompt:
    assert ephemeral and resume_id is None
    emit(1, "input.accepted", {"session_id":"s-hint","turn_id":"t1","item_id":"i1","kind":"prompt"})
    emit(2, "assistant.message", {"model_call_index": 1, "text": '{"target": 75, "direction": "below", "hint": "go"}'})
    emit(3, "run.completed", {"status": "completed", "cost_usd": 0.01})
    sys.exit(0)

if "Recommend `\"decision\": \"RESET\"` ONLY when BOTH are clearly true" in prompt:
    assert ephemeral and resume_id is None
    # Verify turn-boundary referee sees cumulative steps across Turn 1 AND Turn 2+!
    assert "turn1_proto_step" in prompt, f"Turn 1 steps missing from cumulative referee prompt:\n{prompt}"
    assert "eval#1" in prompt and "400 [NEW BEST]" in prompt, f"Turn 1 eval missing:\n{prompt}"
    emit(1, "input.accepted", {"session_id":"s-ref","turn_id":"t1","item_id":"i1","kind":"prompt"})
    if "TURN3_SWEEP_PLATEAU" in prompt:
        reply = json.dumps({"plateau_score": 86, "decision": "RESET", "reason": "Exhausted local parameter tweaks at 92."})
    else:
        assert "turn2_arch_step" in prompt, f"Turn 2 steps missing from cumulative referee prompt:\n{prompt}"
        assert "140 [NEW BEST]" in prompt, f"Turn 2 eval missing:\n{prompt}"
        reply = json.dumps({"plateau_score": 22, "decision": "CONTINUE", "reason": "Just landed major architectural improvement to 140."})
    emit(2, "assistant.message", {"model_call_index": 1, "text": reply})
    emit(3, "run.completed", {"status": "completed", "cost_usd": 0.02})
    sys.exit(0)

# Worker execution:
assert not ephemeral, "Worker turn must not pass --ephemeral so --resume works inside isolated NANOCODE_HOME"
nc_home = pathlib.Path(os.environ["NANOCODE_HOME"])
tmp_dir = pathlib.Path(os.environ["TMPDIR"])
session_file = nc_home / "sim_session_state.json"
draft_tmp = tmp_dir / "draft_pass.py"
scratch_ws = pathlib.Path("scratch_notes.txt")
src = pathlib.Path("solver.py").read_text()

if "return 92" in src and resume_id is None:
    # Leg 2 after Leg 1's plateau_reset: verify 100% cross-leg amnesia across NANOCODE_HOME, TMPDIR, and workspace!
    assert not session_file.exists(), "NANOCODE_HOME session state leaked from Leg 1 into Leg 2!"
    assert not draft_tmp.exists(), "TMPDIR scratch file leaked from Leg 1 into Leg 2!"
    assert not scratch_ws.exists(), "Workspace scratch file leaked from Leg 1 into Leg 2!"
    pathlib.Path("solver.py").write_text("def answer():\n    return 42\n\ndef cycles():\n    return 78\n")
    subprocess.run(["nanoclimb-eval"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    emit(1, "input.accepted", {"session_id":"sess-astra-leg2","turn_id":"t1","item_id":"i1","kind":"prompt"})
    emit(2, "tool.call", {"call_id":"l2_1","tool":"Edit","arguments":{"file_path":"solver.py"}})
    emit(3, "model.call.completed", {"call_index":1,"model":"gpt-6.3-astra","usage":{"input_tokens":12000,"output_tokens":300,"cost":41.8}})
    emit(4, "run.completed", {"status":"completed","cost_usd":41.8})
    sys.exit(0)

if resume_id is None:
    # Leg 1, Turn 1: premature exit after 4 tool calls (< MIN_CALLS_BEFORE_REFEREE = 8) and $3 spend!
    assert not session_file.exists()
    session_file.write_text(json.dumps({"turn": 1}))
    draft_tmp.write_text("# in-leg tmp state\n")
    scratch_ws.write_text("turn 1 notes\n")
    pathlib.Path("solver.py").write_text("def answer():\n    return 42\n\ndef cycles():\n    return 400\n")
    subprocess.run(["nanoclimb-eval"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    emit(1, "input.accepted", {"session_id":"sess-astra-leg1","turn_id":"t1","item_id":"i1","kind":"prompt"})
    seq = 2
    for idx in range(4):
        emit(seq, "tool.call", {"call_id":f"t1_{idx}","tool":"Bash","arguments":{"command":f"python3 turn1_proto_step.py {idx}"}})
        seq += 1
    emit(seq, "model.call.completed", {"call_index":1,"model":"gpt-6.3-astra","usage":{"input_tokens":15000,"output_tokens":400,"cost":3.0}})
    emit(seq + 1, "run.completed", {"status":"completed","cost_usd":3.0})
    sys.exit(0)

assert resume_id == "sess-astra-leg1", f"expected --resume sess-astra-leg1, got {resume_id}"
assert "still active with budget remaining" in prompt, f"unexpected continuation prompt: {prompt}"
assert session_file.exists() and draft_tmp.exists() and scratch_ws.exists(), "in-leg state lost across --resume!"
state = json.loads(session_file.read_text())
turn_num = state["turn"] + 1
session_file.write_text(json.dumps({"turn": turn_num}))

emit(1, "input.accepted", {"session_id":"sess-astra-leg1","turn_id":f"t{turn_num}","item_id":"i1","kind":"prompt"})
if turn_num == 2:
    # Leg 1, Turn 2: 6 more tool calls (10 cumulative >= 8!), 20K tokens (< 25K 5% tick on 500K window so only turn-boundary referee fires!), improves 400 -> 140, halts early again!
    pathlib.Path("solver.py").write_text("def answer():\n    return 42\n\ndef cycles():\n    return 140\n")
    subprocess.run(["nanoclimb-eval"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    seq = 2
    for idx in range(6):
        emit(seq, "tool.call", {"call_id":f"t2_{idx}","tool":"Bash","arguments":{"command":f"python3 turn2_arch_step.py {idx}"}})
        seq += 1
    emit(seq, "model.call.completed", {"call_index":1,"model":"gpt-6.3-astra","usage":{"input_tokens":20000,"output_tokens":500,"cost":4.0}})
    emit(seq + 1, "run.completed", {"status":"completed","cost_usd":4.0})
    sys.exit(0)

# Leg 1, Turn 3: improves 140 -> 92, then sweeps 4 times and halts -> turn-boundary referee returns RESET (86 >= 80)!
pathlib.Path("solver.py").write_text("def answer():\n    return 42\n\ndef cycles():\n    return 92\n")
subprocess.run(["nanoclimb-eval"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
seq = 2
for idx in range(4):
    emit(seq, "tool.call", {"call_id":f"t3_{idx}","tool":"Bash","arguments":{"command":f"python3 sweep.py {idx} # TURN3_SWEEP_PLATEAU"}})
    seq += 1
emit(seq, "model.call.completed", {"call_index":1,"model":"gpt-6.3-astra","usage":{"input_tokens":24000,"output_tokens":400,"cost":5.0}})
emit(seq + 1, "run.completed", {"status":"completed","cost_usd":5.0})
"##,
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_res, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let out_res = Command::new(bin)
        .args([
            "--cd",
            repo_res.to_str().unwrap(),
            "--nc",
            mock_res.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--unit",
            "cycles",
            "--model",
            "gpt-6.3-astra",
            "--code-mode",
            "--leg-usd",
            "42",
            "--legs",
            "2",
            "--referee-interval-secs",
            "0",
            "--yes",
            "Minimize cycles in solver.py",
        ])
        .output()
        .expect("run referee-gated resume e2e test");
    assert!(
        out_res.status.success(),
        "resume e2e failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_res.stdout),
        String::from_utf8_lossy(&out_res.stderr)
    );

    let st = read_status_json(&repo_res);
    assert_eq!(st["incumbent_score"].as_f64(), Some(78.0));
    let legs = st["completed_legs"].as_array().unwrap();
    assert_eq!(legs.len(), 2);

    // Leg 1: 3 sub-turns via `--resume sess-astra-leg1`, 2 turn-boundary referee checks (step 10 CONTINUE, step 14 RESET),
    // cumulative spend = $3 + $4 + $5 + 2 * $0.02 = $12.04, score progressed 1000 -> 400 -> 140 -> 92!
    assert_eq!(legs[0]["turns"].as_u64(), Some(3));
    assert_eq!(legs[0]["leg_best_score"].as_f64(), Some(92.0));
    assert_eq!(legs[0]["stop_reason"].as_str(), Some("plateau_reset"));
    assert_eq!(legs[0]["spent_usd"].as_str(), Some("12.04"));
    let ref_checks = legs[0]["referee_checks"].as_array().unwrap();
    assert_eq!(ref_checks.len(), 2);
    assert_eq!(ref_checks[0]["tool_calls"].as_u64(), Some(10));
    assert_eq!(ref_checks[0]["decision"].as_str(), Some("CONTINUE"));
    assert_eq!(ref_checks[1]["tool_calls"].as_u64(), Some(14));
    assert_eq!(ref_checks[1]["decision"].as_str(), Some("RESET"));

    // Leg 2: inherited 92.0 with full cross-leg amnesia, reached 78.0 in 1 turn ($41.00 + $0.01 hint = $41.01, <= $0.99 left < min_continue):
    assert_eq!(legs[1]["starting_score"].as_f64(), Some(92.0));
    assert_eq!(legs[1]["leg_best_score"].as_f64(), Some(78.0));
    assert_eq!(legs[1]["turns"].as_u64(), Some(1));

    drop(remove_tree_force(&root));
}

#[test]
fn eval_serial_prevents_concurrent_eval_overlap_across_parallel_workers() {
    let root = make_temp_dir("eval-serial");
    let repo = root.join("repo");
    fs::create_dir_all(&repo).unwrap();
    fs::write(repo.join("solver.py"), "SCORE = 100.0\n").unwrap();

    let lock_file = root.join("exclusive_gpu.lock");
    let overlap_flag = root.join("overlap_detected");
    let eval_script = root.join("exclusive_eval.py");
    fs::write(
        &eval_script,
        format!(
            r#"import os, pathlib, sys, time
lock = pathlib.Path({:?})
overlap = pathlib.Path({:?})
try:
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
except FileExistsError:
    overlap.write_text("OVERLAP\n")
    sys.stderr.write("CONCURRENT EVAL OVERLAP DETECTED\n")
    sys.exit(2)
try:
    time.sleep(0.25)
    ns = {{}}
    exec(pathlib.Path("solver.py").read_text(), ns)
    print(f"SCORE: {{ns['SCORE']}}")
finally:
    lock.unlink(missing_ok=True)
"#,
            lock_file.to_string_lossy(),
            overlap_flag.to_string_lossy(),
        ),
    )
    .unwrap();

    let mock_nc = root.join("mock_nc_serial.py");
    fs::write(
        &mock_nc,
        r#"#!/usr/bin/env python3
import json, os, pathlib, subprocess, sys

args = sys.argv[1:]
if "-C" in args:
    os.chdir(args[args.index("-C") + 1])

prompt = sys.stdin.read()
def emit(seq, typ, payload):
    print(json.dumps({"protocol_version":1,"request_id":"r1","seq":seq,"type":typ,"payload":payload}), flush=True)

if "stretch target" in prompt.lower() and "json" in prompt.lower():
    emit(1, "assistant.message", {"text": json.dumps({"target": 60, "direction": "minimize", "hint": "below 60"})})
    emit(2, "run.completed", {"status":"completed","cost_usd":0.01})
    sys.exit(0)

slot = int(os.environ.get("NANOCLIMB_WORKER_SLOT", "0"))
new_score = 70.0 - slot * 5.0
pathlib.Path("solver.py").write_text(f"SCORE = {new_score}\n")
res = subprocess.run(["nanoclimb-eval"], capture_output=True, text=True)
if res.returncode != 0:
    sys.stderr.write(res.stderr)
    sys.exit(1)
emit(1, "model.call.completed", {"call_index":1,"model":"claude-opus-5-5","usage":{"input_tokens":4000,"output_tokens":200,"cost":1.0}})
emit(2, "run.completed", {"status":"completed","cost_usd":1.0})
"#,
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_nc, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let bin = env!("CARGO_BIN_EXE_nanoclimb");
    let eval_cmd = format!("python3 '{}'", eval_script.display());
    let out = Command::new(bin)
        .args([
            "--cd",
            repo.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            &eval_cmd,
            "--min",
            "--workers",
            "2",
            "--eval-serial",
            "--legs",
            "2",
            "--no-referee",
            "--yes",
            "Minimize score with serialized GPU eval",
        ])
        .output()
        .expect("run eval-serial e2e test");
    assert!(
        out.status.success(),
        "eval-serial failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !overlap_flag.exists(),
        "eval-serial allowed overlapping concurrent evaluations"
    );
    let st = read_status_json(&repo);
    assert_eq!(st["incumbent_score"].as_f64(), Some(65.0));

    // Reject conflicting --eval-serial + --eval-concurrency 2:
    let mut o = Vec::new();
    let mut e = Vec::new();
    let bad = dispatch(
        [
            "run",
            "--cd",
            repo.to_str().unwrap(),
            "--eval-serial",
            "--eval-concurrency",
            "2",
        ]
        .into_iter()
        .map(str::to_owned),
        &mut o,
        &mut e,
    );
    assert!(bad.is_err());

    drop(remove_tree_force(&root));
}

#[test]
fn heldout_eval_blocks_boundary_goodharting_without_leaking_diagnostics() {
    let root = make_temp_dir("heldout-gate");
    let repo = root.join("repo");
    fs::create_dir_all(&repo).unwrap();
    fs::write(repo.join("solver.py"), "SCORE = 100.0\nHELDOUT_OK = True\n").unwrap();

    let primary_eval = root.join("primary_eval.py");
    fs::write(
        &primary_eval,
        r#"import pathlib
ns = {}
exec(pathlib.Path("solver.py").read_text(), ns)
print(f"SCORE: {ns['SCORE']}")
"#,
    )
    .unwrap();
    let heldout_eval = root.join("heldout_eval.py");
    fs::write(
        &heldout_eval,
        r#"import pathlib, sys
ns = {}
exec(pathlib.Path("solver.py").read_text(), ns)
if not ns.get("HELDOUT_OK", False):
    sys.stderr.write("SECRET_OLED_SCENE_H3_P999=9_DO_NOT_LEAK\n")
    sys.exit(1)
print(f"SCORE: {ns['SCORE'] + 1.5}")
"#,
    )
    .unwrap();

    let worker_eval_log = root.join("worker_eval_stderr.txt");
    let mock_nc = root.join("mock_nc_heldout.py");
    fs::write(
        &mock_nc,
        format!(
            r#"#!/usr/bin/env python3
import json, os, pathlib, subprocess, sys

args = sys.argv[1:]
if "-C" in args:
    os.chdir(args[args.index("-C") + 1])
_ = sys.stdin.read()

def emit(seq, typ, payload):
    print(json.dumps({{"protocol_version":1,"request_id":"r1","seq":seq,"type":typ,"payload":payload}}), flush=True)

# Candidate 1: 80.0 (passes held-out) -> should be checkpointed & preserved!
pathlib.Path("solver.py").write_text("SCORE = 80.0\nHELDOUT_OK = True\n")
r1 = subprocess.run(["nanoclimb-eval"], capture_output=True, text=True)
assert r1.returncode == 0, r1.stderr

# Candidate 2: 50.0 (Goodharts primary, FAILS hidden held-out) -> must NOT overwrite Candidate 1
# and must NOT leak SECRET_OLED diagnostics!
pathlib.Path("solver.py").write_text("SCORE = 50.0\nHELDOUT_OK = False\n")
r2 = subprocess.run(["nanoclimb-eval"], capture_output=True, text=True)
assert r2.returncode == 0, r2.stderr

pathlib.Path({:?}).write_text(r1.stderr + "\n---\n" + r2.stdout + "\n" + r2.stderr)
emit(1, "model.call.completed", {{"call_index":1,"model":"gpt-6.3-astra","usage":{{"input_tokens":5000,"output_tokens":300,"cost":1.0}}}})
emit(2, "run.completed", {{"status":"completed","cost_usd":1.0}})
"#,
            worker_eval_log.to_string_lossy(),
        ),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_nc, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let bin = env!("CARGO_BIN_EXE_nanoclimb");
    let primary_cmd = format!("python3 '{}'", primary_eval.display());
    let heldout_cmd = format!("python3 '{}'", heldout_eval.display());
    let out = Command::new(bin)
        .args([
            "--cd",
            repo.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            &primary_cmd,
            "--heldout-eval",
            &heldout_cmd,
            "--min",
            "--legs",
            "1",
            "--no-referee",
            "--yes",
            "Minimize score without failing hidden heldout",
        ])
        .output()
        .expect("run heldout e2e test");
    assert!(
        out.status.success(),
        "heldout e2e failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // Candidate 1 (80.0) was preserved as incumbent; Candidate 2 (50.0) was blocked even though
    // it remained in `work/solver.py` at leg end!
    let st = read_status_json(&repo);
    assert_eq!(st["incumbent_score"].as_f64(), Some(80.0));
    assert_eq!(st["heldout_eval_enabled"].as_bool(), Some(true));
    assert_eq!(st["eval_telemetry"]["heldout_checks"].as_u64(), Some(2));
    assert_eq!(st["eval_telemetry"]["heldout_passed"].as_u64(), Some(1));
    assert_eq!(st["eval_telemetry"]["heldout_rejections"].as_u64(), Some(1));
    assert_eq!(
        st["eval_telemetry"]["last_heldout_score"].as_f64(),
        Some(81.5)
    );

    // Worker output saw opaque rejection and ZERO leakage of held-out stderr:
    let seen_by_worker = fs::read_to_string(&worker_eval_log).unwrap();
    assert!(seen_by_worker.contains("not promoted: failed hidden verification"));
    assert!(
        !seen_by_worker.contains("SECRET_OLED"),
        "heldout diagnostics leaked into worker output: {seen_by_worker}"
    );

    // `nanoclimb eval --best --heldout` confirms heldout_passed=true and parses optional score:
    let mut eval_out = Vec::new();
    let mut eval_err = Vec::new();
    dispatch(
        [
            "eval",
            "--cd",
            repo.to_str().unwrap(),
            "--best",
            "--heldout",
        ]
        .into_iter()
        .map(str::to_owned),
        &mut eval_out,
        &mut eval_err,
    )
    .expect("eval --best --heldout");
    let eval_json: Value = serde_json::from_slice(&eval_out).unwrap();
    assert_eq!(eval_json["score"].as_f64(), Some(80.0));
    assert_eq!(eval_json["heldout_passed"].as_bool(), Some(true));
    assert_eq!(eval_json["heldout_score"].as_f64(), Some(81.5));

    drop(remove_tree_force(&root));
}

#[test]
fn noise_floor_max_keep_bytes_and_gitignore_exclude_workspace_snapshot() {
    let root = make_temp_dir("noise-and-gitignore");
    let repo = root.join("repo");
    fs::create_dir_all(repo.join("target/debug")).unwrap();
    fs::create_dir_all(repo.join(".zig-cache/o")).unwrap();
    fs::create_dir_all(repo.join("extra_artifacts")).unwrap();
    fs::write(repo.join(".gitignore"), "target/\n.zig-cache/\n").unwrap();
    fs::write(repo.join("solver.py"), "SCORE = 100.0\n").unwrap();
    fs::write(repo.join("target/debug/huge.bin"), "ignored-build-artifact").unwrap();
    fs::write(repo.join(".zig-cache/o/cache.bin"), "ignored-zig-cache").unwrap();
    fs::write(repo.join("extra_artifacts/junk.dat"), "excluded-via-flag").unwrap();

    // Initialize git repo so `.gitignore` is active via `git ls-files --ignored`:
    let git_init = Command::new("git")
        .args(["init", "-q"])
        .current_dir(&repo)
        .status()
        .expect("git init");
    assert!(git_init.success());

    let eval_script = root.join("eval.py");
    fs::write(
        &eval_script,
        r#"import pathlib
ns = {}
exec(pathlib.Path("solver.py").read_text(), ns)
print(f"SCORE: {ns['SCORE']}")
"#,
    )
    .unwrap();

    let mock_nc = root.join("mock_nc_noise.py");
    fs::write(
        &mock_nc,
        r#"#!/usr/bin/env python3
import json, os, pathlib, subprocess, sys

args = sys.argv[1:]
if "-C" in args:
    os.chdir(args[args.index("-C") + 1])
_ = sys.stdin.read()

def emit(seq, typ, payload):
    print(json.dumps({"protocol_version":1,"request_id":"r1","seq":seq,"type":typ,"payload":payload}), flush=True)

# Verify gitignored & --exclude directories were never copied into clean worker workspace:
assert not pathlib.Path("target").exists(), "target/ leaked into worker workspace"
assert not pathlib.Path(".zig-cache").exists(), ".zig-cache/ leaked into worker workspace"
assert not pathlib.Path("extra_artifacts").exists(), "extra_artifacts/ leaked into worker workspace"

# 1. Oversized blob (>120 bytes) must be rejected by --max-keep-bytes:
pathlib.Path("solver.py").write_text("SCORE = 10.0\n# " + ("A" * 300) + "\n")
r_blob = subprocess.run(["nanoclimb-eval"], capture_output=True, text=True)
assert r_blob.returncode != 0 and "max-keep-bytes" in r_blob.stderr, r_blob.stderr

# 2. Tiny 1% jitter improvement (100.0 -> 99.0) must NOT clear --min-rel-delta 0.05:
pathlib.Path("solver.py").write_text("SCORE = 99.0\n")
r_jitter = subprocess.run(["nanoclimb-eval"], capture_output=True, text=True)
assert r_jitter.returncode == 0, r_jitter.stderr

emit(1, "model.call.completed", {"call_index":1,"model":"claude-opus-5-5","usage":{"input_tokens":2000,"output_tokens":100,"cost":1.0}})
emit(2, "run.completed", {"status":"completed","cost_usd":1.0})
"#,
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_nc, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let bin = env!("CARGO_BIN_EXE_nanoclimb");
    let eval_cmd = format!("python3 '{}'", eval_script.display());
    let out = Command::new(bin)
        .args([
            "--cd",
            repo.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            &eval_cmd,
            "--min",
            "--min-rel-delta",
            "0.05",
            "--max-keep-bytes",
            "120",
            "--exclude",
            "extra_artifacts",
            "--legs",
            "1",
            "--no-referee",
            "--yes",
            "Verify noise floor, size gate, and gitignore exclusion",
        ])
        .output()
        .expect("run noise-floor e2e test");
    assert!(
        out.status.success(),
        "noise-floor e2e failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // Base snapshot also excluded gitignored & --exclude dirs:
    assert!(!repo.join(".nanoclimb/base/target").exists());
    assert!(!repo.join(".nanoclimb/base/.zig-cache").exists());
    assert!(!repo.join(".nanoclimb/base/extra_artifacts").exists());

    // 99.0 (1% gain) was below the 5% relative noise floor -> incumbent stayed at 100.0 & stall incremented:
    let st = read_status_json(&repo);
    assert_eq!(st["incumbent_score"].as_f64(), Some(100.0));
    assert_eq!(st["pool_consecutive_stalls"].as_u64(), Some(1));
    assert_eq!(st["min_rel_delta"].as_f64(), Some(0.05));
    assert_eq!(st["max_keep_bytes"].as_u64(), Some(120));

    drop(remove_tree_force(&root));
}

#[cfg(unix)]
#[test]
fn terminate_process_group_reaps_surviving_grandchild_processes() {
    let root = make_temp_dir("reap-grandchild");
    let repo = root.join("repo");
    fs::create_dir_all(&repo).unwrap();
    fs::write(repo.join("solver.py"), "SCORE = 100.0\n").unwrap();

    let eval_script = root.join("eval.py");
    fs::write(&eval_script, "print('SCORE: 100.0')\n").unwrap();

    let grandchild_pid_file = root.join("grandchild.pid");
    let mock_nc = root.join("mock_nc_grandchild.py");
    fs::write(
        &mock_nc,
        format!(
            r#"#!/usr/bin/env python3
import json, pathlib, signal, subprocess, sys, time

# Spawn a grandchild that traps/ignores SIGTERM so only group SIGKILL reaps it!
gc = subprocess.Popen(
    ["python3", "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
pathlib.Path({:?}).write_text(str(gc.pid))

# Emit cost exceeding leg cap ($1.00) so nanoclimb triggers terminate_process_group, then exit leader quickly on SIGTERM:
print(json.dumps({{"protocol_version":1,"request_id":"r1","seq":1,"type":"model.call.completed","payload":{{"call_index":1,"model":"claude-opus-5-5","usage":{{"input_tokens":5000,"output_tokens":200,"cost":2.0}}}}}}), flush=True)
time.sleep(5)
"#,
            grandchild_pid_file.to_string_lossy(),
        ),
    )
    .unwrap();
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_nc, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let bin = env!("CARGO_BIN_EXE_nanoclimb");
    let eval_cmd = format!("python3 '{}'", eval_script.display());
    let out = Command::new(bin)
        .args([
            "--cd",
            repo.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            &eval_cmd,
            "--min",
            "--leg-usd",
            "1",
            "--legs",
            "1",
            "--no-referee",
            "--yes",
            "Reap SIGTERM-ignoring grandchild",
        ])
        .output()
        .expect("run grandchild reap e2e test");
    assert!(
        out.status.success(),
        "grandchild reap e2e failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let pid_text = fs::read_to_string(&grandchild_pid_file)
        .expect("grandchild pid recorded")
        .trim()
        .to_owned();
    let alive = Command::new("/bin/kill")
        .args(["-s", "0", "--", &pid_text])
        .status()
        .is_ok_and(|s| s.success());
    assert!(
        !alive,
        "SIGTERM-ignoring grandchild PID {pid_text} survived terminate_process_group"
    );

    drop(remove_tree_force(&root));
}

#[test]
fn referee_prompt_ignores_rejected_subfloor_and_failed_evals() {
    let mut plan = Plan {
        goal: "Minimize latency".to_owned(),
        keep: vec!["solver.py".to_owned()],
        eval_command: "python3 eval.py".to_owned(),
        direction: Direction::Minimize,
        unit: "ms".to_owned(),
        baseline_score: 40.0,
        targets: Vec::new(),
        hint_first_leg: false,
        rationale: "test".to_owned(),
        leg_budget_usd: NanoUsd::parse_decimal("10").unwrap(),
        total_budget_usd: None,
        eval_timeout_secs: 60,
        heldout_eval_command: Some("python3 heldout.py".to_owned()),
        heldout_timeout_secs: Some(60),
        min_abs_delta: 0.0,
        min_rel_delta: 0.01,
        max_keep_bytes: None,
        exclude: Vec::new(),
    };
    let steps = vec![StepDigest {
        call_id: "c1".to_owned(),
        tool: "Bash".to_owned(),
        note: String::new(),
        command_summary: "nanoclimb-eval".to_owned(),
        output_summary: String::new(),
        is_code_write: false,
        at_secs: 60.0,
        duration_secs: Some(1.0),
    }];
    let evals = vec![
        // Baseline echo (should NOT be [NEW BEST]):
        LoggedEvalEvent {
            score: 40.0,
            improved: false,
            elapsed_secs: Some(60.0),
            heldout_passed: None,
            failed: false,
        },
        // Held-out rejected better primary score (must NOT be [NEW BEST] or update best_so_far):
        LoggedEvalEvent {
            score: 30.0,
            improved: false,
            elapsed_secs: Some(120.0),
            heldout_passed: Some(false),
            failed: false,
        },
        // Sub-floor gain (0.5% < 1.0% min_rel_delta; must NOT be [NEW BEST]):
        LoggedEvalEvent {
            score: 39.8,
            improved: false,
            elapsed_secs: Some(180.0),
            heldout_passed: None,
            failed: false,
        },
        // Failed primary eval (must appear as FAILED and NOT update best_so_far):
        LoggedEvalEvent {
            score: 0.0,
            improved: false,
            elapsed_secs: Some(240.0),
            heldout_passed: None,
            failed: true,
        },
    ];
    let prompt = build_two_gate_referee_prompt(&plan, 40.0, &evals, &steps, 300.0);
    let verified_line = prompt
        .lines()
        .find(|line| line.starts_with("Verified evaluations so far"))
        .expect("verified evaluations line");
    assert!(
        !verified_line.contains("[NEW BEST]"),
        "rejected/sub-floor/failed evals must not be marked [NEW BEST]: {verified_line}"
    );
    assert!(prompt.contains("eval#2@2.0m:30 [REJECTED]"));
    assert!(prompt.contains("eval#4@4.0m:FAILED"));
    assert!(prompt.contains("4 (2 valid, 1 failed, 1 rejected)"));
    assert!(prompt.contains("Best verified score so far: 40 ms (no verified improvement"));

    // Now add a real significant heldout-passing win (35.0 vs 40.0):
    plan.min_rel_delta = 0.01;
    let mut with_win = evals;
    with_win.push(LoggedEvalEvent {
        score: 35.0,
        improved: true,
        elapsed_secs: Some(360.0),
        heldout_passed: Some(true),
        failed: false,
    });
    let prompt2 = build_two_gate_referee_prompt(&plan, 40.0, &with_win, &steps, 400.0);
    assert!(prompt2.contains("eval#5@6.0m:35 [NEW BEST]"));
    assert!(prompt2.contains("Best verified score so far: 35 ms (improved over inherited seed"));
}

#[test]
fn baseline_probe_skips_heldout_failed_evals_logged_and_cli_heldout_exits_nonzero() {
    let root = make_temp_dir("heldout-cli-and-failed-log");
    let repo = root.join("repo");
    fs::create_dir_all(&repo).unwrap();
    fs::write(repo.join("solver.py"), "SCORE = 100.0\nGOOD = True\n").unwrap();

    let eval_script = root.join("eval.py");
    fs::write(
        &eval_script,
        r#"import pathlib, sys
ns = {}
exec(pathlib.Path("solver.py").read_text(), ns)
if ns.get("BROKEN"):
    sys.stderr.write("compile/test failure\n")
    sys.exit(1)
print(f"NANOCLIMB_SCORE={ns['SCORE']}")
"#,
    )
    .unwrap();

    let heldout_hits = root.join("heldout_hits.log");
    let heldout_script = root.join("heldout.py");
    fs::write(
        &heldout_script,
        format!(
            r#"import pathlib, sys
with open({:?}, "a") as fh:
    fh.write("hit\n")
ns = {{}}
exec(pathlib.Path("solver.py").read_text(), ns)
if not ns.get("GOOD", False):
    sys.exit(1)
print(f"NANOCLIMB_SCORE={{ns['SCORE'] + 1.0}}")
"#,
            heldout_hits.to_str().unwrap()
        ),
    )
    .unwrap();

    let mock_nc = root.join("mock_nc_baseline_and_fail.py");
    fs::write(
        &mock_nc,
        r#"#!/usr/bin/env python3
import json, os, subprocess, sys
args = sys.argv[1:]
if "--ephemeral" in args:
    assert "--direct-tools" not in args and "--code-mode" not in args, f"tool flags leaked to stateless call: {args}"
    print(json.dumps({"protocol_version":1,"request_id":"r","seq":1,"type":"assistant.message","payload":{"model_call_index":1,"text":"{\"plateau_score\":10,\"decision\":\"CONTINUE\",\"reason\":\"ok\"}"}}))
    print(json.dumps({"protocol_version":1,"request_id":"r","seq":2,"type":"run.completed","payload":{"status":"completed","cost_usd":0.01}}))
    sys.exit(0)
work_dir = args[args.index("-C") + 1]
os.chdir(work_dir)
_ = sys.stdin.read()
# 1. Baseline sanity probe (must NOT invoke held-out!):
r0 = subprocess.run(["nanoclimb-eval"], capture_output=True, text=True)
assert r0.returncode == 0
# 2. Broken candidate (primary eval fails; must be logged as eval_failed!):
open("solver.py", "w").write("SCORE = 50.0\nBROKEN = True\n")
r1 = subprocess.run(["nanoclimb-eval"], capture_output=True, text=True)
assert r1.returncode != 0
# 3. Valid improvement passing held-out:
open("solver.py", "w").write("SCORE = 80.0\nGOOD = True\n")
r2 = subprocess.run(["nanoclimb-eval"], capture_output=True, text=True)
assert r2.returncode == 0
print(json.dumps({"protocol_version":1,"request_id":"r1","seq":1,"type":"input.accepted","payload":{"session_id":"s1"}}))
print(json.dumps({"protocol_version":1,"request_id":"r1","seq":2,"type":"run.completed","payload":{"status":"completed","cost_usd":0.10}}))
"#,
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_nc, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let eval_cmd = format!("python3 {}", eval_script.display());
    let heldout_cmd = format!("python3 {}", heldout_script.display());
    let bin = env!("CARGO_BIN_EXE_nanoclimb");
    let out = Command::new(bin)
        .args([
            "--cd",
            repo.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            &eval_cmd,
            "--heldout-eval",
            &heldout_cmd,
            "--min",
            "--leg-usd",
            "1",
            "--legs",
            "1",
            "--no-apply",
            "--no-referee",
            "--yes",
            "Verify baseline heldout skip and failed eval logging",
        ])
        .output()
        .expect("run heldout skip test");
    assert!(
        out.status.success(),
        "run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // Held-out must have been hit ONLY at init baseline verification (1) + candidate 80.0
    // (1 in WorkerEvalServer + 1 in harvest = 3 total; NOT for the in-leg unmodified baseline probe!):
    let hits = fs::read_to_string(&heldout_hits).unwrap();
    assert_eq!(
        hits.lines().count(),
        3,
        "in-leg baseline probe should not invoke heldout; got hits:\n{hits}"
    );

    let st = read_status_json(&repo);
    assert_eq!(st["eval_telemetry"]["evals_attempted"].as_u64(), Some(3));
    assert_eq!(st["eval_telemetry"]["evals_passed"].as_u64(), Some(2));
    assert_eq!(st["eval_telemetry"]["evals_failed"].as_u64(), Some(1));
    assert_eq!(st["eval_telemetry"]["heldout_checks"].as_u64(), Some(1));
    assert_eq!(st["eval_telemetry"]["heldout_passed"].as_u64(), Some(1));
    assert_eq!(
        st["eval_telemetry"]["last_heldout_score"].as_f64(),
        Some(81.0)
    );

    // Now write a heldout-failing workspace file and assert `nanoclimb eval --heldout` prints
    // `heldout_passed: false` JSON AND returns Err (non-zero CLI exit)!
    fs::write(repo.join("solver.py"), "SCORE = 60.0\nGOOD = False\n").unwrap();
    let mut eval_out = Vec::new();
    let mut eval_err = Vec::new();
    let res = dispatch(
        ["eval", "--cd", repo.to_str().unwrap(), "--heldout"]
            .into_iter()
            .map(str::to_owned),
        &mut eval_out,
        &mut eval_err,
    );
    assert!(
        res.is_err(),
        "eval --heldout must exit non-zero when held-out fails"
    );
    let eval_json: Value = serde_json::from_slice(&eval_out).unwrap();
    assert_eq!(eval_json["score"].as_f64(), Some(60.0));
    assert_eq!(eval_json["heldout_passed"].as_bool(), Some(false));

    drop(remove_tree_force(&root));
}

#[test]
fn oauth_preflight_rejects_expired_claude_token_and_skips_non_claude_or_api_key() {
    let root = make_temp_dir("oauth-preflight");
    let fake_claude = root.join("claude_expired");
    fs::create_dir_all(&fake_claude).unwrap();
    fs::write(
        fake_claude.join(".credentials.json"),
        r#"{"claudeAiOauth":{"accessToken":"sk-ant-oat01-old","refreshToken":"sk-ant-ort01-secret","expiresAt":1000000000000}}"#,
    )
    .unwrap();

    let repo = stage_sample_repo(&root);
    let mock_nc = root.join("noop_nc.py");
    fs::write(
        &mock_nc,
        r#"#!/usr/bin/env python3
import json, sys
_ = sys.stdin.read()
print(json.dumps({"protocol_version":1,"request_id":"r1","seq":1,"type":"input.accepted","payload":{"session_id":"s1"}}))
print(json.dumps({"protocol_version":1,"request_id":"r1","seq":2,"type":"run.completed","payload":{"status":"completed","cost_usd":0.05}}))
"#,
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&mock_nc, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let bin = env!("CARGO_BIN_EXE_nanoclimb");
    // 1. Claude model with expired OAuth and no API key must fail fast:
    let out_expired = Command::new(bin)
        .env("CLAUDE_CONFIG_DIR", &fake_claude)
        .env_remove("ANTHROPIC_API_KEY")
        .args([
            "--cd",
            repo.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--keep",
            "solver.py",
            "--eval",
            "PYTHONPATH=. python3 tests/verify.py",
            "--min",
            "--model",
            "claude-opus-5-5",
            "--legs",
            "1",
            "--no-referee",
            "--yes",
            "Test expired oauth",
        ])
        .output()
        .expect("run expired oauth test");
    assert!(
        !out_expired.status.success(),
        "expected expired Claude OAuth to fail fast"
    );
    let stderr_expired = String::from_utf8_lossy(&out_expired.stderr);
    assert!(
        stderr_expired.contains("authentication failed:") && stderr_expired.contains("expired"),
        "expected clear auth failure message, got: {stderr_expired}"
    );

    // 2. Non-Claude model (gpt-6.3-astra) ignores unrelated stale Claude OAuth:
    let out_gpt = Command::new(bin)
        .env("CLAUDE_CONFIG_DIR", &fake_claude)
        .env_remove("ANTHROPIC_API_KEY")
        .args([
            "run",
            "--cd",
            repo.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--model",
            "gpt-6.3-astra",
            "--legs",
            "1",
            "--no-referee",
        ])
        .output()
        .expect("run gpt model with stale claude oauth");
    assert!(
        out_gpt.status.success(),
        "non-Claude model should not be blocked by stale Claude OAuth:\n{}",
        String::from_utf8_lossy(&out_gpt.stderr)
    );

    // 3. Claude model with ANTHROPIC_API_KEY set skips OAuth expiry check:
    let out_apikey = Command::new(bin)
        .env("CLAUDE_CONFIG_DIR", &fake_claude)
        .env("ANTHROPIC_API_KEY", "sk-ant-api-test-key")
        .args([
            "run",
            "--cd",
            repo.to_str().unwrap(),
            "--nc",
            mock_nc.to_str().unwrap(),
            "--model",
            "claude-opus-5-5",
            "--legs",
            "1",
            "--no-referee",
        ])
        .output()
        .expect("run claude model with API key");
    assert!(
        out_apikey.status.success(),
        "ANTHROPIC_API_KEY should bypass Claude OAuth expiry check:\n{}",
        String::from_utf8_lossy(&out_apikey.stderr)
    );

    drop(remove_tree_force(&root));
}
