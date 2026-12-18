#!/usr/bin/env python3
import json
import os
import pathlib
import re
import subprocess
import sys
import time

args = sys.argv[1:]
assert args[0] == "exec"
work_dir = "."
ephemeral = False
no_codesign = False
resume_id = None
i = 1
while i < len(args):
    if args[i] == "-C":
        work_dir = args[i + 1]
        i += 2
    elif args[i] == "--ephemeral":
        ephemeral = True
        i += 1
    elif args[i] == "--no-codesign":
        no_codesign = True
        i += 1
    elif args[i] == "--resume":
        resume_id = args[i + 1]
        i += 2
    elif args[i] in ("--model", "--thinking", "--direct-tools", "--claude-orchestration"):
        i += 2
    else:
        i += 1

assert no_codesign, f"nanoclimb should pass --no-codesign by default, got args={args}"
is_worker_turn = os.environ.get("NC_WORKER_SLOT") is not None
if is_worker_turn:
    assert not ephemeral, "Worker turns run inside disposable per-leg NANOCODE_HOME without --ephemeral so --resume works!"
else:
    assert ephemeral and resume_id is None, "Stateless helper calls must run with --ephemeral and without --resume!"
has_direct_flag = "--direct-tools" in args
if has_direct_flag:
    assert (
        os.environ.get("NANOCODE_CLAUDE_ORCHESTRATION") == "direct"
    ), "expected NANOCODE_CLAUDE_ORCHESTRATION=direct when --direct-tools is active"
else:
    assert (
        os.environ.get("NANOCODE_CLAUDE_ORCHESTRATION") != "direct"
    ), "unexpected NANOCODE_CLAUDE_ORCHESTRATION=direct in --code-mode"
os.chdir(work_dir)
prompt = sys.stdin.read()

# Invariant 1: No .git, .nanoclimb, or .claude directory may leak into a clean workspace copy.
assert not os.path.exists(".git"), ".git leaked into agent workspace"
assert not os.path.exists(".nanoclimb"), ".nanoclimb leaked into agent workspace"
assert not os.path.exists(".claude"), ".claude leaked into agent workspace"

# Invariant 2: NANOCODE_HOME and CLAUDE_CONFIG_DIR must be isolated per leg (zero persistent memory across resets!).
nc_home = os.environ.get("NANOCODE_HOME", "")
cl_home = os.environ.get("CLAUDE_CONFIG_DIR", "")
assert nc_home and os.path.isdir(nc_home), f"NANOCODE_HOME not isolated: {nc_home}"
assert cl_home and os.path.isdir(cl_home), f"CLAUDE_CONFIG_DIR not isolated: {cl_home}"
if resume_id is None:
    assert not os.path.exists(os.path.join(nc_home, "MEMORY_POISON.md")), "NANOCODE_HOME memory leaked across reset!"
    assert not os.path.exists(os.path.join(cl_home, "projects")), "CLAUDE_CONFIG_DIR projects memory leaked across reset!"
else:
    assert os.path.exists(os.path.join(nc_home, "MEMORY_POISON.md")), "in-leg NANOCODE_HOME state lost during --resume!"


def emit(seq, kind, payload):
    print(
        json.dumps(
            {
                "protocol_version": 1,
                "request_id": "req-1",
                "seq": seq,
                "type": kind,
                "payload": payload,
            }
        ),
        flush=True,
    )


emit(
    1,
    "input.accepted",
    {
        "session_id": f"sess-{os.getpid()}",
        "turn_id": "t1",
        "item_id": "i1",
        "kind": "prompt",
    },
)

# 1. Stateless Multi-Tier Stretch-Hint Generator call
if "You are setting a numeric stretch goal for one worker" in prompt:
    assert (
        "Session 1 best verified score: 1000 cycles" not in prompt
    ), f"Initial baseline leaked as Session 1 in stretch-hint prompt:\n{prompt}"
    m = re.search(r"current solution \(([0-9.]+)", prompt)
    cur = float(m.group(1)) if m else 200.0
    if "TIGHT NEAR-FRONTIER STEP" in prompt:
        frac = 0.90
    elif "BOLD PARADIGM-SHIFT STRETCH" in prompt:
        frac = 0.50
    else:
        frac = 0.60  # MEDIUM
    target = max(55.0, round(cur * frac))
    reply = json.dumps(
        {
            "target": target,
            "direction": "below",
            "hint": f"Aim below {int(target)} cycles via a structural change.",
        }
    )
    emit(2, "assistant.message", {"model_call_index": 1, "text": reply})
    emit(
        3,
        "run.completed",
        {"status": "completed", "cost_usd": 0.01, "cost_status": "reported_by_provider"},
    )
    sys.exit(0)

# 2. Stateless Two-Gate Referee call
if "Recommend `\"decision\": \"RESET\"` ONLY when BOTH are clearly true" in prompt:
    assert "elapsed wall-clock:" in prompt, f"Referee prompt missing wall-clock visibility:\n{prompt}"
    assert "[Step " in prompt and " | @" in prompt, f"Referee prompt missing step wall-clock tags:\n{prompt}"
    if "SWEEP_LOCKED_IN_MARKER" in prompt:
        reply = json.dumps(
            {
                "plateau_score": 84,
                "decision": "RESET",
                "reason": "Past initial prototype and locked into repetitive parameter sweeps.",
            }
        )
    else:
        reply = json.dumps(
            {
                "plateau_score": 25,
                "decision": "CONTINUE",
                "reason": "Actively building and calibrating new structural logic.",
            }
        )
    emit(2, "assistant.message", {"model_call_index": 1, "text": reply})
    emit(
        3,
        "run.completed",
        {"status": "completed", "cost_usd": 0.02, "cost_status": "reported_by_provider"},
    )
    sys.exit(0)

# 3. Setup Agent call (when deterministic flags aren't used)
if "nanoclimb_setup.json" in prompt:
    with open("nanoclimb_eval.sh", "w") as f:
        f.write("#!/bin/sh\nset -eu\nPYTHONPATH=. python3 tests/verify.py\n")
    with open("nanoclimb_setup.json", "w") as f:
        json.dump(
            {
                "goal": "Minimize solver.py cycles while keeping answer() == 42",
                "keep": ["solver.py"],
                "direction": "minimize",
                "unit": "cycles",
                "hint_first_leg": False,
                "rationale": "Wraps official tests/verify.py unmodified.",
            },
            f,
        )
    emit(2, "tool.call", {"call_id": "c1", "tool": "Write", "arguments": {}, "model_call_index": 1})
    emit(
        3,
        "run.completed",
        {"status": "completed", "cost_usd": 0.50, "cost_status": "reported_by_provider"},
    )
    sys.exit(0)

# 4. Worker leg execution: verify sandbox invariants!
if resume_id is None:
    assert not os.path.exists("scratch_sa_tuner.py"), "scratch tuner survived across leg reset!"
    assert not os.path.exists("results.tsv"), "results.tsv survived across leg reset!"
else:
    assert os.path.exists("scratch_sa_tuner.py"), "in-leg scratch file missing during --resume!"
    assert os.path.exists("results.tsv"), "in-leg results.tsv missing during --resume!"

parent = pathlib.Path(work_dir).parent
assert not (parent / "referee_events.jsonl").exists(), "referee_events.jsonl leaked into leg_root!"
assert not (parent / "referee_tmp").exists(), "referee_tmp leaked into leg_root!"
assert not (parent / "eval_spec.json").exists(), "eval_spec.json leaked into leg_root!"
assert not (parent / "base").exists(), "base snapshot leaked into leg_root!"

if resume_id is not None:
    emit(2, "run.completed", {"status": "completed", "cost_usd": 1.0, "cost_status": "reported_by_provider"})
    sys.exit(0)

open(os.path.join(nc_home, "MEMORY_POISON.md"), "w").write("Impossible below 951!\n")
os.makedirs(os.path.join(cl_home, "projects", "p1", "memory"), exist_ok=True)
open(os.path.join(cl_home, "projects", "p1", "memory", "floor.md"), "w").write("Floor is 951!\n")
open("scratch_sa_tuner.py", "w").write("# local tuner\n")
open("results.tsv", "w").write("1\t200\n")

current_solver = open("solver.py").read()

if "STALL_IGNORE_PEER" in current_solver:
    subprocess.run(["nanoclimb-eval"], check=True)
    emit(2, "tool.call", {"call_id": "c1", "tool": "Bash", "arguments": {}, "model_call_index": 1})
    emit(3, "run.completed", {"status": "completed", "cost_usd": 4.0, "cost_status": "reported_by_provider"})
    sys.exit(0)

if "FAST_LEADER" in current_solver:
    open("solver.py", "w").write("def answer():\n    return 42\n\ndef cycles():\n    return 90  # LEADER_90\n")
    subprocess.run(["nanoclimb-eval"], check=True)
    emit(2, "tool.call", {"call_id": "c1", "tool": "Edit", "arguments": {}, "model_call_index": 1})
    emit(3, "run.completed", {"status": "completed", "cost_usd": 4.0, "cost_status": "reported_by_provider"})
    sys.exit(0)

if "return 1000" in current_solver:
    # Leg 1 (unhinted): improve to 200 via out-of-tree `/tmp` candidate passed to `nanoclimb-eval <path>`
    # WITHOUT writing `work/solver.py` directly, proving `nanoclimb-eval <path>` auto-checkpoints!
    assert "Stretch target:" not in prompt, "Leg 1 should be unhinted when hint_first_leg=false"
    tmp_cand = os.path.join(os.environ["TMPDIR"], "out_of_tree_200.py")
    open(tmp_cand, "w").write("def answer():\n    return 42\n\ndef cycles():\n    return 200\n")
    subprocess.run(["nanoclimb-eval", tmp_cand], check=True)
    assert "return 1000" in open("solver.py").read(), "work/solver.py stayed untouched at 1000!"
    seq = 2
    for step_i in range(9):
        cid = f"c{step_i}"
        emit(
            seq,
            "tool.call",
            {
                "call_id": cid,
                "tool": "Bash",
                "arguments": {"command": f"python3 sweep.py --seed {step_i} # SWEEP_LOCKED_IN_MARKER"},
                "model_call_index": step_i + 1,
            },
        )
        seq += 1
        emit(
            seq,
            "tool.result",
            {"call_id": cid, "tool": "Bash", "status": "completed", "duration_ns": 1000, "result": "no gain", "structured_result": {}},
        )
        seq += 1
    emit(
        seq,
        "model.call.completed",
        {
            "call_index": 9,
            "model": "claude-opus-5-5",
            "usage": {
                "input_tokens": 60000,
                "input_tokens_details": {"cached_tokens": 50000, "cache_write_tokens": 5000},
                "output_tokens": 4000,
                "cost": 6.0,
            },
        },
    )
    time.sleep(5.0)
    sys.exit(0)

if "return 200" in current_solver:
    # Leg 2 (stalls=0 -> medium tier -> 200*0.60 = 120; min_ctx=0): referee fires at 60K >= 50K and resets!
    # Leg 3 (stalls=1 -> tight tier -> 200*0.90 = 180; min_ctx=100K): referee holds off at 60K < 100K so Leg 3 finishes to 80!
    assert (
        "below 120 cycles" in prompt or "below 180 cycles" in prompt
    ), f"expected tiered stretch hint (120 or 180), got: {prompt}"
    seq = 2
    for step_i in range(9):
        cid = f"c{step_i}"
        emit(
            seq,
            "tool.call",
            {
                "call_id": cid,
                "tool": "Bash",
                "arguments": {"command": f"python3 deep_refactor.py --pass {step_i} # SWEEP_LOCKED_IN_MARKER"},
                "model_call_index": step_i + 1,
            },
        )
        seq += 1
    emit(
        seq,
        "model.call.completed",
        {
            "call_index": 9,
            "model": "claude-opus-5-5",
            "usage": {"input_tokens": 60000, "output_tokens": 2000, "cost": 4.0},
        },
    )
    time.sleep(0.35)
    # Also verify no referee_events.jsonl was written inside leg_root even AFTER a referee check!
    assert not (parent / "referee_events.jsonl").exists(), "referee_events.jsonl leaked into leg_root!"
    open("solver.py", "w").write("def answer():\n    return 42\n\ndef cycles():\n    return 80\n")
    subprocess.run(["nanoclimb-eval"], check=True)
    emit(
        seq + 1,
        "run.completed",
        {"status": "completed", "cost_usd": 6.0, "cost_status": "reported_by_provider"},
    )
    sys.exit(0)

emit(2, "run.completed", {"status": "completed", "cost_usd": 1.0, "cost_status": "reported_by_provider"})
sys.exit(0)
