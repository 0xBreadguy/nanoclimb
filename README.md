# NanoClimb (`nanoclimb`)

Automated clean-reset, qualitative Two-Gate plateau-referee, and asynchronous parallel swarm optimization runner for [`nanocode`](https://github.com/nanocodexyz/nanocode).

NanoClimb turns any repository with an objective numeric evaluator into an autonomous single-agent or multi-worker optimization loop (`nanoclimb init` + `nanoclimb run`), driving `nanocode exec --json --no-codesign --no-subagents` while enforcing clean-artifact amnesia across leg resets, referee-gated `--resume` continuation on premature turn exits, host-isolated ground-truth evaluation, tiered numeric stretch targets, and qualitative plateau resets.

---

## Motivation & Empirical Summary

Across `1,700+` autonomous coding-agent sessions (`100B+` context tokens, `$46.5K+` API compute) on Anthropic's VLIW SIMD scheduling challenge (`perf_takehome.py`) and Paradigm's Rust `Prop-AMM` market-making benchmark, four empirical failure modes dominated continuous single-agent and free-form swarm harnesses:

1. **The `$20` Single-Session Plasticity Cliff**: Continuous coding sessions discover nearly all macro-architectural breakthroughs in their first `~$15–$20`, then spend `~90%` of remaining turns running local parameter/seed sweeps around their initial design.
2. **Non-Code Handoff Poisoning**: Carrying outgoing prose summaries, `results.tsv` / `.git` ledgers, leftover sweep scripts (`sa.py`), or hidden `~/.claude` memory notes across resets collapses structural breakthrough rates (`27.8% -> 0.0%`), whereas passing **only the best verified code artifact(s)** won `14/14` prospective paired trials across `Claude Opus 5.5` on Rust `Prop-AMM` (`6/6`) and `Gemini 4 Neon` on VLIW (`8/8`, combined $p = 0.00012$).
3. **Premature Cross-Generation Satisfaction**: Forgetting alone restores plasticity, and hinting alone without forgetting went `0/75` below `900` VLIW cycles; combining clean-code resets with **stateless numeric stretch targets** (zero algorithmic prose) compounds super-additively (`8x–10x` faster frontier arrival).
4. **Numeric Stall-Clock Failure & Free-Form Swarm Herding**: Fixed dollar cutoffs amputate deep frontier rewrites while numeric drought timers fail to fire on `+1`-cycle sweep trickles, and free-form group chat broadcasts local-sweep lock-in and false theoretical lower-bound proofs. Replacing both with a **number-free Two-Gate qualitative referee** and **asynchronous greedy global-best code sharing** reached **`880` VLIW cycles at `$270` (`K=4`)** and **`873` cycles at `K=16`** from `147,734`-cycle scratch (`~15x–22x` cheaper than a `$4,500` `128`-agent communicating swarm).

---

## Architecture & Enforced Invariants

```text
Host State (.nanoclimb/ — strictly outside worker leg_root)
├── base/                 Immutable clean snapshot of repository at `init`
├── best/                 Global-best verified submission (`--keep` files only)
├── plan.json             Goal, keep files, eval command, direction, hot-editable `total_budget_usd`
├── state.json            Incumbent score, per-slot lineages, completed leg telemetry
├── history.jsonl         Append-only completed leg records + referee check verdicts
├── eval_events.jsonl     Durable timestamped evaluation & live pool-spend stream
└── scratch/
    ├── host-leg-XXXX/    Host-only checkpoints, `eval_events.jsonl`, `referee_events.jsonl`
    └── leg-XXXX/         Worker sandbox root (wiped completely on every reset)
        ├── work/         Clean repo copy + current seed `keep` file(s) (no .git/.claude/ledgers)
        ├── bin/          Read-only `nanoclimb-eval` IPC shim (no eval_command or host paths)
        └── agent_home/   Disposable `NANOCODE_HOME`, `TMPDIR`, and `0400` refresh-stripped creds
```

1. **Zero-Proxy Setup & Host-Isolated `nanoclimb-eval` IPC**:
   - When `--keep`, `--eval`, and `--min` / `--max` are passed to `nanoclimb init`, setup is 100% deterministic with zero LLM calls and zero agent-authored benchmark scripts. When omitted on an unfamiliar repo, a guarded Setup Agent wraps the repository's existing test command verbatim into a `0555` read-only judge script.
   - Inside a leg, `base/`, `eval_spec.json`, `best_candidate/`, and `referee_events.jsonl` live strictly outside `leg_root`. Workers invoke `nanoclimb-eval [optional_candidate_path]` (which also evaluates out-of-tree `/tmp/candidate.py` files or directories non-destructively without overwriting the working copy). Requests cross a minimal IPC channel to `WorkerEvalServer` on the host, which evaluates in a fresh throwaway tree, atomically checkpoints any new session best, and promotes breakthroughs into the global swarm seed registry **mid-leg** while the discovering worker continues running.
2. **Total Workspace, `HOME`, `/tmp`, and OAuth Isolation + Referee-Gated `--resume` Continuation**:
   - Every leg runs inside a fresh workspace copy stripped of `.git`, `.nanoclimb`, `.claude`, `.nanocode`, `.agents`, `nohup.out`, experiment ledgers, and scratch scripts, with `--no-codesign` enabled by default (`--codesign` to opt back in) so one-shot SWE wrap-up nudges do not cause models to clean up scratch files and halt prematurely after a single verification.
   - `stage_isolated_agent_home` stages a disposable per-leg `NANOCODE_HOME`, `CLAUDE_CONFIG_DIR`, and `TMPDIR` (wiped completely on every leg reset) containing **only** owner-read-only (`0400`) regular-file copies of auth credentials—never symlinks to mutable host files—with single-use OAuth `refreshToken` fields stripped whenever an `accessToken` is present so concurrent workers cannot trigger OAuth refresh-token rotation races, and runs a provider-scoped OAuth `expiresAt` pre-flight check before launching Claude legs. If a worker voluntarily wraps up a turn early while leg/pool budget remains, NanoClimb consults the Two-Gate Referee and either ends the leg immediately (`RESET >= threshold`) or resumes the same in-leg session via `nanocode exec --resume <session_id>`.
3. **Multi-Aggression Stateless Numeric Stretch Targets**:
   - Leg 1 from an unoptimized starter baseline runs unhinted (`--hint-first-leg` overrides this when starting from pre-optimized seeds).
   - Subsequent resets run a stateless same-model stretch-hint call that sees only the task summary and verified score trajectory and emits **one concrete numeric target** with zero algorithmic prose.
   - Parallel greedy swarm slots (`--workers K`, `K > 1`) automatically diversify across **`tight` (`~1.5–3%`)**, **`medium` (`~4–6%`)**, and **`bold` (`~8–12%`)** target tiers simultaneously on the shared incumbent (stepping down toward `tight` after stalled waves), while single-agent (`--workers 1`) and `--swarm-mode isolated` lineages stay on `medium` / `tight` without gambling solo generations on `bold` moonshots.
4. **Live `+5%` Context + `12m` Wall-Clock Two-Gate Referee & Mechanical Stall Headroom**:
   - Triggered every `+5%` of the model's context window (automatically re-anchoring across context compaction) *or* every `12` minutes of quiet wall-clock (`sleep` polling loops on background sweep scripts), a stateless same-model referee evaluates two qualitative gates—*(1) past initial build-and-test calibration* and *(2) locked into local tuning on a frozen architecture*—given elapsed time, `[NEW BEST]`-preserving evaluation history with `@Xm` timestamps, per-step durations (including in-flight running time), and worker `Thought:` notes.
   - Resets fire only when `decision == "RESET" && plateau_score >= 80`, reaping the entire process group cleanly.
   - Consecutive stalled waves keep the calibrated `80` bar fixed (avoiding LLM score-quantization ceilings near `~88`) and instead add **`+10%` mechanical context-window headroom** (`0% -> 10% -> 20% -> 30% -> 40%`) before referee checks begin.
5. **Direct Native Tool Orchestration, High-Width Swarm Concurrency & Live Hot-Editable Budgets**:
   - Direct native tools (`--direct-tools Edit,Write,Read,Bash` with `NANOCODE_CLAUDE_ORCHESTRATION=direct` and `NANOCODE_CODEX_ORCHESTRATION=direct`) are enabled by default; pass `--code-mode` to opt into `nanocode` JS Code-Mode (`TurnTelemetry` deduplicates outer `exec` wrappers and parallel tool spans automatically in both modes).
   - `LivePoolBudget` tracks committed and in-flight nano-USD across all worker threads in real time, sizing Wave-1 reservations by empirical rolling spend rather than locking the full `$45` outer per-leg safety cap up front so high-width pools (`K = 12..32+`) launch all workers concurrently. Editing `total_budget_usd` in `.nanoclimb/plan.json` updates a live pool's ceiling immediately without restarting.

---

## Quick Start

### Prerequisites

- Rust `1.97+` (`2024` edition)
- [`nanocode`](https://github.com/nanocodexyz/nanocode) (`nanocode` or `nc` on `$PATH`, `~/.nanocode/bin/nanocode`, or specified via `--nc` / `$NANOCLIMB_NC`)

### Install & Try the Bundled Example

```sh
cargo install --path .

# Deterministic zero-LLM setup on the bundled toy VLIW scheduling example (baseline = 448 cycles):
nanoclimb init --cd examples/toy-schedule \
  --keep schedule.py \
  --eval "python3 eval.py" \
  --min --unit cycles \
  "Minimize VLIW clock cycles for n=64 in schedule.py"

# Re-verify current workspace or incumbent best in an isolated throwaway copy:
nanoclimb eval --cd examples/toy-schedule
nanoclimb status --cd examples/toy-schedule
```

### Single-Agent & Parallel Swarm Runs

```sh
# 1. Deterministic setup wrapping a repository's ground-truth evaluator:
nanoclimb init \
  --keep perf_takehome.py \
  --eval "python3 eval_official.py" \
  --min --unit cycles \
  "Minimize VLIW SIMD clock cycles in perf_takehome.py"

# 2. Single-agent clean-reset climb ($100 budget):
nanoclimb run --budget-usd 100 --model claude-opus-5-5

# 3. 4-worker Asynchronous Greedy Swarm ($400 shared pool budget):
nanoclimb run --workers 4 --budget-usd 400 --model claude-opus-5-5

# 4. Inspect live/final JSON telemetry or verify the best saved artifact:
nanoclimb status
nanoclimb eval --best
```

---

## CLI Reference

```text
usage:
  nanoclimb [OPTIONS] [GOAL...]         setup (if needed) and run dynamic clean-reset legs
  nanoclimb init [OPTIONS] [GOAL...]    initialize .nanoclimb/plan.json (deterministic when --keep/--eval/--min|max given)
  nanoclimb run [OPTIONS]               run single-agent or multi-worker swarm legs from .nanoclimb/plan.json
  nanoclimb eval [OPTIONS]              evaluate workspace (or --best) submission in a clean copy
  nanoclimb status [OPTIONS]            print JSON status of incumbent best, slots, and completed legs
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-C, --cd DIR` | `.` | Target repository root directory |
| `--state-dir DIR` | `<workspace>/.nanoclimb` | Host state directory (always excluded from worker copies) |
| `--nc BIN` | `$NANOCLIMB_NC` / `nanocode` / `nc` | Path to `nanocode` executable |
| `--model MODEL` | `nanocode` default | Worker, referee, and stretch-hint model (repeatable to round-robin across legs) |
| `--thinking LEVEL` | `nanocode` default | Thinking effort forwarded to worker `nanocode exec` |
| `--referee-thinking LVL` | `medium` | Thinking effort for stateless referee & stretch-hint calls |
| `--direct-tools` / `--code-mode` | `--direct-tools` | Offer `Edit,Write,Read,Bash` natively vs. `nanocode` JS Code-Mode |
| `--no-codesign` / `--codesign` | `--no-codesign` | Strip `nanocode` one-shot SWE prompt & wrap-up nudges vs. keeping `codesign` mode |
| `--workers N` | `1` | Parallel worker slots (`>1` runs asynchronous greedy global-best swarm) |
| `--eval-concurrency N` | `0` (unlimited) | Max concurrent clean evaluations across workers (`1` = strict serial) |
| `--eval-serial` | `false` | Shorthand for `--eval-concurrency 1` (exclusive GPU / hardware-timing evals) |
| `--swarm-mode MODE` | `greedy` | `greedy` (shared global best + mid-leg promotion) or `isolated` (independent chains) |
| `--seed-dir DIR` | — | Verify and seed worker slot lineages from external checkpoint directories (repeatable) |
| `--budget-usd USD` | — | Total USD cap across all legs (persisted to `plan.json`; hot-editable mid-run) |
| `--leg-usd USD` | `45` | Outer per-leg USD safety ceiling (Two-Gate referee resets earlier on plateau) |
| `--legs N` | `5 * workers` (if no `--budget-usd`) | Optional cap on total legs launched |
| `--plateau-threshold N` | `80` | Two-Gate referee confidence bar (`0..100`) required alongside `"RESET"` |
| `--referee-interval-secs S` | `720` | Max quiet wall-clock seconds between referee checks (`0` disables wall-clock fallback) |
| `--keep PATH` | Setup Agent | Relative submission file path preserved across resets (repeatable) |
| `--eval CMD` | Setup Agent | Read-only evaluator command (must exit `0` and print `NANOCLIMB_SCORE=<num>`, `SCORE: <num>`, JSON `{"score": <num>}`, or a trailing finite number) |
| `--heldout-eval CMD` | — | Host-only opaque promotion gate command (exit `0` = pass; never exposed to workers) |
| `--heldout-timeout S` | `--eval-timeout` | Per-heldout-evaluation timeout in seconds |
| `--min-abs-delta F` | `0` (`1e-9` floor) | Minimum absolute score improvement required to promote |
| `--min-rel-delta F` | `0` | Minimum relative score improvement fraction required to promote (e.g. `0.003` for `0.3%`) |
| `--max-keep-bytes N` | — | Reject submissions whose combined `--keep` file size exceeds `N` bytes |
| `--exclude PAT` | `.gitignore` | Extra relative path or glob excluded from workspace snapshot (repeatable; `.gitignore` honored automatically) |
| `--min` / `--max` | Setup Agent | Optimization direction (`--direction minimize\|maximize`) |
| `--unit NAME` | `""` | Metric unit label for prompts and telemetry (e.g. `cycles`, `avgEdge`) |
| `--hint-first-leg` | `false` | Emit a numeric stretch target on Leg 1 as well (recommended for pre-optimized seeds) |
| `--no-apply` | `false` | Keep winning artifacts in `.nanoclimb/best/` without copying back into the working tree |

---

## `nanocode` Workspace Compatibility & Testing

NanoClimb is written in `#![forbid(unsafe_code)]` Rust 2024 (`rust-version = "1.97"`, `clippy::pedantic`) and depends **only** on `serde` and `serde_json` (`default-features = false`). Moving this crate into `bin/nanoclimb` inside the [`nanocode`](https://github.com/nanocodexyz/nanocode) workspace requires only switching package metadata and `serde` / `serde_json` in `Cargo.toml` to `.workspace = true`.

Run the full formatting, lint, documentation, and mock-`nanocode` end-to-end test suite locally with:

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
cargo test --all-targets
```

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
