# Toy VLIW Schedule Example

A fast (~15ms), self-contained micro-scheduling benchmark for trying `nanoclimb` locally.

- **Submission file (`--keep`)**: `schedule.py` (unpipelined starter baseline = `448` cycles for `n=64`; theoretical 2-ALU / 1-MEM bound = `131` cycles).
- **Official evaluator (`--eval`)**: `python3 eval.py`

## Try It

```sh
# 1. Initialize deterministic plan (.nanoclimb/plan.json) with zero LLM calls:
nanoclimb init --cd examples/toy-schedule \
  --keep schedule.py \
  --eval "python3 eval.py" \
  --min --unit cycles \
  "Minimize VLIW clock cycles for n=64 in schedule.py"

# 2. Verify baseline score and inspect status:
nanoclimb eval --cd examples/toy-schedule
nanoclimb status --cd examples/toy-schedule

# 3. Run clean-reset optimization legs via nanocode:
nanoclimb run --cd examples/toy-schedule --budget-usd 10 --model claude-opus-5-5
```
