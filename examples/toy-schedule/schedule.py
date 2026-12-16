"""Starter candidate for the toy 2-ALU / 1-MEM VLIW scheduling example.

`build_schedule(n_items)` returns a list of instruction bundles (1 bundle = 1 clock cycle).
Each bundle is a tuple of operations executed in parallel during that cycle:
  - ("LOAD", reg_dst, mem_idx)      # latency 2 cycles before `reg_dst` is readable; max 1 MEM op/cycle
  - ("MUL",  reg_dst, reg_a, const) # latency 1 cycle; max 2 ALU ops/cycle
  - ("ADD",  reg_dst, reg_a, const) # latency 1 cycle; max 2 ALU ops/cycle
  - ("STORE", mem_idx, reg_src)     # max 1 MEM op/cycle (shares MEM slot with LOAD)

Goal: For each item `i` in `0..n_items`, compute `out[i] = ((in[i] * 17 + 29) * 3 + 7) & 0xFFFF_FFFF`
in as few clock cycles as possible.
"""


def build_schedule(n_items: int) -> list[list[tuple]]:
    """Naive unpipelined serial baseline: 7 cycles per element (448 cycles for n_items=64)."""
    bundles: list[list[tuple]] = []
    for i in range(n_items):
        bundles.append([("LOAD", 0, i)])
        bundles.append([])  # wait 1 stall cycle for 2-cycle LOAD latency
        bundles.append([("MUL", 0, 0, 17)])
        bundles.append([("ADD", 0, 0, 29)])
        bundles.append([("MUL", 0, 0, 3)])
        bundles.append([("ADD", 0, 0, 7)])
        bundles.append([("STORE", i, 0)])
    return bundles
