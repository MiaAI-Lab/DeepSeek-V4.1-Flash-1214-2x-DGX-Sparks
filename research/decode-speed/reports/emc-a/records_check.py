"""Compare every dsv41_sampling record of dsv41_1214_records.zig with what ptxas -v printed for this tree's sampling.cu.

    python3 records_check.py PTXAS_LOG RECORDS_ZIG
"""
import re
import sys

log = open(sys.argv[1]).read()
seen = {}
for m in re.finditer(r"Function properties for (\S+)\n\s+(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\n"
                     r"ptxas info\s+: Used (\d+) registers, used \d+ barriers(?:, \d+ bytes cumulative stack size)?(?:, (\d+) bytes smem)?", log):
    name, stack, stores, loads, regs, smem = m.groups()
    seen[name] = (int(regs), int(smem or 0), int(stack), int(stores) + int(loads))
bad = checked = 0
for m in re.finditer(r'entry\("dsv41_sampling", "([^"]+)", (\d+), (\d+), \d+, \w+, (\d+), (\d+), (\d+)\)', open(sys.argv[2]).read()):
    name, regs, static = m[1], int(m[4]), int(m[5])
    got = seen.get(name)
    checked += 1
    same = got is not None and got[:2] == (regs, static)
    bad += not same
    if not same or "emc_topk" in name:
        print(f"{'same' if same else 'DIFFERS':8s}{name}: record {regs} regs {static} B, ptxas {got}")
print(f"{checked} dsv41_sampling records checked, {bad} differ; {len(seen)} kernels compiled, "
      f"{sum(1 for v in seen.values() if v[3])} spill, stack frames: {sorted((k, v[2]) for k, v in seen.items() if v[2])}")
