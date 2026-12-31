"""The router's compiled FMA chains, from `cuobjdump -sass -fun <narrow_kernel<4, NW>>` listings: router_chains.py FILE...

Bit-identical logits need, for each of the 4 rows, one chain of 160 fused multiply-adds a lane (5,120 products / 32 lanes),
each adding to the one before, whatever the warps a block. The source fixes the order of the products (j up, then i up) and
nvcc without -use_fast_math may not reorder them; this checks that the compiled code holds 4 unbroken chains of 160.
"""
import re
import sys

INS = re.compile(r"/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)\s*([^;]*);")


def reg(s):
    m = re.search(r"\bR(\d+|Z)\b", s)
    return m.group(1) if m else None


def chains(path):
    """The longest FMA chains, in program order: a chain follows its accumulator register and ends where that is overwritten."""
    live, seen = {}, []
    for line in open(path, errors="replace"):
        m = INS.search(line)
        if not m:
            continue
        op, rest = m.group(1).split(".")[0], m.group(2)
        args = [a.strip() for a in rest.split(",")]
        d = reg(args[0]) if args else None
        if op == "FFMA" and len(args) >= 4:
            n = live.pop(reg(args[3]), 0)
            live[d] = n + 1
            seen.append(n + 1)
            if n:
                seen.remove(n)
        elif op == "MOV" and len(args) == 2 and reg(args[1]) in live:
            live[d] = live[reg(args[1])]
        elif d in live and op not in ("SHFL", "ST", "STG", "STS"):
            del live[d]
    return sorted(seen, reverse=True)


for p in sys.argv[1:]:
    print(p.rsplit("/", 1)[-1], "longest FMA chains:", chains(p)[:8])
