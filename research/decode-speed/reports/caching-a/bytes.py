"""Weight bytes one rank reads in one round, launch by launch, from the checkpoint's own headers.

Order and split: zig/src/families/deepseek_v41/block.zig windowWith, block_attn.zig attention, block_moe.zig, dspark_emit.zig.
U (distinct routed experts a layer) is an input: no trace exists. Everything else is counted, not estimated.
Run: python3 bytes.py
"""
import json
import re
import sys
from collections import OrderedDict

DSV = __file__.rsplit("/", 3)[0]
BW = 231e9          # bytes/s, the synthetic probe (brief)
L, W = 40, 2        # backbone layers, ranks
INDEX = [2, 8, 14, 20, 24, 28, 32, 36]
KV_SRC = {2: 2, 8: 2, 14: 2, 20: 1}     # layer -> compress ratio
ENGRAM = [1, 14]


def load():
    h = json.load(open(f"{DSV}/data/headers.json"))
    return {k: (v[2], v[3], v[4]) for k, v in h.items()}


def sizes(h):
    b = lambda n: h[n][0]
    s = OrderedDict()
    for i in range(L):
        p = f"layers.{i}."
        # name: (bytes a rank reads, "rep" when both ranks read the same bytes else "split")
        s[i] = OrderedDict(
            fn_attn=(b(p + "hc_attn_fn") // 2, "rep"),           # stored fp32, run as bf16 (s.L.hc.fn16)
            wq_a=(b(p + "attn.wq_a.trellis"), "rep"),
            wkv=(b(p + "attn.wkv.trellis"), "rep"),
            wq_b=(b(p + "attn.wq_b.trellis") // W, "split"),
            wo_a=(sum(b(p + f"attn.wo_a.slice.{g}.trellis") for g in range(8)) // W, "split"),
            wo_b=(b(p + "attn.wo_b.trellis") // W, "split"),
            fn_ffn=(b(p + "hc_ffn_fn") // 2, "rep"),
            gate=(b(p + "ffn.gate.weight"), "rep"),
            shared=(sum(b(p + f"ffn.shared_experts.w{j}.trellis") for j in (1, 2, 3)) // W, "split"),
            expert=(sum(b(p + f"ffn.experts.0.w{j}.trellis") for j in (1, 2, 3)) // W, "split"),
        )
        if i in INDEX:
            s[i]["ix_wq_b"] = (b(p + "attn.indexer.wq_b.trellis"), "rep")
            s[i]["ix_wp"] = (b(p + "attn.indexer.weights_proj.weight"), "rep")
        if i in KV_SRC:
            s[i]["comp"] = (b(p + "attn.compressor.wkv.weight") + (b(p + "attn.compressor.wgate.weight") if KV_SRC[i] == 2 else 0), "rep")
            s[i]["ix_wk"] = (b(p + "attn.indexer.wk.weight"), "rep")
        if i in ENGRAM:
            s[i]["engram"] = (b(p + "engram.wkv.weight") // W, "split")
    d = OrderedDict()
    for i in range(3):
        p = f"mtp.{i}."
        d[i] = OrderedDict(
            wkv_ingest=(b(p + "attn.wkv.trellis"), "rep"),       # the ingest reads it once, the pass again
            fn_attn=(b(p + "hc_attn_fn") // 2, "rep"),
            wq_a=(b(p + "attn.wq_a.trellis"), "rep"),
            wkv=(b(p + "attn.wkv.trellis"), "rep"),
            wq_b=(b(p + "attn.wq_b.trellis") // W, "split"),
            wo_a=(sum(b(p + f"attn.wo_a.slice.{g}.trellis") for g in range(8)) // W, "split"),
            wo_b=(b(p + "attn.wo_b.trellis") // W, "split"),
            fn_ffn=(b(p + "hc_ffn_fn") // 2, "rep"),
            gate=(b(p + "ffn.gate.weight"), "rep"),
            shared=(sum(b(p + f"ffn.shared_experts.w{j}.trellis") for j in (1, 2, 3)) // W, "split"),
            expert=(sum(b(p + f"ffn.experts.0.w{j}.trellis") for j in (1, 2, 3)) // W, "split"),
        )
    mp = [k for k in h if re.match(r"mtp\.\d+\.main_proj\.trellis", k)][0]
    d["main_proj"] = (b(mp), "rep")
    head = b("head.trellis") // W
    return s, d, head


def main():
    h = load()
    s, d, head = sizes(h)
    mb = lambda x: x / 1e6
    ms = lambda x: 1e3 * x / BW

    print("## one backbone layer, MB a rank (layer 5: plain; expert = one routed expert)")
    print("  " + ", ".join(f"{k} {mb(v[0]):.2f}{'*' if v[1] == 'rep' else ''}" for k, v in s[5].items()) + "   (* the same bytes on both ranks)")
    tot, rep = OrderedDict(), OrderedDict()
    for i in range(L):
        for k, (n, kind) in s[i].items():
            if k == "expert":
                continue
            tot[k] = tot.get(k, 0) + n
            if kind == "rep":
                rep[k] = rep.get(k, 0) + n
    fixed = sum(tot.values()) + head
    ex = sum(s[i]["expert"][0] for i in range(L))
    print("\n## verification window, MB a rank")
    for k, n in tot.items():
        print(f"  {k:9s} {mb(n):8.1f}  {ms(n):5.2f} ms  {'both ranks read the same bytes' if k in rep else 'split'}")
    print(f"  head      {mb(head):8.1f}  {ms(head):5.2f} ms  split")
    print(f"  fixed     {mb(fixed):8.1f}  {ms(fixed):5.2f} ms   (brief: 3,009.8)")
    print(f"  one distinct routed expert on every layer {mb(ex):.1f} MB = {ms(ex):.2f} ms   (brief: 256.6)")
    r = sum(rep.values())
    print(f"  read by both ranks alike {mb(r):.1f} MB; half of it is the most a perfect split could save: {mb(r/2):.1f} MB = {ms(r/2):.2f} ms")

    dt = OrderedDict()
    for i in range(3):
        for k, (n, kind) in d[i].items():
            if k != "expert":
                dt[k] = dt.get(k, 0) + n
    dfix = sum(dt.values()) + d["main_proj"][0] + head
    dex = sum(d[i]["expert"][0] for i in range(3))
    drep = d["main_proj"][0] + sum(n for i in range(3) for k, (n, kind) in d[i].items() if kind == "rep")
    print("\n## draft pass, MB a rank")
    print("  " + ", ".join(f"{k} {mb(n):.1f}" for k, n in dt.items()) + f", main_proj {mb(d['main_proj'][0]):.1f}, head {mb(head):.1f}")
    print(f"  fixed {mb(dfix):.1f} MB = {ms(dfix):.2f} ms; one distinct expert on each of the 3 layers {mb(dex):.1f} MB")
    print(f"  read by both ranks alike {mb(drep):.1f} MB")

    print("\n## a round, GB a rank and the time those bytes take at 231 GB/s (U: assumed distinct routed experts a layer; Ud: the drafter's)")
    for R, U, meas in ((1, 4.7, 22.80), (2, 8.2, 27.53), (3, 10.8, 30.03), (4, 13.6, 34.13)):
        v = fixed + U * ex
        print(f"  {R} rows, U {U:4.1f}: verify {v/1e9:.2f} GB = {ms(v):5.1f} ms (table fixed-p6: {meas:.1f} ms measured at 220 tokens of context)")
    Ud = 7
    dd = dfix + Ud * dex
    print(f"  draft pass, 3 rows, Ud {Ud}: {dd/1e9:.2f} GB = {ms(dd):.2f} ms (measured 3.28 ms)")

    print("\n## read twice within a round, or by both ranks (MB a rank)")
    print(f"  head: verification and draft pass                 {mb(head):7.1f} twice")
    print(f"  mtp wkv: ingest and pass                          {mb(dt['wkv']):7.1f} twice")
    for name, ks in (("wq_a", ["wq_a"]), ("wkv", ["wkv"]), ("router gate", ["gate"]), ("mHC mixing", ["fn_attn", "fn_ffn"]),
                     ("indexer projections", ["ix_wq_b", "ix_wp", "ix_wk"]), ("compressor", ["comp"])):
        n = sum(tot[k] for k in ks)
        print(f"  {name:22s} on both ranks            {mb(n):7.1f}, half = {mb(n/2):6.1f} MB = {ms(n/2):.2f} ms")
    print(f"  drafter's replicated parts on both ranks          {mb(drep):7.1f}, half = {mb(drep/2):6.1f} MB = {ms(drep/2):.2f} ms")

    print("\n## selected KV rows, read again by every layer that shares a selection (block_attn.zig attention: same pool, same sel[0])")
    row, rows = 512 * 584, 1 + 495 / 254                     # index_topk x Pool.row_bytes; W1/1's rows a window (requests.csv)
    groups = [6, 6, 6, 4, 4, 4, 4, 4]                        # layers 2-7, 8-13, 14-19, 20-23, 24-27, 28-31, 32-35, 36-39
    allr, once = sum(groups) * row * rows, len(groups) * row * rows
    print(f"  {row/1e3:.0f} KB a row a layer, {rows:.2f} rows: read {mb(allr):.1f} MB a round, distinct at most {mb(once):.1f} -> {mb(allr-once):.1f} MB = {ms(allr-once):.3f} ms; held at once {mb(row*rows):.2f} MB")
    print("\n## experts read for rows that are thrown away")
    dead = (495 - 319) / 254                                 # rejected drafts a round, W1/1 (requests.csv)
    marg = (13.6 - 4.7) / 3 * ex                             # distinct experts a further row adds (the brief's U by rows)
    print(f"  {dead:.2f} rejected rows a round x {mb(marg):.0f} MB a further row = {mb(dead*marg):.0f} MB = {ms(dead*marg):.2f} ms a round")
    sv = sum(v[0] for k, v in h.items() if k.endswith((".suh", ".svh")) and k.startswith("layers.") and ".experts." in k and "shared" not in k) / 384
    print(f"\n(not in the sums above: input and output scale vectors, {mb(sv):.2f} MB for one routed expert on every layer, both halves: at most {mb(sv*10.8):.0f} MB a round at 3 rows)")
    json.dump({"layers": {i: {k: v for k, v in s[i].items()} for i in s}, "draft": {str(i): d[i] for i in d}, "head": head}, open(sys.path[0] + "/bytes.json", "w"))


if __name__ == "__main__":
    main()
