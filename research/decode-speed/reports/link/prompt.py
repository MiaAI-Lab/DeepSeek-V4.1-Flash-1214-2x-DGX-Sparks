"""What both ranks compute alike while reading a prompt, from the GPU profile of rank 0 (M: data/profile-188a-pm.json),
and what is left of the gain once the exchanges it needs are paid.

A prompt is bound by computing, not by reading weights, so its repeated work is cut by ROWS: each rank does half of the rows.
mHC moves no more bytes than today: the all-gather of every row's partial sums becomes a swap of the other rank's half of them,
and the finished input of the next step is gathered by halves (jayleaton 0072: "total collective bytes equal").
Run: python3 prompt.py > prompt.txt
"""
import json
import os

DSV = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
P = json.load(open(f"{DSV}/data/profile-188a-pm.json"))["prefill"]
C = {k: v["ms"] for k, v in P["calls"].items()}
N = {k: v["calls"] for k, v in P["calls"].items()}
GPU, ROWS, SEG = P["gpu_ms"], P["rows"], P["segments"]
ROW = ROWS / SEG                                          # rows a piece
EX = C["glue.exchange"] / N["glue.exchange"]              # ms of today's exchange of a piece
RATE = ROW * 10240 / EX                                   # bytes a ms it reaches
SYNC = {"low": 0.012, "mid": 0.04, "high": 0.1}           # ms an extra exchange costs beside its bytes: M 12 us bare, the rest G

# share of pfdense_v1.gemm that is wq_a + wkv: by multiply-adds a row on one rank (the other matrices are already halves)
mul = dict(wq_a=5120 * 1280, wkv=5120 * 512, wq_b=1280 * 16384, wo_a=4 * 4096 * 1024, wo_b=4096 * 5120, shared=3 * 5120 * 1152)
front = (mul["wq_a"] + mul["wkv"]) / sum(mul.values())

# name, launch sites, share of them, exchanges added a piece, bytes added a row of a rank's half in each
ALIKE = [
    ("mHC sites and their finish", ("tf_dsv41_mhc_pf_v1.run", "_site", "_finish_k", "tf_dsv41_mhc_cuda_v1.run", "tf_dsv41_mhc_cuda_v1.coef"), 1, 80, 0),
    ("router (its picks ride with the gathered input)", ("tf_dsv41_router_gemv_v2.route",), 1, 0, 0),
    ("search over the keys (rows in blocks, merge, top-k)", ("_stream_rb2", "glue.stream_merge", "_scores", "glue.topk", "_keys", "_block_keys", "glue.cand_keys", "tf_dsv41_attn_cuda_v1.topk"), 1, 8, 2048),
    ("wq_a + wkv, share of the dense launches (C)", ("tf_dsv41_pfdense_v1.gemm",), front, 40, 3584),
    ("norms of q and kv, Engram fusion", ("_rms2", "tf_dsv41_glue_v1.engram_fuse_dec"), 1, 0, 0),
]
SET = 3                                                   # the first three pay


def cost(calls, extra, how):
    return SEG * calls * (SYNC[how] + ROW / 2 * extra / RATE)


if __name__ == "__main__":
    print(f"{ROWS} rows in {SEG} pieces of {ROW:.0f}, GPU {GPU / 1e3:.1f} s = {ROWS / GPU * 1e3:.0f} rows/s; search with the rows in blocks (STREAM_RB=2)")
    print(f"{'both ranks alike':54s}{'GPU ms':>9}{'share':>7}{'half':>8}  {'new exchanges cost, ms':>24}  {'net, ms (low / mid / high)':>28}")
    total, net, nets = 0.0, dict(low=0.0, mid=0.0, high=0.0), {}
    for i, (name, keys, share, calls, extra) in enumerate(ALIKE):
        ms = sum(C.get(k, 0) for k in keys) * share
        total += ms
        c = {h: cost(calls, extra, h) for h in SYNC}
        nets[name] = {h: ms / 2 - c[h] for h in SYNC}
        if i < SET:
            net = {h: net[h] + nets[name][h] for h in SYNC}
        print(f"  {name:52s}{ms:9.0f}{100 * ms / GPU:6.1f}%{ms / 2:8.0f}  {c['low']:7.0f} /{c['mid']:6.0f} /{c['high']:6.0f}   " + " / ".join(f"{nets[name][h]:+6.0f}" for h in SYNC))
    print(f"  {'all of it':52s}{total:9.0f}{100 * total / GPU:6.1f}%{total / 2:8.0f}  = -{50 * total / GPU:.1f}% time with free exchanges")
    print("mHC, router and search by rows, exchanges paid: " + ", ".join(f"{h} -{100 * net[h] / GPU:.1f}% time = {100 * (GPU / (GPU - net[h]) - 1):+.1f}% rows/s" for h in SYNC))
    m = {h: nets[ALIKE[0][0]][h] + nets[ALIKE[1][0]][h] for h in SYNC}
    print("mHC and router alone:                           " + ", ".join(f"{h} -{100 * m[h] / GPU:.1f}% time" for h in SYNC))
    # with the faster search of the overnight screen (M, one run each: 2,901 -> 3,155 tokens/s) most of the search line is gone
    saved = GPU * (1 - 2901 / 3155)
    g2 = GPU - saved
    s2 = {h: net[h] - saved / 2 for h in SYNC}
    print("the same with STREAM_SEARCH=1 (M 2,901 -> 3,155): " + ", ".join(f"{h} -{100 * s2[h] / g2:.1f}% time = {100 * (g2 / (g2 - s2[h]) - 1):+.1f}% rows/s" for h in SYNC))
    print(f"exchanges: {N['glue.exchange']} calls, {EX:.3f} ms each for {ROW:.0f} rows x 10,240 B = {ROW * 10240 / 1e6:.1f} MB a rank -> {RATE / 1e6:.1f} GB/s; {100 * C['glue.exchange'] / GPU:.1f}% of the time")
    wire = N["glue.exchange"] * ROW * 10240 / 24.5e9 * 1e3
    print(f"  at the 24.5 GB/s the link carries (M: 196 Gb/s with both halves) they would take {wire:.0f} ms: at most {C['glue.exchange'] - wire:.0f} ms = {100 * (C['glue.exchange'] - wire) / GPU:.1f}% to win from a faster path")
    print("measured by others, same model on two Sparks:")
    print("  PLI Labs 0220 alone (mHC by rows in one fused kernel, own-row projections), same engine family, 97K prompt: 34.0 to 34.1 -> 31.3 s = -8.1%; 42K: 14.7 -> 13.5 to 13.7 = -7.5%")
    print("  PLI Labs 0225, search at 98,304 positions, a half each: 30.3 -> 14.9 ms a call; same bytes")
    print(f"  PlusTen 1.0.13, another engine, all repeated work by rows, 8,192-row piece: 2,590 -> 2,272 ms = {100 * (2272 / 2590 - 1):.1f}%; at 131,072: 2,825 -> 2,426 = {100 * (2426 / 2825 - 1):.1f}%")
