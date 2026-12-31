#!/usr/bin/env python3
"""Independent recomputation of all quantitative claims in FINDINGS.md (A1-E8)."""
import csv
import glob
import json
import os
from collections import Counter
import numpy as np

W = __file__.rsplit("/", 3)[0]
R = __file__.rsplit("/", 3)[0]
BUS = 230.9e9  # bytes/s (synthetic probe from measure.py)
PEAK_BUS = 273.0e9  # GB10 datasheet peak

print("=" * 72)
print("1. A1 & A2: BASELINE ARITHMETIC & STATISTICAL POWER")
print("=" * 72)
reqs = list(csv.DictReader(open(f"{W}/data/requests.csv")))
bats = list(csv.DictReader(open(f"{W}/data/batches.csv")))
w11 = [r for r in reqs if r["tag"] == "W1/1"]
b11 = [b for b in bats if b["tag"] == "W1/1"]

tot_dec = sum(float(r["decode_s"]) for r in w11)
tot_rnd = sum(int(r["rounds"]) for r in w11)
tot_acc = sum(int(r["accepted"]) for r in w11)
tot_drft = sum(int(r["drafted"]) for r in w11)
tot_del = sum(int(b["deltas"]) for b in b11)
tot_ov = sum(float(b["overlap_s"]) for b in b11)

ms_rnd = tot_dec * 1000 / tot_rnd
del_rnd = tot_del / tot_rnd
em_rnd = (tot_rnd + tot_acc) / tot_rnd
pooled_tps = tot_del / tot_ov
mean_tps = float(np.mean([float(b["total_tok_s"]) for b in b11]))
med_tps = float(np.median([float(b["total_tok_s"]) for b in b11]))

print(f"8-leg W1/1 (24 requests = 8 starts x 3 prompts):")
print(f"  per-start: rounds={tot_rnd//8}, drafted={tot_drft//8}, accepted={tot_acc//8}, deltas={tot_del//8}")
print(f"  ms/round (pooled)    = {ms_rnd:.3f} ms")
print(f"  deltas/round         = {del_rnd:.4f} | (rounds+acc)/round = {em_rnd:.4f}")
print(f"  pooled tok/s         = {pooled_tps:.3f} | mean(batch tok/s) = {mean_tps:.3f} | median(batch tok/s) = {med_tps:.3f}")
print(f"  FINDINGS A1 mixed median 63.1 with pooled 35.2 ms & 2.25 tok/rnd (2.25/0.0352 = {2.25/0.0352:.2f} tok/s!):")
print(f"    On pooled mean ({pooled_tps:.2f} tok/s): 70 takes -{ms_rnd - del_rnd/70*1000:.2f} ms (to {del_rnd/70*1000:.2f} ms) OR +{70*ms_rnd/1000 - del_rnd:.3f} tok/rnd")
print(f"    On (rnd+acc)/rnd ({em_rnd/ms_rnd*1000:.2f} tok/s): 70 takes -{ms_rnd - em_rnd/70*1000:.2f} ms OR +{70*ms_rnd/1000 - em_rnd:.3f} tok/rnd")

# Prompt-to-prompt SD for A2
prompt_tps = [np.mean([float(b["total_tok_s"]) for b in b11 if b["rep"] == str(rep)]) for rep in range(3)]
prompt_tpr = [np.mean([(int(r["rounds"]) + int(r["accepted"])) / int(r["rounds"]) for r in w11 if r["rep"] == str(rep)]) for rep in range(3)]
sd_tps = float(np.std(prompt_tps, ddof=1))
sd_tpr = float(np.std(prompt_tpr, ddof=1))
print(f"\nA2 prompt spread: prompt tok/s = {[round(x,2) for x in prompt_tps]}, SD = {sd_tps:.2f} (CV={100*sd_tps/np.mean(prompt_tps):.1f}%)")
print(f"  prompt tok/rnd = {[round(x,3) for x in prompt_tpr]}, SD = {sd_tpr:.3f} (CV={100*sd_tpr/np.mean(prompt_tpr):.1f}%)")
for delta_pct in (2.0, 3.0, 4.0):
    delta = np.mean(prompt_tps) * delta_pct / 100
    # Two-sided 80% power, alpha=0.05: n_unpaired = 2*(2.8*sd/delta)^2, n_paired (r=0.5) = (2.8*sd/delta)^2
    n_unp = 2 * (2.8 * sd_tps / delta) ** 2
    n_pair_r5 = (2.8 * sd_tps / delta) ** 2  # if corr r=0.5, sd_diff = sd
    n_pair_r8 = 0.4 * (2.8 * sd_tps / delta) ** 2  # if corr r=0.8, sd_diff = sqrt(0.4)*sd
    print(f"  To detect +{delta_pct:.0f}% (+{delta:.2f} tok/s): unpaired N={n_unp:.0f}/arm, paired(r=0.5) N={n_pair_r5:.0f}, paired(r=0.8) N={n_pair_r8:.0f}")

print("\n" + "=" * 72)
print("2. B1, B2, B5, C1, C2: ACCLOG + CALIB + EMC")
print("=" * 72)
events = [json.loads(line) for line in open(f"{W}/data/accept-20261222.jsonl")]
chooses = {}
commits = {}
for e in events:
    if e["ev"] == "choose":
        chooses[e["r"]] = e
    elif e["ev"] == "commit":
        commits.setdefault(e["r"], []).append(e)

# Check why README says 1,854
solo_1854 = []
for r, ch in sorted(chooses.items()):
    if ch["windows"] != 1 or len(ch["asks"]) != 1:
        continue
    ask = ch["asks"][0]
    if ask["start"] < 90000:
        continue
    cms = commits.get(r, [])
    if len(cms) != 1 or not cms[0]["drafted"]:
        continue
    solo_1854.append((r, ch, ask, cms[0]))
print(f"Solo rounds with start >= 90000: {len(solo_1854)} (with >90000: {sum(1 for _,_,a,_ in solo_1854 if a['start']>90000)})")
# Wait: what if we also check commits where choose had others==0?
solo_all_starts = [
    (r, ch, ch["asks"][0], commits[r][0])
    for r, ch in sorted(chooses.items())
    if ch["windows"] == 1 and len(ch["asks"]) == 1 and r in commits and len(commits[r]) == 1 and commits[r][0]["drafted"]
]
print(f"All windows==1 drafted commits (any start): {len(solo_all_starts)}")
# Check start thresholds
for thr in (80000, 85000, 89000, 90000):
    sub = [x for x in solo_all_starts if x[2]["start"] >= thr]
    w_tot = sum(cm["rows"] - cm["keep"] for _, _, _, cm in sub)
    w_rej0 = sum(cm["rows"] - cm["keep"] for _, _, _, cm in sub if cm["keep"] == 1)
    n_rej0 = sum(1 for _, _, _, cm in sub if cm["keep"] == 1)
    print(f"  start >= {thr}: n={len(sub)}, rej0={n_rej0}, wasted={w_tot}, wasted_at_rej0={w_rej0} ({100*w_rej0/w_tot:.2f}%)")

# C1: Real adjacent-round row diffs from accept-20261222.jsonl!
adj_23, adj_34 = [], []
for i in range(len(solo_1854) - 1):
    r1, ch1, a1, cm1 = solo_1854[i]
    r2, ch2, a2, cm2 = solo_1854[i + 1]
    if r2 != r1 + 1 or a2["slot"] != a1["slot"] or a2["start"] != a1["start"] + cm1["keep"]:
        continue
    d1 = (cm1["t"] - ch1["t"]) / 1e6
    d2 = (cm2["t"] - ch2["t"]) / 1e6
    rows1, rows2 = cm1["rows"], cm2["rows"]
    if {rows1, rows2} == {2, 3}:
        adj_23.append((d2 - d1) if rows2 == 3 else (d1 - d2))
    elif {rows1, rows2} == {3, 4}:
        adj_34.append((d2 - d1) if rows2 == 4 else (d1 - d2))

print(f"\nC1 REAL decode adjacent-round choose->commit diffs (accept-20261222.jsonl):")
print(f"  R=2 <-> 3 (n={len(adj_23)}): median = {np.median(adj_23):.3f} ms, mean = {np.mean(adj_23):.3f} ms")
print(f"  R=3 <-> 4 (n={len(adj_34)}): median = {np.median(adj_34):.3f} ms, mean = {np.mean(adj_34):.3f} ms")

# Compare with 18 calibration tables
cfiles = sorted(glob.glob(f"{R}/data/calib/calib-*.json")) + [f"{W}/data/fixed-p4.json", f"{W}/data/fixed-p6.json"]
d12, d23, d34, d45 = [], [], [], []
for cf in cfiles:
    v = json.load(open(cf))["verify"][:6]
    d12.append(v[1] - v[0])
    d23.append(v[2] - v[1])
    d34.append(v[3] - v[2])
    d45.append(v[4] - v[3])
print(f"C1 across all 18 calib tables:")
print(f"  1->2: min={min(d12):.2f}, med={np.median(d12):.2f}, max={max(d12):.2f}")
print(f"  2->3: min={min(d23):.2f}, med={np.median(d23):.2f}, max={max(d23):.2f}")
print(f"  3->4: min={min(d34):.2f}, med={np.median(d34):.2f}, max={max(d34):.2f} (fixed-p6={d34[-1]:.2f}, fixed-p4={d34[-2]:.2f})")
print(f"  4->5: min={min(d45):.2f}, med={np.median(d45):.2f}, max={max(d45):.2f} (fixed-p6={d45[-1]:.2f}, fixed-p4={d45[-2]:.2f})")
print(f"  Tables where (3->4) - (4->5) < 0.5 ms: {sum(1 for a,b in zip(d34,d45) if a-b < 0.5)}/{len(cfiles)}")

# B5 check
print(f"\nB5 check (X8 = 0.87 ms, simulated EMC = +0.095 tok/rnd):")
print(f"  On pooled mean (2.248 / 35.19 ms = 63.88): (2.248+0.095)/(35.19-0.87) = {(del_rnd+0.095)/(ms_rnd-0.87)*1000:.2f} tok/s")
print(f"  On median-ratio scaling (63.1 * 35.2/(35.2-0.87) * (2.25+0.095)/2.25) = {63.1 * 35.2/(35.2-0.87) * (2.25+0.095)/2.25:.2f} tok/s")
print(f"  NOTE: X8 0.87 ms was measured on 34.46->33.59 ms (57.87->59.39 tok/s, 1.995 tok/rnd), giving {(1.995+0.095)/33.59*1000:.2f} tok/s on that workload!")

print("\n" + "=" * 72)
print("3. PART E: EXACT HEADER BYTES, 12-BIT PACKING OVERHEAD, HELD-OUT VOCAB")
print("=" * 72)
hdr = json.load(open(f"{W}/data/headers.json"))

# Sum exact bytes per rank for 1 decode pass (backbone 40 layers, TP=2)
# Check exact tensor counts & bytes
def sum_group(pred):
    return sum(v[2] for k, v in hdr.items() if pred(k))

gate_b = sum_group(lambda k: k.startswith("layers.") and k.endswith(".ffn.gate.weight"))
hc_f32_b = sum_group(lambda k: k.startswith("layers.") and (k.endswith(".hc_attn_fn") or k.endswith(".hc_ffn_fn")))
engram_wkv_b = sum_group(lambda k: k.startswith("layers.") and k.endswith(".engram.wkv.weight"))
head_b = hdr["head.trellis"][2]
mk_w1_b = hdr["mtp.2.markov_head.markov_w1.weight"][2]
mk_w2_b = hdr["mtp.2.markov_head.markov_w2.weight"][2]
routed_trellis_b = sum_group(lambda k: k.startswith("layers.") and ".ffn.experts." in k and k.endswith(".trellis"))
shared_trellis_b = sum_group(lambda k: k.startswith("layers.") and ".ffn.shared_experts." in k and k.endswith(".trellis"))
attn_trellis_b = sum_group(lambda k: k.startswith("layers.") and ".attn." in k and k.endswith(".trellis"))

# Per-rank (TP=2):
# Routed & shared experts: sharded on intermediate dim -> /2 per rank
# Head: sharded on vocab -> /2 per rank
# Engram WKV: sharded on N -> /2 per rank; after X8 -> /2 again
# Router gate.weight: replicated (157.3 MB/rank), BF16 (same size as F16)
# hc_attn_fn + hc_ffn_fn: replicated, F32 on disk (157.3 MB) -> BF16 fn16 (78.6 MB/rank)
# Markov w2: sharded on vocab -> /2 per rank (33.1 MB BF16/F16, 16.55 MB FP8)
print(f"Exact checkpoint bytes (decimal MB):")
print(f"  Backbone router gate.weight (replicated, BF16): {gate_b/1e6:.2f} MB/rank")
print(f"  Backbone mHC fn (replicated, F32={hc_f32_b/1e6:.2f} -> BF16 fn16={hc_f32_b/2e6:.2f} MB/rank)")
print(f"  Router + mHC BF16 total: {(gate_b + hc_f32_b/2)/1e6:.2f} MB/rank")
print(f"  Engram WKV (total={engram_wkv_b/1e6:.2f}, per-rank BF16={engram_wkv_b/2e6:.2f}, per-rank X8={engram_wkv_b/4e6:.2f} MB)")
print(f"  Head trellis (total={head_b/1e6:.2f}, per-rank={head_b/2e6:.2f} MB -> {head_b/2/BUS*1e3:.2f} ms at 231 GB/s, {head_b/2/PEAK_BUS*1e3:.2f} ms at 273 GB/s)")
print(f"  Markov w1 (BF16, replicated): {mk_w1_b/1e6:.2f} MB | Markov w2 (F16={mk_w2_b/1e6:.2f}, per-rank F16={mk_w2_b/2e6:.2f}, per-rank FP8={mk_w2_b/4e6:.2f} MB)")
print(f"  Shared experts trellis (total={shared_trellis_b/1e6:.2f}, per-rank={shared_trellis_b/2e6:.2f} MB)")
print(f"  1 routed expert across all 40 layers (per-rank = total/2/384): {routed_trellis_b/2/384/1e6:.2f} MB -> {routed_trellis_b/2/384/BUS*1e3:.2f} ms at 231 GB/s")

# Also check DSpark drafter total weight bytes per rank (mtp.0..2)!
mtp_trellis = sum_group(lambda k: k.startswith("mtp.") and k.endswith(".trellis"))
mtp_shared = sum_group(lambda k: k.startswith("mtp.") and ".shared_experts." in k and k.endswith(".trellis"))
mtp_routed = sum_group(lambda k: k.startswith("mtp.") and ".ffn.experts." in k and k.endswith(".trellis"))
mtp_attn = sum_group(lambda k: k.startswith("mtp.") and ".attn." in k and k.endswith(".trellis"))
mtp_main_proj = sum_group(lambda k: k.startswith("mtp.") and "main_proj" in k and k.endswith(".trellis"))
print(f"\nDSpark (mtp.0..2) weights:")
print(f"  mtp attn trellis total={mtp_attn/1e6:.2f} MB | shared total={mtp_shared/1e6:.2f} MB | 1 routed expert (3 layers, per-rank)={mtp_routed/2/128/1e6:.2f} MB | main_proj={mtp_main_proj/1e6:.2f} MB")

# Check E3: actual 12-bit packing size WITH headers & exceptions on s/*.bin
print("\nE3 12-bit packing exact check on W/data/weights/*.bin:")
S = f"{W}/data/weights"
for f in sorted(glob.glob(f"{S}/*gate.weight.bin")) + sorted(glob.glob(f"{S}/*hc_*_fn.bin")):
    n = os.path.basename(f)[:-4]
    v = np.fromfile(f, np.float32 if "hc_" in n else np.float16)
    u = v.astype(np.float32).view(np.uint32)
    r = u + 0x7FFF + ((u >> 16) & 1)
    q = (r >> 16).astype(np.uint16)
    q = q[: q.size // 128 * 128]
    ex = ((q >> 7) & 255).reshape(-1, 128).astype(int)
    nz = (q.reshape(-1, 128) & 0x7FFF) != 0
    top = ex.max(1, keepdims=True)
    # Scheme A (in-band escape): 1 code = exact 0, 1 code = escape -> only 14 exp codes (top .. top-13)!
    # Overhead: 1 B/block exp + 4 B/exception (idx+bf16, or 3 B) + 4 B/block offset -> ~5 B/block + exceptions
    out_14 = (ex < top - 13) & nz
    out_15 = (ex < top - 14) & nz
    # Scheme B (block-level fallback to 16-bit when ANY value outside 15 codes):
    # Clean block: 192 B (12b*128) + 1 B (exp) = 193 B (or 208 B if 16B aligned). Dirty block: 256 B (bf16).
    dirty_frac = float(out_15.any(1).mean())
    bytes_clean_unaligned = (1 - dirty_frac) * 193 + dirty_frac * 256 + 0.125  # +1 bit bitmap
    bytes_clean_aligned = (1 - dirty_frac) * 208 + dirty_frac * 256
    # Scheme A (in-band escape with 14 codes, 1B exp + 2B bf16 + 1B idx per exception):
    exc_frac_14 = float(out_14.mean())
    bytes_esc = 193 + 128 * exc_frac_14 * 3 + 4  # 4B exception table offset
    print(f"  {n:28s}: 15-code out={100*out_15.mean():.3f}% ({100*dirty_frac:4.1f}% blks) | 14-code out={100*exc_frac_14:.3f}% | "
          f"save: ideal=25.0%, blk-unalign={100*(1-bytes_clean_unaligned/256):.1f}%, blk-16B={100*(1-bytes_clean_aligned/256):.1f}%, inband-esc={100*(1-bytes_esc/256):.1f}%")

# Check why gate.weight had rounded by the loader 0.0%
g10 = np.fromfile(f"{S}/layers.10.ffn.gate.weight.bin", np.float16)
u10 = g10.astype(np.float32).view(np.uint32)
print(f"\nWhy did gate.weight show 'rounded by the loader 0.0%'?")
print(f"  F16 -> F32 low 16 bits nonzero count: {int((u10 & 0xFFFF != 0).sum())}/{u10.size}")
print(f"  Unique F16 values in layers.10.ffn.gate.weight: {len(np.unique(g10))}, max_abs={np.max(np.abs(g10)):.4f}")
print(f"  NOTE: F16 has 10 mantissa bits; 0% having u&0xFFFF!=0 means ALL weights in gate.weight were ALREADY BF16-rounded before saving as F16!")

# Check E7: HELD-OUT vocabulary coverage & net tok/s tradeoff!
print("\nE7 HELD-OUT vocabulary coverage (cross-corpus, not in-sample!):")
from tokenizers import Tokenizer
tok = Tokenizer.from_file(f"{S}/tokenizer.json").compile()
notes_files = sorted(glob.glob(f"{R}/data/texts/*.md"))
zig_files = sorted(glob.glob(f"{R}/engine/zig/src/families/deepseek_v41/*.zig"))[:150]
notes_toks = [t for f in notes_files for t in tok.encode(open(f, errors="ignore").read(), add_special_tokens=False).ids]
zig_toks = [t for f in zig_files for t in tok.encode(open(f, errors="ignore").read(), add_special_tokens=False).ids]
# Also split notes 50/50 by file for within-domain held-out!
notes_tr = [t for f in notes_files[:len(notes_files)//2] for t in tok.encode(open(f, errors="ignore").read(), add_special_tokens=False).ids]
notes_te = [t for f in notes_files[len(notes_files)//2:] for t in tok.encode(open(f, errors="ignore").read(), add_special_tokens=False).ids]

for label, tr, te in [
    ("notes -> notes (50/50 held-out)", notes_tr, notes_te),
    ("notes -> Zig (cross-domain)", notes_toks, zig_toks),
    ("Zig -> notes (cross-domain)", zig_toks, notes_toks),
]:
    cnt = Counter(tr)
    te_n = len(te)
    print(f"  {label} (test={te_n:,} tok):")
    for V_cut in (2048, 4096, 8192, 16384, 32768):
        vocab = set(t for t, _ in cnt.most_common(V_cut))
        cov = sum(1 for t in te if t in vocab) / te_n
        miss = 1.0 - cov
        # If miss fraction of target tokens cannot be drafted, per-draft acceptance c0 drops to ~c0*(1-miss)
        # Baseline: c0=0.753, mix=[0.328, 0.413, 0.259], mean_acc=1.256, tok/rnd=2.256, ms=35.19
        mix = np.array([605, 762, 479]) / (605 + 762 + 479)
        c0 = 0.753
        k0 = 1.0 + mix @ [c0, c0 + c0**2, c0 + c0**2 + c0**3]
        c1 = c0 * cov
        k1 = 1.0 + mix @ [c1, c1 + c1**2, c1 + c1**2 + c1**3]
        # Max time saved from shrinking head (248.2 MB) + markov_w2 FP8 (3*16.55=49.65 MB) by (1 - V_cut/129280)
        frac_saved = 1.0 - V_cut / 129280
        saved_ms_head = frac_saved * (head_b / 2) / BUS * 1e3
        saved_ms_all = frac_saved * (head_b / 2 + 3 * mk_w2_b / 4) / BUS * 1e3
        # Net tok/s with 0.7 ms claimed saving vs theoretical full head+markov saving:
        tps0 = k0 / (ms_rnd / 1000)
        tps_07 = k1 / ((ms_rnd - 0.7 * frac_saved) / 1000)
        tps_all = k1 / ((ms_rnd - saved_ms_all) / 1000)
        print(f"    V={V_cut:5d}: cov={100*cov:5.1f}% (miss={100*miss:4.1f}%) | tok/rnd {k0:.3f}->{k1:.3f} ({k1-k0:+.3f}) | "
              f"max_save={saved_ms_all:.2f}ms (head={saved_ms_head:.2f}ms) | net tok/s: 0.7ms->{tps_07:.2f} ({tps_07-tps0:+.2f}), max->{tps_all:.2f} ({tps_all-tps0:+.2f})")

# Break-even coverage for 0.7 ms saved
mix = np.array([605, 762, 479]) / (605 + 762 + 479)
c0 = 0.753
k0 = 1.0 + mix @ [c0, c0 + c0**2, c0 + c0**2 + c0**3]
lo, hi = 0.5, 1.0
for _ in range(60):
    mid = (lo + hi) / 2
    c1 = c0 * mid
    k1 = 1.0 + mix @ [c1, c1 + c1**2, c1 + c1**2 + c1**3]
    if k1 / (ms_rnd - 0.7) < k0 / ms_rnd:
        lo = mid
    else:
        hi = mid
print(f"\nE7 break-even coverage for 0.70 ms saved: {100*hi:.2f}% (max miss = {100*(1-hi):.2f}%)")

# C2 commit -> next choose gap in accept-20261222.jsonl vs fixed-p6.json draft=3.279 ms
gaps = []
for i in range(len(solo_1854) - 1):
    r1, ch1, a1, cm1 = solo_1854[i]
    r2, ch2, a2, cm2 = solo_1854[i + 1]
    if r2 == r1 + 1:
        g = (ch2["t"] - cm1["t"]) / 1e6
        if 0 <= g < 50:
            gaps.append(g)
p6_draft = json.load(open(f"{W}/data/fixed-p6.json"))["draft"]
print(f"\nC2 commit->choose gap (n={len(gaps)}): median={np.median(gaps):.3f} ms, mean={np.mean(gaps):.3f} ms | fixed-p6 draft={p6_draft:.3f} ms")
