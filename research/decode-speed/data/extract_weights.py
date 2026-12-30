#!/usr/bin/env python3
"""extract_weights.py MODEL_DIR: makes the two inputs that are too large to publish, from the served checkpoint.

data/headers.json   every tensor: [file, offset, bytes, dtype, shape]
data/weights/       the slices that measure.py, exact_check.py, router_two_step.py and layouts.py read (77 MB), config.json, tokenizer.json
Model: Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw, or the DERISKED variant that the recipe serves.
"""
import glob
import json
import shutil
import struct
import sys
from pathlib import Path

SLICES = [(f"layers.{i}.ffn.gate.weight", 0, 0) for i in (3, 10, 20, 39)]  # tensor, first byte, bytes (0: all)
SLICES += [(f"layers.{i}.hc_{s}_fn", 0, 0) for i in (0, 20, 39) for s in ("attn", "ffn")]
SLICES += [("layers.5.ffn.experts.17.w1.trellis", 0, 0), ("layers.20.ffn.experts.200.w2.trellis", 0, 0), ("layers.36.ffn.experts.301.w3.trellis", 0, 0)]
SLICES += [("layers.20.attn.wo_b.trellis", 11010048, 4 << 20), ("layers.20.attn.wq_b.trellis", 11010048, 4 << 20), ("layers.20.ffn.shared_experts.w1.trellis", 1589248, 4 << 20),
           ("head.trellis", 147668992, 4 << 20), ("layers.1.engram.wkv.weight", 122470400, 8 << 20),
           ("mtp.2.markov_head.markov_w1.weight", 6197248, 4 << 20), ("mtp.2.markov_head.markov_w2.weight", 6197248, 4 << 20)]


def headers(model):
    out = {}
    for f in sorted(glob.glob(f"{model}/*.safetensors")):
        with open(f, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            for k, v in json.loads(h.read(n)).items():
                if k != "__metadata__":
                    a, b = v["data_offsets"]
                    out[k] = [f, 8 + n + a, b - a, v["dtype"], v["shape"]]
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    here, model = Path(__file__).resolve().parent, sys.argv[1]
    table = headers(model)
    if not table:
        sys.exit(f"no *.safetensors in {model}")
    (here / "headers.json").write_text(json.dumps(table))
    (here / "weights").mkdir(exist_ok=True)
    for name, start, size in SLICES:
        f, at, total, _, _ = table[name]
        with open(f, "rb") as h:
            h.seek(at + start)
            (here / "weights" / f"{name}.bin").write_bytes(h.read(size or total))
    for n in ("config.json", "tokenizer.json"):
        shutil.copy(f"{model}/{n}", here / "weights" / n)
    print(f"{len(table)} tensors, {len(SLICES)} slices")
