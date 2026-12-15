#!/usr/bin/env python3
"""Graft an EXL3 wo_b safetensors overlay onto a stock EXL3 sharded checkpoint.

Untouched shards and auxiliary files are hardlinked into --dst so disk usage only grows
by the modified shards (26/41 shards for layers 10..35).
"""
import argparse
import json
import os
import shutil
from collections import defaultdict
from safetensors import safe_open
from safetensors.torch import save_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="Stock EXL3 checkpoint directory")
    ap.add_argument("--overlay", required=True, help="EXL3 wo_b overlay safetensors file")
    ap.add_argument("--dst", required=True, help="Output grafted checkpoint directory (must not exist or use --force)")
    ap.add_argument("--force", action="store_true", help="Remove existing --dst before grafting")
    args = ap.parse_args()

    if os.path.exists(args.dst):
        if not args.force:
            raise SystemExit(f"Destination already exists: {args.dst} (pass --force to replace)")
        shutil.rmtree(args.dst)
    os.makedirs(args.dst, exist_ok=True)

    index_path = os.path.join(args.src, "model.safetensors.index.json")
    index = json.load(open(index_path))
    wmap = index["weight_map"]

    with safe_open(args.overlay, framework="pt", device="cpu") as f_ov:
        ov_keys = list(f_ov.keys())
        by_shard: dict[str, list[str]] = defaultdict(list)
        for k in ov_keys:
            if k not in wmap:
                raise KeyError(f"Overlay key not found in checkpoint index: {k}")
            by_shard[wmap[k]].append(k)

        ov_tensors = {k: f_ov.get_tensor(k) for k in ov_keys}

    rewritten = 0
    for entry in sorted(os.listdir(args.src)):
        src_p = os.path.join(args.src, entry)
        dst_p = os.path.join(args.dst, entry)
        if os.path.isdir(src_p):
            shutil.copytree(src_p, dst_p, copy_function=os.link)
            continue

        if entry in by_shard:
            shard_tensors = {}
            with safe_open(src_p, framework="pt", device="cpu") as f_sh:
                shard_meta = f_sh.metadata() or {}
                for k in f_sh.keys():
                    if k in ov_tensors:
                        orig = f_sh.get_tensor(k)
                        rep = ov_tensors[k]
                        assert orig.shape == rep.shape and orig.dtype == rep.dtype, (
                            f"Shape/dtype mismatch on {k}: {rep.shape}/{rep.dtype} vs {orig.shape}/{orig.dtype}"
                        )
                        shard_tensors[k] = rep
                    else:
                        shard_tensors[k] = f_sh.get_tensor(k)
            save_file(shard_tensors, dst_p, metadata=shard_meta)
            rewritten += 1
            print(f"Rewrote {entry} ({len(by_shard[entry])} tensors)", flush=True)
        else:
            try:
                os.link(src_p, dst_p)
            except OSError:
                shutil.copy2(src_p, dst_p)

    layers = sorted({int(k.split(".")[1]) for k in ov_keys if k.startswith("layers.")})
    meta = {
        "base": os.path.abspath(args.src),
        "overlay": os.path.basename(args.overlay),
        "n_edited": len(ov_keys),
        "layers": layers,
        "rewritten_shards": rewritten,
    }
    with open(os.path.join(args.dst, "ABLIT_META.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Grafted {len(ov_keys)} tensors into {args.dst} (rewrote {rewritten} shards)")


if __name__ == "__main__":
    main()
