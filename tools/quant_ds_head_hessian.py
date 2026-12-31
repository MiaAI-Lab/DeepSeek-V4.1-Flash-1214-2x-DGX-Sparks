#!/usr/bin/env python3
"""Hessian-weighted Block-LDLQ + Cauchy-Schwarz suh/svh EXL3 mul1 DS_HEAD quantizer.

Inspired by WARMIND (https://github.com/jcartu/WARMIND, Joshua Cartu / @jcartu, MIT)
calibration & Cauchy-Schwarz Hadamard balancing techniques (building on ExLlamaV3 / repne);
clean-room implementation for TensorFold Patch 0180.

Upgrades Round 5's unweighted tile-wise mul1 quantizer with:
  1. Cauchy-Schwarz optimal suh/svh balancing (repne's zero-runtime-cost trick)
     to equalize rotated Hadamard energy across input/output dimensions.
  2. Real-activation Hessian H = X^T X (5120x5120 FP32) or diagonal/identity fallback,
     transformed into the Hadamard-rotated input domain:
       H_rot = H_K @ diag(suh) @ H @ diag(suh) @ H_K^T
  3. Block-LDLQ (16-row K-tile error feedback via Cholesky L of H_rot + damp*I)
     paired with the exact circular 2-pass Beam-64 CUDA mul1 trellis encoder.
  4. Closed-form H-weighted least-squares svh refit per output column.

Outputs an EXL3 mul1 sidecar safetensors file directly compatible with Patch 0180
(TF_DSV41_DS_HEAD=/assets/...):
  ds_head.trellis [320, 8080, 8*K2] int16
  ds_head.suh     [5120]            float16
  ds_head.svh     [129280]          float16
  ds_head.mul1    [1]               uint32  (0x83DCD12D)
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import subprocess
import time
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def hadamard128(device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(128.0)


def mul1_codebook(device: torch.device) -> torch.Tensor:
    # Compute hv * scale + bias in FP64 (exact: <=32 significant bits << 53) then round ONCE to FP16,
    # matching hardware __hfma(hv, 0x1eee, 0xc931) bit-for-bit across all 65,536 states.
    s = torch.arange(65536, dtype=torch.int64, device=device)
    x = (s * 0x83DCD12D) & 0xFFFFFFFF
    bsum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF)
    hv = (0x6400 + bsum).to(torch.uint16).view(torch.float16).double()
    scale = torch.tensor(0x1EEE, dtype=torch.uint16, device=device).view(torch.float16).double()
    bias = torch.tensor(0xC931, dtype=torch.uint16, device=device).view(torch.float16).double()
    return (hv * scale + bias).to(torch.float16).float()


def decode_u32(u32: torch.Tensor, k2: int, cb: torch.Tensor) -> torch.Tensor:
    kt, nt, tw = u32.shape
    u32 = u32.to(torch.int64) & 0xFFFFFFFF
    out = torch.empty((kt, nt, 16, 16), dtype=torch.float32, device=u32.device)

    def se(p: int) -> int:
        return ((p + 1) * k2 - ((p + 1) & 1)) // 2 if (k2 & 1) else (p + 1) * (k2 // 2)

    for lane in range(32):
        first = 4 * lane * k2 + k2 // 2 - 16 + 128 * k2
        word = (first >> 5) % tw
        offset = first & 31
        w0 = u32[..., word % tw]
        w1 = u32[..., (word + 1) % tw]
        w2 = u32[..., (word + 2) % tw] if k2 >= 7 else torch.zeros_like(w0)
        w3 = u32[..., (word + 3) % tw] if k2 >= 15 else torch.zeros_like(w0)
        if offset == 0:
            hi, mid, lo = w0, w1, w2
        else:
            hi = ((w0 << offset) | (w1 >> (32 - offset))) & 0xFFFFFFFF
            mid = ((w1 << offset) | (w2 >> (32 - offset))) & 0xFFFFFFFF
            lo = ((w2 << offset) | (w3 >> (32 - offset))) & 0xFFFFFFFF
        for j in range(8):
            d = se(j) - se(0)
            if d <= 16:
                st = (hi >> (16 - d)) & 0xFFFF
            elif d < 32:
                st = (((hi << d) | (mid >> (32 - d))) & 0xFFFFFFFF) >> 16
            elif d <= 48:
                st = (mid >> (48 - d)) & 0xFFFF
            else:
                sh = d - 32
                st = (((mid << sh) | (lo >> (32 - sh))) & 0xFFFFFFFF) >> 16
            r = 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1)
            c = (lane >> 2) + 8 * (j >> 2)
            out[:, :, r, c] = cb[st]
    return out.permute(0, 2, 1, 3).reshape(kt * 16, nt * 16)


def had_left(x: torch.Tensor, H128: torch.Tensor) -> torch.Tensor:
    k, n = x.shape
    return torch.einsum("ij,ajk->aik", H128, x.view(k // 128, 128, n)).reshape(k, n)


def had_right(x: torch.Tensor, H128: torch.Tensor) -> torch.Tensor:
    k, n = x.shape
    return torch.einsum("kbj,jl->kbl", x.view(k, n // 128, 128), H128).reshape(k, n)


def compute_cauchy_schwarz_suh(
    W_kn: torch.Tensor,
    suh_init: torch.Tensor,
    H_diag: torch.Tensor | None,
    alpha: float = 0.5,
) -> torch.Tensor:
    """Cauchy-Schwarz optimal input scale suh (repne's zero-runtime-cost fold).

    Balances input activation RMS (sqrt(diag(H))) and weight row RMS across the
    128-element Hadamard blocks while preserving the original random sign flips.
    """
    signs = torch.where(suh_init >= 0, 1.0, -1.0)
    w_rms = W_kn.float().pow(2).mean(dim=1).sqrt().clamp(min=1e-6)
    if H_diag is not None:
        x_rms = H_diag.float().clamp(min=1e-8).sqrt()
        # Minimize sum_k (x_rms_k * suh_k)^2 + (w_rms_k / suh_k)^2 -> suh_k ~ sqrt(w_rms_k / x_rms_k)
        scale = (w_rms / x_rms).pow(alpha)
    else:
        scale = w_rms.pow(alpha)
    # Normalize geometric mean to match suh_init magnitude so gain stays in [1.5, 2.5]
    ref_mag = suh_init.abs().float().clamp(min=1e-6).log().mean().exp()
    scale = scale / scale.clamp(min=1e-6).log().mean().exp() * ref_mag
    # Clamp extreme ratios to stay well within FP16 normal range
    scale = scale.clamp(min=ref_mag * 0.15, max=ref_mag * 6.0)
    return (signs * scale).to(torch.float16).float()


def build_block_ldlq_factors(
    H_input: torch.Tensor,
    suh: torch.Tensor,
    H128: torch.Tensor,
    damp_frac: float = 0.01,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Transform H to rotated domain H_rot = H_K diag(suh) H diag(suh) H_K^T and compute reverse Cholesky.

    Computes lower-triangular B such that B^T B = H_rot + actual_damp * I, enabling exact
    forward 16-row K-tile Block-LDLQ feedback:
        T_t' = T_t - B_{tt}^{-1} B_{t,<t} E_{<t},  E_t = Q_t - T_t.
    """
    K = suh.shape[0]
    if H_input.shape != (K, K):
        raise ValueError(f"Expected Hessian shape ({K}, {K}), got {tuple(H_input.shape)}")
    if not torch.isfinite(H_input).all():
        raise ValueError("Hessian contains NaN or Inf")
    if torch.trace(H_input.double()).item() <= 0.0:
        raise ValueError("Degenerate Hessian: trace <= 0")
    H_sym = 0.5 * (H_input.double() + H_input.double().T)
    min_eig = torch.linalg.eigvalsh(H_sym).min().item()
    diag_in_mean = torch.diagonal(H_sym).mean().item()
    if not math.isfinite(min_eig) or diag_in_mean <= 0.0 or min_eig < -1e-4 * diag_in_mean:
        raise ValueError(f"Indefinite Hessian rejected: min_eig={min_eig:.3e} vs diag_mean={diag_in_mean:.3e}")

    H_s = H_sym * suh.double()[:, None] * suh.double()[None, :]
    H128_d = H128.double()
    H_rot = torch.einsum("ij,ajbk,kl->aibl", H128_d, H_s.view(K // 128, 128, K // 128, 128), H128_d).reshape(K, K)
    H_rot = 0.5 * (H_rot + H_rot.T)
    diag_mean = torch.diagonal(H_rot).mean().item()
    if not math.isfinite(diag_mean) or diag_mean <= 0.0:
        raise ValueError(f"Degenerate rotated Hessian diagonal mean: {diag_mean}")
    damp = damp_frac * diag_mean
    I = torch.eye(K, dtype=torch.float64, device=H_rot.device)
    H_rev = H_rot.flip((0, 1))
    actual_damp = damp
    L_rev = None
    for mult in (1.0, 2.0, 5.0, 10.0):
        actual_damp = damp * mult
        cand, info = torch.linalg.cholesky_ex(H_rev + actual_damp * I)
        if int(info.item()) == 0:
            L_rev = cand
            break
    if L_rev is None:
        raise RuntimeError("Reverse Cholesky failed even at 10x damping")
    B = L_rev.flip((0, 1)).T.contiguous()  # lower triangular, B^T @ B == H_rot + actual_damp * I
    target = H_rot + actual_damp * I
    err = ((B.T @ B - target).norm() / target.norm().clamp_min(1e-30)).item()
    if not math.isfinite(err) or err >= 1e-6:
        raise RuntimeError(f"LDLQ reverse-Cholesky factorization failed verification: rel_err={err:.3e}")
    print(f"[LDLQ] B^T B = H_rot + damp*I verified (rel_err={err:.2e}, actual_damp={actual_damp:.3e})", flush=True)
    gains: list[torch.Tensor] = []
    for t in range(K // 16):
        r0, r1 = 16 * t, 16 * (t + 1)
        if t == 0:
            gains.append(torch.empty((16, 0), dtype=torch.float32, device=H_rot.device))
        else:
            B_tt = B[r0:r1, r0:r1]
            B_prev = B[r0:r1, :r0]
            G_t = torch.linalg.solve_triangular(B_tt, B_prev, upper=False)
            gains.append(G_t.float())
    return H_rot.float(), gains


def ensure_lib(cu_path: str, so_path: str) -> ctypes.CDLL:
    need_build = (not os.path.isfile(so_path)) or (os.path.getmtime(cu_path) > os.path.getmtime(so_path))
    if need_build:
        cmd = ["nvcc", "-O3", "-shared", "-Xcompiler", "-fPIC", "-arch=sm_121", cu_path, "-o", so_path]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.launch_quant_mul1_checked.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.launch_quant_mul1_checked.restype = ctypes.c_int
    return lib


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bf16-head", default="/home/zurih/models/hf/DeepSeek-V4.1-Flash-1214/model-00043-of-00048.safetensors")
    ap.add_argument("--exl3-head", default="/home/zurih/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw/model-00040-of-00041.safetensors")
    ap.add_argument("--hessian", default=None, help="optional path to 5120x5120 float32 H = X^T X (.pt or .bin)")
    ap.add_argument("--cu", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "quant_mul1_v2.cu"))
    ap.add_argument("--so", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "libquant_mul1_v2.so"))
    ap.add_argument("--k2", type=int, nargs="+", default=[7, 6], help="half-bits per weight: 8=4.0bpw, 7=3.5bpw, 6=3.0bpw")
    ap.add_argument("--cs-alpha", type=float, default=0.5, help="Cauchy-Schwarz suh balancing exponent (0=keep stock suh)")
    ap.add_argument("--damp", type=float, default=0.01, help="Hessian Cholesky damping fraction")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    lib = ensure_lib(args.cu, args.so)
    H128 = hadamard128(device)
    cb = mul1_codebook(device)
    pr = torch.tensor([2 * ((p >> 3) & 3) + (p & 1) + 8 * (((p & 7) >> 1) & 1) for p in range(256)], device=device)
    pc = torch.tensor([((p >> 3) >> 2) + 8 * ((p & 7) >> 2) for p in range(256)], device=device)

    for k2 in args.k2:
        if k2 not in (6, 7, 8):
            raise ValueError(f"Unsupported k2={k2}: CUDA mul1 encoder supports k2 in {{6, 7, 8}}")

    with safe_open(args.bf16_head, framework="pt", device="cuda") as f:
        W_bf16 = f.get_tensor("head.weight")  # [129280, 5120]
    with safe_open(args.exl3_head, framework="pt", device="cuda") as f:
        suh_stock = f.get_tensor("head.suh").float()
        svh_stock = f.get_tensor("head.svh").float()
        mul1_marker = f.get_tensor("head.mul1").cpu()
    if mul1_marker.numel() != 1 or int(mul1_marker.view(torch.uint32).item()) != 0x83DCD12D:
        raise ValueError(f"Unexpected head.mul1 marker: {mul1_marker}")

    K, N = 5120, 129280
    if args.hessian:
        if args.hessian.endswith(".pt"):
            H_in = torch.load(args.hessian, map_location=device, weights_only=True).float()
            if H_in.ndim == 1 and H_in.numel() == K:
                H_in = torch.diag(H_in)
        else:
            sz = os.path.getsize(args.hessian)
            if sz != K * K * 4:
                raise ValueError(f"Expected raw float32 Hessian of {K*K*4} bytes, got {sz}")
            raw = torch.from_file(args.hessian, shared=False, size=K * K, dtype=torch.float32)
            H_in = raw.view(K, K).to(device)
        if H_in.shape != (K, K) or not torch.isfinite(H_in).all():
            raise ValueError(f"Invalid Hessian tensor shape/values: {tuple(H_in.shape)}")
        H_in = 0.5 * (H_in + H_in.T)
        H_diag = torch.diagonal(H_in)
        if H_diag.sum().item() <= 0.0:
            raise ValueError("Degenerate Hessian: non-positive trace")
        print(f"[H] Loaded Hessian {tuple(H_in.shape)} from {args.hessian} (diag min/med/max={H_diag.min():.3e}/{H_diag.median():.3e}/{H_diag.max():.3e})", flush=True)
    else:
        H_in = torch.eye(K, dtype=torch.float32, device=device)
        H_diag = None
        print("[H] No --hessian provided; using identity H=I with Cauchy-Schwarz suh balancing", flush=True)

    if args.cs_alpha > 0.0:
        suh = compute_cauchy_schwarz_suh(W_bf16.T, suh_stock, H_diag, alpha=args.cs_alpha)
    else:
        suh = suh_stock.to(torch.float16).float()

    H_rot, ldlq_gains = build_block_ldlq_factors(H_in, suh, H128, damp_frac=args.damp)
    use_ldlq = args.hessian is not None or args.cs_alpha > 0.0

    def _launch_mul1(k2: int, tin: torch.Tensor, out_t: torch.Tensor, ntiles: int) -> None:
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = lib.launch_quant_mul1_checked(k2, tin.data_ptr(), out_t.data_ptr(), ntiles, stream_ptr)
        if rc != 0:
            raise RuntimeError(f"launch_quant_mul1_checked failed with cudaError_t={rc} (k2={k2}, ntiles={ntiles})")

    def quantize_chunk(T_c: torch.Tensor, k2: int, g: float) -> torch.Tensor:
        nc = T_c.shape[1]
        nt = nc // 16
        out_u32 = torch.empty((320, nt, 4 * k2), dtype=torch.int32, device=device)
        if use_ldlq:
            E_prev = torch.zeros((K, nc), dtype=torch.float32, device=device)
            for tk in range(320):
                r0, r1 = 16 * tk, 16 * (tk + 1)
                T_tile = T_c[r0:r1, :]
                if tk > 0:
                    T_tile = T_tile - ldlq_gains[tk] @ E_prev[:r0, :]
                tin = (T_tile * g).view(1, 16, nt, 16).permute(0, 2, 1, 3)[:, :, pr, pc].contiguous()
                out_tile = out_u32[tk : tk + 1]
                _launch_mul1(k2, tin, out_tile, nt)
                Tq_tile = decode_u32(out_tile, k2, cb) / g
                E_prev[r0:r1, :] = Tq_tile - T_c[r0:r1, :]
        else:
            tin = (T_c * g).view(320, 16, nt, 16).permute(0, 2, 1, 3)[:, :, pr, pc].contiguous()
            _launch_mul1(k2, tin, out_u32, 320 * nt)
        torch.cuda.synchronize()
        return out_u32

    os.makedirs(args.out_dir, exist_ok=True)
    for k2 in args.k2:
        bpw_tag = f"{k2 / 2:.1f}bpw".replace(".", "p").replace("p0", "")
        # Gain probe using the SAME quantization algorithm (LDLQ if enabled) on 1024-col representative slices
        probe_idx = torch.cat([torch.arange(0, 512, device=device), torch.arange(64000, 64512, device=device)])
        W_sub = W_bf16[probe_idx, :].T.float()
        svh_sub = svh_stock[probe_idx]
        T_sub = had_right(had_left(W_sub / suh[:, None] / svh_sub[None, :], H128), H128)
        best: tuple[float, float] | None = None
        for g in (1.65, 1.80, 1.95, 2.10, 2.25):
            out_u32 = quantize_chunk(T_sub, k2, g)
            Tq = decode_u32(out_u32, k2, cb)
            Wq = suh[:, None] * had_right(had_left(Tq, H128), H128)
            HWq = H_in @ Wq
            num = (W_sub * HWq).sum(dim=0)
            den = (Wq * HWq).sum(dim=0).clamp(min=1e-12)
            svh_r = (num / den).to(torch.float16).float()
            diff = Wq * svh_r[None, :] - W_sub
            h_err = math.sqrt((diff * (H_in @ diff)).sum().clamp(min=0.0).item() / (W_sub * (H_in @ W_sub)).sum().clamp(min=1e-12).item())
            print(f"  [probe K2={k2} g={g:.2f}] H_rel_err={h_err:.5f}", flush=True)
            if math.isfinite(h_err) and (best is None or h_err < best[0]):
                best = (h_err, g)
        if best is None:
            raise RuntimeError(f"All gain probes produced non-finite error for K2={k2}")
        g = best[1]
        print(f"--> K2={k2} ({bpw_tag}) selected gain={g:.2f} (probe H_rel_err={best[0]:.5f})", flush=True)

        t0 = time.monotonic()
        tr_full = torch.empty((K // 16, N // 16, 8 * k2), dtype=torch.int16, device="cpu")
        svh_full = torch.empty((N,), dtype=torch.float16, device="cpu")
        h_num_sq = 0.0
        h_den_sq = 0.0
        w_num_sq = 0.0
        w_den_sq = 0.0
        chunk = 4096

        for c0 in range(0, N, chunk):
            c1 = min(N, c0 + chunk)
            nc = c1 - c0
            nt = nc // 16
            W_c = W_bf16[c0:c1, :].T.float()  # [5120, nc]
            svh_c = svh_stock[c0:c1]
            T_c = had_right(had_left(W_c / suh[:, None] / svh_c[None, :], H128), H128)  # [5120, nc]
            out_u32 = quantize_chunk(T_c, k2, g)

            # Closed-form H-weighted least-squares svh refit per output column
            Tq = decode_u32(out_u32, k2, cb)
            Wq_unit = suh[:, None] * had_right(had_left(Tq, H128), H128)
            HWq = H_in @ Wq_unit
            den_c = (Wq_unit * HWq).sum(dim=0)
            if (den_c <= 0).any():
                raise RuntimeError(f"Degenerate H-weighted denominator in chunk [{c0}:{c1}]")
            svh_new = ((W_c * HWq).sum(dim=0) / den_c).to(torch.float16)
            if not torch.isfinite(svh_new).all() or (svh_new == 0).sum().item() > nc // 100:
                raise RuntimeError(f"Degenerate svh_new in chunk [{c0}:{c1}]")
            W_hat = Wq_unit * svh_new.float()[None, :]
            diff = W_hat - W_c
            h_num_sq += (diff * (H_in @ diff)).sum().clamp(min=0.0).item()
            h_den_sq += (W_c * (H_in @ W_c)).sum().clamp(min=1e-12).item()
            w_num_sq += diff.pow(2).sum().item()
            w_den_sq += W_c.pow(2).sum().item()

            tr_full[:, c0 // 16 : c1 // 16, :] = out_u32.view(torch.int16).reshape(320, nt, 8 * k2).cpu()
            svh_full[c0:c1] = svh_new.cpu()
            if c0 % (chunk * 4) == 0 or c1 == N:
                print(
                    f"  [{bpw_tag}] {c1}/{N} ({time.monotonic() - t0:.1f}s) "
                    f"H_rel={math.sqrt(h_num_sq / h_den_sq):.5f} W_rel={math.sqrt(w_num_sq / w_den_sq):.5f}",
                    flush=True,
                )

        h_rel = math.sqrt(h_num_sq / h_den_sq)
        w_rel = math.sqrt(w_num_sq / w_den_sq)
        suffix = "_hess" if args.hessian else ("_cs" if args.cs_alpha > 0.0 else "_plain")
        out_path = os.path.join(args.out_dir, f"ds_head_{bpw_tag}{suffix}.safetensors")
        save_file({
            "ds_head.trellis": tr_full.contiguous(),
            "ds_head.suh": suh.to(torch.float16).cpu().contiguous(),
            "ds_head.svh": svh_full.contiguous(),
            "ds_head.mul1": mul1_marker.contiguous(),
        }, out_path)
        os.chmod(out_path, 0o644)
        sz_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(
            f"SAVED {out_path} ({sz_mb:.1f} MiB, {sz_mb / 2:.1f} MiB/rank) "
            f"H_rel={h_rel:.5f} W_rel={w_rel:.5f} elapsed={time.monotonic() - t0:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
