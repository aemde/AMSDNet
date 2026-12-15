"""Profile model parameters, MACs/FLOPs, latency (ms), and peak GPU memory.

Usage:
  python scripts/profile_model.py --config configs/drive_amsdnet.yml
  python scripts/profile_model.py --config configs/baseline_fsgnet_full_grm.yml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import build_model


def main():
    ap = argparse.ArgumentParser(description="Profile Model Complexity & Latency")
    ap.add_argument("--config", required=True, help="Path to config YAML")
    ap.add_argument("--warmup", type=int, default=10, help="Warmup iterations")
    ap.add_argument("--repeat", type=int, default=50, help="Timing benchmark iterations")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device).eval()

    d_cfg = cfg.get("dataset", {})
    h, w = tuple(d_cfg.get("input_size", [608, 608]))
    in_channels = int(cfg.get("model", {}).get("in_channels", 3))
    x = torch.randn(1, in_channels, h, w, device=device)

    # 1. Parameter count
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # 2. FLOPs / MACs estimation
    macs, flops = None, None
    try:
        from thop import profile
        macs, _ = profile(model, inputs=(x,), verbose=False)
        flops = float(macs * 2)
    except Exception:
        pass

    # 3. Latency Benchmark
    with torch.no_grad():
        for _ in range(args.warmup):
            _ = model(x)

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.time()
        for _ in range(args.repeat):
            _ = model(x)

        if device.type == "cuda":
            torch.cuda.synchronize()
        total_time = time.time() - t0

    latency_ms = (total_time / args.repeat) * 1000.0
    fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0

    peak_mem_mb = None
    if device.type == "cuda":
        peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

    m_name = cfg.get("model", {}).get("name", "Model")
    print(f"\n==================================================")
    print(f" PROFILE REPORT: {m_name} on {device.type.upper()}")
    print(f"==================================================")
    print(f"  Input Resolution  : {in_channels}x{h}x{w}")
    print(f"  Total Parameters  : {total_params / 1e6:.4f} M ({total_params:,})")
    print(f"  Trainable Params  : {trainable_params / 1e6:.4f} M ({trainable_params:,})")
    if macs is not None:
        print(f"  GMACs             : {macs / 1e9:.3f} G")
        print(f"  GFLOPs            : {flops / 1e9:.3f} G")
    print(f"  Inference Latency : {latency_ms:.2f} ms / image")
    print(f"  Throughput (FPS)  : {fps:.2f} frames/sec")
    if peak_mem_mb is not None:
        print(f"  Peak VRAM (eval)  : {peak_mem_mb:.2f} MB")
    print(f"==================================================\n")


if __name__ == "__main__":
    main()
