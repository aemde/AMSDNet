import argparse
from pathlib import Path
import yaml
import torch
from torch.utils.data import DataLoader

from src.models import build_model
from src.data import RetinalVesselDataset, resolve_data_dir
from src.engine import evaluate_model


def main():
    parser = argparse.ArgumentParser(description="Evaluate AMSD-Net Checkpoint")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--data-root", type=str, default=None, help="Path to dataset root (optional override)")
    parser.add_argument("--split", type=str, default="test", help="Dataset split to evaluate ('test' or 'val')")
    parser.add_argument("--threshold", type=float, default=0.5, help="Binarization threshold (default 0.5)")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save predicted masks PNG (optional)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)

    print(f"[*] Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt)

    d_cfg = cfg.get("dataset", {})
    raw_data_root = args.data_root if args.data_root else d_cfg.get("data_root", "auto")
    d_name = d_cfg.get("name", "DRIVE")
    data_root = resolve_data_dir(raw_data_root, d_name)

    eval_ds = RetinalVesselDataset(
        data_root=str(data_root),
        split=args.split,
        dataset_name=d_name,
        input_size=tuple(d_cfg.get("input_size", [608, 608])),
        augment=False,
    )
    eval_loader = DataLoader(eval_ds, batch_size=1, shuffle=False)

    print(f"[*] Evaluating on {len(eval_ds)} images ({args.split} split) at threshold {args.threshold}...")
    metrics = evaluate_model(model, eval_loader, device, threshold=args.threshold, save_dir=args.save_dir)

    print(f"\n=== EVALUATION REPORT [{d_name} - {args.split.upper()} - THRESHOLD {args.threshold}] ===")
    for k, v in metrics.items():
        print(f"  {k:15s}: {v:.6f}")


if __name__ == "__main__":
    main()
