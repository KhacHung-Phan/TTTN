"""Run from the unzipped kit root; do not use stock `yolo train` for custom YAML."""

import argparse
from pathlib import Path

from nano_yolo import check_version
from nano_yolo.common import environment, write_json
from nano_yolo.trainer import NanoDetectionTrainer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Your YOLO detection data.yaml")
    parser.add_argument("--variant", choices=["baseline", "uib", "scdown", "nano"], default="nano")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="0 for one CUDA GPU, or cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default=None)
    parser.add_argument("--pretrained", default="yolo11n.pt", help="YOLO11n .pt or none")
    parser.add_argument("--resume", default=None, help="Path to last.pt from this kit")
    parser.add_argument("--amp", action="store_true", help="Optional AMP; off for matched first experiments")
    parser.add_argument("--result-file", default=None, help="Optional JSON with the actual completed run directory")
    return parser.parse_args()


def main():
    args = parse_args()
    check_version()
    if "," in args.device:
        raise ValueError("This starter kit is validated for one GPU or CPU, not DDP.")
    root = Path(__file__).resolve().parent
    cfg = root / "configs" / f"yolo11n_{args.variant}.yaml"
    overrides = {
        "model": str(cfg), "data": str(Path(args.data).resolve()), "task": "detect",
        "epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch,
        "device": args.device, "workers": args.workers, "seed": args.seed,
        "deterministic": True, "optimizer": "AdamW", "lr0": 0.001,
        "lrf": 0.01, "weight_decay": 0.0005, "warmup_epochs": 3.0,
        "patience": args.epochs + 1, "close_mosaic": 10 if args.epochs > 10 else 0,
        "amp": args.amp, "cache": False, "plots": True,
        "project": args.project, "name": args.name or f"{args.variant}_s{args.seed}",
        "exist_ok": False,
        "pretrained": False if args.pretrained.lower() == "none" else args.pretrained,
    }
    if args.resume:
        overrides["resume"] = str(Path(args.resume).resolve())
    trainer = NanoDetectionTrainer(overrides=overrides)
    manifest = {
        "experiment": vars(args), "environment": environment(),
        "notes": [
            "Changed blocks start randomly; matching pretrained tensors are transferred.",
            "No FPS or mAP gain is assumed before real-dataset and Jetson measurements.",
            "train/val/test must be split by video/session when frames are related.",
        ],
    }
    write_json(trainer.save_dir / "experiment.json", manifest)

    def record_actual_graph(current):
        model = current.model
        write_json(current.save_dir / "actual_graph.json", {
            "changes": model.nano_changes,
            "parameters": sum(p.numel() for p in model.parameters()),
            "strides": model.stride.tolist(),
            "yaml": model.yaml,
            "layers": [{"index": i, "module": type(m).__name__, "from": m.f}
                       for i, m in enumerate(model.model)],
        })
    trainer.add_callback("on_pretrain_routine_end", record_actual_graph)
    trainer.train()
    if args.result_file:
        write_json(Path(args.result_file).resolve(), {
            "run_dir": str(trainer.save_dir.resolve()),
            "best_weights": str((trainer.save_dir / "weights" / "best.pt").resolve()),
            "variant": getattr(trainer.model, "yaml", {}).get("experiment_variant", args.variant),
        })
    print("\nTraining finished. Run evaluate.py then pack_results.py for this directory:")
    print(trainer.save_dir.resolve())


if __name__ == "__main__":
    main()
