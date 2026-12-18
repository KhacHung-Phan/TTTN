"""Save standard low-confidence AP metrics and per-class results."""

import argparse
from pathlib import Path

from ultralytics import YOLO

from nano_yolo import check_version
from nano_yolo.common import environment, file_sha256, write_json
from nano_yolo.model import NanoDetectionModel  # noqa: F401; stable checkpoint import


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    check_version()
    weights = Path(args.weights).resolve()
    run = weights.parent.parent
    model = YOLO(str(weights), task="detect")
    metrics = model.val(
        data=str(Path(args.data).resolve()), split=args.split,
        imgsz=args.imgsz, batch=args.batch, device=args.device, workers=0,
        conf=0.001, iou=0.7, max_det=300, half=False, plots=True,
        project=str(run / "evaluation"), name=args.split, exist_ok=False,
    )
    names = model.names
    rows = []
    for position, class_id in enumerate(metrics.box.ap_class_index.tolist()):
        p, r, ap50, ap = metrics.box.class_result(position)
        rows.append({
            "class_id": int(class_id), "class_name": names[int(class_id)],
            "precision": float(p), "recall": float(r),
            "mAP50": float(ap50), "mAP50_95": float(ap),
        })
    result = {
        "weights": str(weights), "weights_sha256": file_sha256(weights),
        "split": args.split, "imgsz": args.imgsz,
        "metrics": {k: float(v) for k, v in metrics.results_dict.items()},
        "per_class": rows, "speed_ms_on_this_machine": metrics.speed,
        "parameters": sum(p.numel() for p in model.model.parameters()),
        "changes": getattr(model.model, "nano_changes", {}),
        "environment": environment(), "plots_directory": str(metrics.save_dir),
        "precision_recall_note": "Ultralytics P/R at its selected F1 operating point; AP uses the PR curve.",
        "latency_note": "These timings belong to this machine; they are not Jetson Nano FPS.",
    }
    output = run / f"metrics_{args.split}.json"
    write_json(output, result)
    print("Saved:", output)


if __name__ == "__main__":
    main()
