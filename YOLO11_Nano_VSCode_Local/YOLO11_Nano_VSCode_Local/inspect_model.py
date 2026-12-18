import argparse
import csv
from pathlib import Path

import torch
from ultralytics.utils.torch_utils import get_flops

from nano_yolo.common import environment, write_json
from nano_yolo.model import NanoDetectionModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nc", type=int, default=3, help="Set to the actual number of dataset classes")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out", default="model_inspection")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parent
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for variant in ("baseline", "uib", "scdown", "nano"):
        torch.manual_seed(42)
        model = NanoDetectionModel(root / "configs" / f"yolo11n_{variant}.yaml", nc=args.nc, verbose=False)
        rows, handles = [], []
        for index, module in enumerate(model.model):
            def hook(m, inputs, output, index=index):
                shape = list(output.shape) if isinstance(output, torch.Tensor) else "Detect outputs"
                rows.append({"index": index, "from": str(m.f), "module": type(m).__name__,
                             "parameters": sum(p.numel() for p in m.parameters()), "output": shape})
            handles.append(module.register_forward_hook(hook))
        model.eval()
        with torch.no_grad():
            output = model(torch.zeros(1, 3, args.imgsz, args.imgsz))
        for handle in handles:
            handle.remove()
        row = {"variant": variant, "classes": args.nc, "imgsz": args.imgsz,
               "parameters": sum(p.numel() for p in model.parameters()),
               "gflops_estimate": float(get_flops(model, imgsz=args.imgsz)),
               "strides": model.stride.tolist(), "prediction_shape": list(output[0].shape),
               "changes": model.nano_changes}
        summaries.append(row)
        with (out / f"{variant}_layers.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(row)
    write_json(out / "comparison.json", {"environment": environment(), "models": summaries})


if __name__ == "__main__":
    main()
