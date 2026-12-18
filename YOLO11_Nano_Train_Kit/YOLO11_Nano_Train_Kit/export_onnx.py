"""Export on a training computer; build the FP16 TensorRT engine ON Nano."""

import argparse
import shutil
from pathlib import Path

import onnx
from ultralytics import YOLO

from nano_yolo import check_version
from nano_yolo.common import file_sha256, write_json
from nano_yolo.model import NanoDetectionModel  # noqa: F401


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out", default="export_nano")
    args = parser.parse_args()
    check_version()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(Path(args.weights).resolve()), task="detect")
    exported = Path(model.export(
        format="onnx", imgsz=args.imgsz, batch=1, dynamic=False,
        simplify=False, opset=12, half=False, device="cpu", nms=False,
    ))
    target = out / "model.onnx"
    if exported.resolve() != target:
        shutil.copy2(exported, target)
    graph = onnx.load(str(target))
    onnx.checker.check_model(graph)
    write_json(out / "class_names.json", model.names)
    write_json(out / "export_info.json", {
        "onnx_sha256": file_sha256(target), "checkpoint_sha256": file_sha256(args.weights),
        "imgsz": args.imgsz, "batch": 1, "opset": 12, "onnx_dtype": "FP32",
        "input": [{"name": x.name, "shape": [d.dim_value for d in x.type.tensor_type.shape.dim]}
                  for x in graph.graph.input],
        "nms_in_graph": False,
        "note": "Build and benchmark TensorRT FP16 on Jetson Nano; TRT8.2 parser compatibility still needs a device test.",
    })
    print("ONNX checked:", target)
    print("Copy this directory and jetson/benchmark_trt.py to Nano; follow JETSON_NANO.md.")


if __name__ == "__main__":
    main()
