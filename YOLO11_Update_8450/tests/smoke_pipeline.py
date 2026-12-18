"""Functional integration test on synthetic shapes; NOT a detection benchmark.

Exercises custom construction, transfer, train, checkpoint rebuild, validation,
ONNX checker and PyTorch/ONNX Runtime numeric agreement.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nano_yolo.common import write_json
from nano_yolo.model import NanoDetectionModel, wrap_for_yolo
from ultralytics import YOLO


def generate_dataset(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", 6), ("val", 3)):
        for i in range(count):
            image_dir = directory / "images" / split
            label_dir = directory / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            image = Image.new("RGB", (96, 96), (30 + i * 5, 35, 40))
            draw = ImageDraw.Draw(image)
            left, top, right, bottom = 16 + i, 18, 62 + i, 75
            draw.rectangle((left, top, right, bottom), fill=[(240, 30, 20), (20, 230, 40), (40, 60, 240)][i % 3])
            image.save(image_dir / f"{i}.jpg")
            label = f"{i % 3} {(left+right)/192:.6f} {(top+bottom)/192:.6f} {(right-left)/96:.6f} {(bottom-top)/96:.6f}\n"
            (label_dir / f"{i}.txt").write_text(label)
    config = directory / "data.yaml"
    config.write_text(yaml.safe_dump({"path": str(directory.resolve()), "train": "images/train",
                                     "val": "images/val", "names": ["synthetic_red", "synthetic_green", "synthetic_blue"]}))
    return config


def run(command, log):
    with log.open("w") as handle:
        process = subprocess.run([sys.executable] + command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    if process.returncode:
        print(log.read_text()[-18000:])
        raise RuntimeError(f"Failed: {command}. Log: {log}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/tmp/yolo11-nano-smoke")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    results = {}
    models = {}
    for variant in ("baseline", "uib", "scdown", "nano"):
        torch.manual_seed(42)
        model = NanoDetectionModel(ROOT / "configs" / f"yolo11n_{variant}.yaml", nc=3, verbose=False)
        assert model.stride.tolist() == [8.0, 16.0, 32.0]
        assert model.nano_changes["uib_layers"] == ([13, 19] if variant in ("uib", "nano") else [])
        assert model.nano_changes["scdown_layers"] == ([5, 7] if variant in ("scdown", "nano") else [])
        model.eval()
        with torch.no_grad():
            prediction = model(torch.rand(1, 3, 64, 64))[0]
        assert list(prediction.shape) == [1, 7, 84]
        assert torch.isfinite(prediction).all()
        model.train()
        features = model(torch.rand(2, 3, 64, 64))
        def tensors(value):
            if isinstance(value, torch.Tensor):
                yield value
            elif isinstance(value, dict):
                for child in value.values():
                    yield from tensors(child)
            elif isinstance(value, (tuple, list)):
                for child in value:
                    yield from tensors(child)
        sum(f.square().mean() for f in tensors(features)).backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        assert any(p.grad is not None for p in model.model[13].parameters())
        results[variant] = {"parameters": sum(p.numel() for p in model.parameters()),
                            "changes": model.nano_changes, "forward_backward": "pass"}
        models[variant] = model
    assert results["nano"]["parameters"] < results["baseline"]["parameters"]
    baseline = models["baseline"]
    combined = models["nano"]
    combined.load(baseline, verbose=False)
    assert torch.equal(combined.model[0].conv.weight, baseline.model[0].conv.weight)
    source = out / "donor_random.pt"
    wrap_for_yolo(baseline).save(source)
    data = generate_dataset(out / "synthetic_data")
    project = out / "runs"
    run(["train.py", "--variant", "nano", "--data", str(data), "--epochs", "1", "--imgsz", "64",
         "--batch", "2", "--device", "cpu", "--workers", "0", "--pretrained", str(source),
         "--project", str(project), "--name", "smoke"], out / "train.log")
    weights = project / "smoke" / "weights" / "best.pt"
    reloaded = YOLO(str(weights), task="detect")
    assert reloaded.model.nano_changes == {"uib_layers": [13, 19], "scdown_layers": [5, 7]}
    # Reconstruct from the checkpoint YAML, just as the trainer does on resume.
    rebuilt = NanoDetectionModel(reloaded.model.yaml, nc=3, verbose=False)
    rebuilt.load(reloaded.model, verbose=False)
    assert rebuilt.nano_changes == reloaded.model.nano_changes
    run(["evaluate.py", "--weights", str(weights), "--data", str(data), "--device", "cpu",
         "--batch", "2", "--imgsz", "64"], out / "evaluate.log")
    run(["export_onnx.py", "--weights", str(weights), "--imgsz", "64", "--out", str(out / "export")], out / "export.log")
    import onnxruntime as ort

    session = ort.InferenceSession(str(out / "export" / "model.onnx"), providers=["CPUExecutionProvider"])
    inputs = np.random.default_rng(7).random((1, 3, 64, 64), dtype=np.float32)
    reloaded.model.float().eval()
    with torch.no_grad():
        reference = reloaded.model(torch.from_numpy(inputs))[0].numpy()
    actual = session.run(None, {session.get_inputs()[0].name: inputs})[0]
    np.testing.assert_allclose(reference, actual, rtol=1e-3, atol=1e-3)
    run(["pack_results.py", "--run", str(project / "smoke")], out / "pack.log")
    results["integration"] = {
        "synthetic_train_epochs": 1, "checkpoint_reload": "pass", "rebuild_from_checkpoint_yaml": "pass",
        "validation_cli": "pass", "onnx_checker": "pass", "onnxruntime_parity": "pass",
        "onnx_max_abs_error": float(np.max(np.abs(reference - actual))),
        "result_bundle": "pass", "jetson_tensorrt": "not tested: hardware not available",
        "real_dataset_accuracy": "not tested: synthetic data only",
    }
    write_json(out / "smoke_report.json", results)
    print("PASS:", out / "smoke_report.json")


if __name__ == "__main__":
    main()
