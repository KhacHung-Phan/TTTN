#!/usr/bin/env python3
"""Python 3.6+ standard-library wrapper for JetPack 4 / TensorRT 8 trtexec.

No torch, ultralytics, pycuda or training requirements needed on Nano.
Measures the network engine, not camera decode/preprocessing/NMS/display.
"""

import argparse
import json
import platform
import re
import shutil
import subprocess
from pathlib import Path


def run_logged(command, log):
    print("Running:", " ".join(str(x) for x in command), flush=True)
    with Path(log).open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   universal_newlines=True)
        for line in process.stdout:
            print(line, end="", flush=True)
            handle.write(line)
        code = process.wait()
    if code:
        raise RuntimeError("trtexec returned {}. See {}".format(code, log))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--out", default="nano_benchmark")
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    parser.add_argument("--workspace", type=int, default=512, help="MiB; try 256 on memory-limited boards")
    parser.add_argument("--trtexec", default="/usr/src/tensorrt/bin/trtexec")
    parser.add_argument("--power-note", default="Record the tested power mode and cooling here")
    args = parser.parse_args()
    binary = Path(args.trtexec)
    if not binary.is_file():
        raise FileNotFoundError("trtexec not found: {}".format(binary))
    onnx = Path(args.onnx).resolve()
    if not onnx.is_file():
        raise FileNotFoundError(str(onnx))
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    engine = out / ("model_" + args.precision + ".engine")
    build = [str(binary), "--onnx=" + str(onnx), "--saveEngine=" + str(engine),
             "--workspace=" + str(args.workspace), "--buildOnly"]
    if args.precision == "fp16":
        build.append("--fp16")
    metadata = {"platform": platform.platform(), "precision_requested": args.precision,
                "power_note": args.power_note, "build_command": build,
                "timing_boundary": "TensorRT engine; excludes image preprocessing, NMS and camera/display",
                "note": "FP16 is enabled as a builder choice; sensitive or unsupported layers may remain FP32."}
    for key, location in (("board", "/proc/device-tree/model"), ("jetpack_l4t", "/etc/nv_tegra_release")):
        path = Path(location)
        if path.is_file():
            metadata[key] = path.read_text(errors="replace").replace("\x00", "").strip()
    if shutil.which("nvpmodel"):
        p = subprocess.run(["nvpmodel", "-q"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True)
        metadata["nvpmodel_query"] = p.stdout
    (out / "device.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    run_logged(build, out / "build.log")
    run_logged([str(binary), "--loadEngine=" + str(engine), "--warmUp=2000",
                "--duration=30", "--iterations=200", "--exportTimes=" + str(out / "times.json")],
               out / "benchmark.log")
    text = (out / "benchmark.log").read_text()
    for label, key in (("GPU Compute Time", "gpu_compute_mean_ms"), ("Latency", "latency_mean_ms")):
        match = re.search(re.escape(label) + r":[^\n]*?mean = ([0-9.]+) ms", text)
        if match:
            metadata[key] = float(match.group(1))
    if metadata.get("gpu_compute_mean_ms", 0) > 0:
        metadata["inverse_gpu_time_images_per_s"] = 1000.0 / metadata["gpu_compute_mean_ms"]
    metadata["warning"] = "Inverse GPU time is not end-to-end camera FPS. Validate FP16 accuracy separately."
    (out / "summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Send the JSON and LOG files in:", out)


if __name__ == "__main__":
    main()
