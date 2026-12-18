"""VS Code / local launcher. Dataset paths and training settings live in YAML.

Examples: python run_local.py check | train | eval | pack | export
No edits to installed Ultralytics files. All child commands use this interpreter.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "runs" / "last_run.json"
VARIANTS = ("baseline", "uib", "scdown", "nano")


def local_path(value, relative_to):
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (Path(relative_to) / path).resolve()


def load_settings(config):
    config = Path(config).expanduser().resolve()
    with config.open(encoding="utf-8-sig") as handle:
        settings = yaml.safe_load(handle)
    if not isinstance(settings, dict) or not settings.get("data_yaml"):
        raise ValueError("Thêm data_yaml: 'D:/datasets/drone/data.yaml' vào local_config.yaml.")
    defaults = {"variant": "nano", "epochs": 100, "imgsz": 640, "batch": 8,
                "device": "auto", "workers": 0, "seed": 42, "amp": False,
                "project": "runs/train", "run_name": None, "pretrained": "yolo11n.pt"}
    defaults.update(settings)
    if defaults["variant"] not in VARIANTS:
        raise ValueError("variant phải là baseline, uib, scdown hoặc nano.")
    for key in ("epochs", "imgsz", "batch"):
        if isinstance(defaults[key], bool) or int(defaults[key]) <= 0:
            raise ValueError(f"{key} phải là số nguyên dương.")
        defaults[key] = int(defaults[key])
    if defaults["imgsz"] % 32:
        raise ValueError("imgsz cần chia hết cho 32, ví dụ 640 hoặc 512.")
    for key in ("workers", "seed"):
        defaults[key] = int(defaults[key])
        if defaults[key] < 0:
            raise ValueError(f"{key} không được âm.")
    if not isinstance(defaults["amp"], bool):
        raise ValueError("amp phải là true hoặc false trong YAML.")
    defaults["data_yaml"] = local_path(defaults["data_yaml"], config.parent)
    defaults["project"] = local_path(defaults["project"], config.parent)
    return defaults


def prepare_dataset(data_yaml, cache_dir, required_test=False):
    """Resolve dataset-relative paths, save a copy, never edit the user's YAML.

    A relative `path` is defined relative to the original data.yaml directory.
    Missing `path` uses that same directory. Both common YOLO folder layouts
    and split lists / existing image-list files are accepted.
    """
    data_yaml = Path(data_yaml).resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Chưa tìm thấy data.yaml: {data_yaml}\n"
            "Mở local_config.yaml và sửa data_yaml thành đường dẫn file thật."
        )
    with data_yaml.open(encoding="utf-8-sig") as handle:
        original = yaml.safe_load(handle)
    if not isinstance(original, dict):
        raise ValueError("data.yaml cần chứa train, val và names.")
    names = original.get("names")
    if isinstance(names, list) and names:
        names = {i: str(value) for i, value in enumerate(names)}
    elif isinstance(names, dict) and names:
        names = {int(k): str(v) for k, v in names.items()}
        if sorted(names) != list(range(len(names))):
            raise ValueError("ID trong names phải liên tiếp từ 0 đến số lớp - 1.")
        names = dict(sorted(names.items()))
    else:
        raise ValueError("data.yaml cần names đúng thứ tự ID nhãn; không tự thay tên lớp.")
    if "nc" in original and int(original["nc"]) != len(names):
        raise ValueError("nc trong data.yaml không bằng số phần tử names.")
    base = local_path(original.get("path") or ".", data_yaml.parent)
    resolved = deepcopy(original)
    resolved["path"] = str(base)
    resolved["names"] = names
    resolved["nc"] = len(names)
    resolved.pop("download", None)  # This launcher works with local files only.
    paths = {}
    for split in ("train", "val", "test"):
        raw = original.get(split)
        required = split in ("train", "val") or (split == "test" and required_test)
        if raw is None or raw == "":
            if required:
                raise ValueError(f"data.yaml thiếu {split}.")
            resolved.pop(split, None)
            continue
        values = raw if isinstance(raw, list) else [raw]
        if not values or not all(isinstance(v, str) and v for v in values):
            raise ValueError(f"{split} phải là đường dẫn hoặc danh sách đường dẫn.")
        candidates = [local_path(value, base) for value in values]
        if required:
            for candidate in candidates:
                if not candidate.exists():
                    raise FileNotFoundError(
                        f"Chưa tìm thấy {split}: {candidate}\n"
                        f"Kiểm tra path và {split} trong {data_yaml}."
                    )
        paths[split] = [str(p) for p in candidates]
        resolved[split] = paths[split] if isinstance(raw, list) else paths[split][0]
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(str(data_yaml).encode()).hexdigest()[:12]
    prepared = cache_dir / f"data_{key}.yaml"
    prepared.write_text(yaml.safe_dump(resolved, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return prepared, {"original": str(data_yaml), "dataset_root": str(base),
                      "splits": paths, "names": names, "classes": len(names)}


def choose_device(requested):
    requested = str(requested).lower()
    if requested == "cpu":
        return "cpu"
    if requested not in ("auto", "0"):
        raise ValueError("device dùng auto, '0' hoặc cpu; bộ kit dùng một GPU.")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Chưa cài PyTorch. Làm bước cài môi trường trong README_VI.md.") from exc
    available = torch.cuda.is_available()
    if requested == "0" and not available:
        raise RuntimeError("device=0 nhưng PyTorch chưa thấy CUDA. Kiểm tra bản PyTorch GPU và driver NVIDIA.")
    return "0" if available else "cpu"


def find_run(run=None):
    if run:
        result = local_path(run, ROOT)
    elif STATE.is_file():
        result = Path(json.loads(STATE.read_text(encoding="utf-8"))["run_dir"])
    else:
        raise FileNotFoundError("Chưa có lượt train hoàn tất. Train trước hoặc thêm --run đường_dẫn_run.")
    if not result.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục train: {result}")
    return result.resolve()


def execute(command, dry_run):
    print("Lệnh chạy:", subprocess.list2cmdline(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "train", "eval", "pack", "export"))
    parser.add_argument("--config", default=str(ROOT / "local_config.yaml"))
    parser.add_argument("--variant", choices=VARIANTS, default=None)
    parser.add_argument("--run", default=None, help="Use a particular completed run instead of the last one")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--dry-run", action="store_true", help="Resolve paths and print the command; do not train")
    args = parser.parse_args(argv)
    cfg = load_settings(args.config)
    if args.variant:
        cfg["variant"] = args.variant
    prepared = None
    if args.action in ("check", "train", "eval"):
        prepared, dataset = prepare_dataset(cfg["data_yaml"], ROOT / "runs" / "local_config_cache",
                                             required_test=args.action == "eval" and args.split == "test")
        print("Dataset:", json.dumps(dataset, ensure_ascii=False, indent=2), flush=True)
    if args.action == "check":
        import torch
        import ultralytics
        from nano_yolo import check_version
        check_version()
        print("Python:", sys.executable)
        print("PyTorch:", torch.__version__)
        print("Ultralytics:", ultralytics.__version__)
        print("CUDA available:", torch.cuda.is_available())
        print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
        print("Thiết bị sẽ dùng:", choose_device(cfg["device"]))
        print("Đường dẫn dataset hợp lệ. Tiếp theo: python run_local.py train")
        return
    if args.action == "train":
        device = choose_device(cfg["device"])
        command = [sys.executable, str(ROOT / "train.py"), "--data", str(prepared),
                   "--variant", cfg["variant"], "--epochs", str(cfg["epochs"]),
                   "--imgsz", str(cfg["imgsz"]), "--batch", str(cfg["batch"]),
                   "--device", device, "--workers", str(cfg["workers"]), "--seed", str(cfg["seed"]),
                   "--project", str(cfg["project"]), "--pretrained", str(cfg["pretrained"]),
                   "--result-file", str(STATE)]
        if cfg["run_name"]:
            command += ["--name", str(cfg["run_name"])]
        if cfg["amp"]:
            command.append("--amp")
    else:
        run = find_run(args.run)
        weights = run / "weights" / "best.pt"
        if args.action == "pack":
            command = [sys.executable, str(ROOT / "pack_results.py"), "--run", str(run), "--include-weights"]
        elif args.action == "export":
            command = [sys.executable, str(ROOT / "export_onnx.py"), "--weights", str(weights),
                       "--imgsz", str(cfg["imgsz"]), "--out", str(run / "export_nano")]
        else:
            command = [sys.executable, str(ROOT / "evaluate.py"), "--weights", str(weights),
                       "--data", str(prepared), "--split", args.split, "--imgsz", str(cfg["imgsz"]),
                       "--batch", str(cfg["batch"]), "--device", choose_device(cfg["device"])]
        if args.action in ("eval", "export") and not weights.is_file():
            raise FileNotFoundError(f"Chưa có best.pt: {weights}")
    execute(command, args.dry_run)


if __name__ == "__main__":
    # main guard is required for Windows' multiprocessing start method.
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.CalledProcessError, yaml.YAMLError) as error:
        print("LỖI:", error, file=sys.stderr)
        sys.exit(1)
