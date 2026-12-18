"""Train bằng một file: python train_yolo11n_uib_scdown.py

Sửa DATASET_ROOT ở phần cấu hình. Dùng thermal.yaml hiện có, không ghi đè.
Đã kiểm tra với Ultralytics 8.4.50 và PyTorch 2.11.0 trên CPU.
Giữ file Python này khi cần nạp lại checkpoint chứa các khối tùy biến.
"""

from copy import deepcopy
import json
from pathlib import Path
import sys

import torch
import torch.nn as nn
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules import C2f, C3k2, Conv, SCDown
from ultralytics.nn.tasks import DetectionModel, yaml_model_load
from ultralytics.utils.torch_utils import initialize_weights


# ==================== 1. CẤU HÌNH BẠN SỬA ====================

DATASET_ROOT = Path(r"E:\UTE\UTE HK6\DA1\Drone\Dataset\RGBT-3M\RGBT_Thermal_YOLO")
DATA_YAML = DATASET_ROOT / "thermal.yaml"

MODEL_NAME = "yolo11n.pt"
USE_LIGHT_MODEL = True      # True: UIBLite + SCDown. False: YOLO11n gốc đối chứng.

IMG_SIZE = 640
EPOCHS = 30
BATCH_SIZE = 4
WORKERS = 0
PATIENCE = 10
DEVICE = 0 if torch.cuda.is_available() else "cpu"
AMP = torch.cuda.is_available()

PROJECT_NAME = str(Path(__file__).resolve().parent / "runs_thermal")
EXPERIMENT_NAME = "yolo11n_uib_scdown_thermal"


# ==================== 2. MODEL TÙY BIẾN ====================
# Các khối nằm ngay trong file này, không cần thư mục nano_yolo hay YAML model.

class UIBLite(nn.Module):
    """PW 1x1 -> DW 3x3 -> PW 1x1 tuyến tính, expansion=1 và residual."""
    def __init__(self, channels):
        super().__init__()
        self.expand = Conv(channels, channels, 1)
        self.depthwise = Conv(channels, channels, 3, g=channels)
        self.project = Conv(channels, channels, 1, act=False)

    def forward(self, x):
        return x + self.project(self.depthwise(self.expand(x)))


class C3k2UIB(C2f):
    """Giữ shell chia/ghép nhánh, thay Bottleneck bên trong bằng UIBLite."""
    def __init__(self, c1, c2, n=1, e=0.5):
        super().__init__(c1, c2, n=n, shortcut=True, e=e)
        self.m = nn.ModuleList(UIBLite(self.c) for _ in range(n))


class NanoDetectionModel(DetectionModel):
    def __init__(self, cfg="yolo11n.yaml", ch=3, nc=None, verbose=True):
        actual = deepcopy(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
        # Parser chuẩn tính kích thước bằng shell C3k2; sau đó thay đúng khối.
        parsed = deepcopy(actual)
        for layer in parsed["backbone"] + parsed["head"]:
            if layer[2] == "C3k2UIB":
                layer[2] = "C3k2"
        super().__init__(cfg=parsed, ch=ch, nc=nc, verbose=False)
        if len(self.model) != 24:
            raise ValueError("File này dành cho kiến trúc YOLO11 detection 24 layer.")

        for index in (5, 7):
            old = self.model[index]
            if isinstance(old, SCDown):
                continue
            if not isinstance(old, Conv):
                raise TypeError(f"Layer {index} không phải Conv của YOLO11.")
            new = SCDown(old.conv.in_channels, old.conv.out_channels, k=3, s=2)
            self._replace(index, old, new)

        for index in (13, 19):
            old = self.model[index]
            if not isinstance(old, C3k2):
                raise TypeError(f"Layer {index} không phải C3k2 của YOLO11.")
            c2 = old.cv2.conv.out_channels
            new = C3k2UIB(old.cv1.conv.in_channels, c2, n=len(old.m), e=old.c / c2)
            new.cv1, new.cv2 = old.cv1, old.cv2
            self._replace(index, old, new)

        layers = self.yaml["backbone"] + self.yaml["head"]
        for index in (5, 7):
            layers[index][2] = "SCDown"
        for index in (13, 19):
            layers[index][2] = "C3k2UIB"
        self.nano_changes = {"scdown_layers": [5, 7], "uib_layers": [13, 19]}
        if verbose:
            print("Model đã thay: SCDown 5/7, UIBLite trong C3k2 13/19.")
            self.info()

    def _replace(self, index, old, new):
        initialize_weights(new)
        new.i, new.f = old.i, old.f
        new.type = type(new).__name__
        new.np = sum(p.numel() for p in new.parameters())
        self.model[index] = new


class NanoTrainer(DetectionTrainer):
    """Giữ model tùy biến khi Ultralytics dựng lại mạng trước train."""
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = NanoDetectionModel(cfg, ch=self.data.get("channels", 3),
                                   nc=self.data["nc"], verbose=verbose)
        if weights is not None:
            model.load(weights)
        return model


# Đặt tên module ổn định để best.pt nạp lại được từ một tiến trình Python khác.
_MODULE = Path(__file__).stem
if __name__ == "__main__":
    sys.modules[_MODULE] = sys.modules[__name__]
for _class in (UIBLite, C3k2UIB, NanoDetectionModel, NanoTrainer):
    _class.__module__ = _MODULE


# ==================== 3. DATASET VÀ KẾT QUẢ ====================

def check_dataset():
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Không tìm thấy {DATA_YAML}. Sửa DATASET_ROOT ở đầu file.")
    with DATA_YAML.open(encoding="utf-8-sig") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict) or not all(data.get(k) for k in ("train", "val", "names")):
        raise ValueError("thermal.yaml cần có train, val và names đúng ID nhãn.")
    print(f"Dataset YAML : {DATA_YAML}")
    print(f"Tên lớp      : {data['names']}")
    # Giữ nguyên file YAML gốc và thứ tự lớp, ví dụ 0=smoke, 1=fire, 2=person.


def percent(value):
    return f"{float(value) * 100:.2f}%"


def print_validation_results(metrics):
    box, names = metrics.box, metrics.names
    print("\n" + "=" * 76)
    print("KẾT QUẢ VALIDATION")
    print(f"{'Class':<16}{'Precision':>14}{'Recall':>14}{'mAP50':>14}{'mAP50-95':>16}")
    print("-" * 76)
    print(f"{'all':<16}{percent(box.mp):>14}{percent(box.mr):>14}"
          f"{percent(box.map50):>14}{percent(box.map):>16}")
    for i, class_id in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        name = str(names[int(class_id)])
        print(f"{name:<16}{percent(p):>14}{percent(r):>14}{percent(ap50):>14}{percent(ap):>16}")
    print("Thời gian validation trên máy này (ms/ảnh):", metrics.speed)


# ==================== 4. TRAIN VÀ VALIDATE ====================

def train_and_validate():
    print(f"PyTorch: {torch.__version__} | Thiết bị: {DEVICE}")
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("Kiến trúc:", "YOLO11n + UIBLite + SCDown" if USE_LIGHT_MODEL else "YOLO11n gốc")
    # Tải pretrained như script cũ. Chỉ các tensor tương thích được chuyển sang mạng mới.
    model = YOLO(MODEL_NAME, task="detect")
    options = dict(
        data=str(DATA_YAML), imgsz=IMG_SIZE, epochs=EPOCHS, batch=BATCH_SIZE,
        device=DEVICE, workers=WORKERS, optimizer="SGD", lr0=0.01,
        momentum=0.937, weight_decay=0.0005, patience=PATIENCE,
        project=PROJECT_NAME, name=EXPERIMENT_NAME, exist_ok=False,
        save=True, plots=True, seed=42, deterministic=True, amp=AMP,
    )
    if USE_LIGHT_MODEL:
        options["trainer"] = NanoTrainer
    model.train(**options)

    save_dir = Path(model.trainer.save_dir)
    best_path = save_dir / "weights" / "best.pt"
    print("\nTrain hoàn tất:", save_dir)
    best_model = YOLO(str(best_path), task="detect")
    if USE_LIGHT_MODEL:
        changes = getattr(best_model.model, "nano_changes", None)
        if changes != {"scdown_layers": [5, 7], "uib_layers": [13, 19]}:
            raise RuntimeError("Checkpoint chưa giữ đúng model tùy biến.")
        print("Checkpoint giữ đúng các khối:", changes)

    metrics = best_model.val(
        data=str(DATA_YAML), imgsz=IMG_SIZE, batch=BATCH_SIZE, device=DEVICE,
        workers=WORKERS, plots=True, conf=0.001, iou=0.7,
        project=str(save_dir), name="validation", exist_ok=False,
    )
    print_validation_results(metrics)
    result = {
        "model": "UIBLite + SCDown" if USE_LIGHT_MODEL else "YOLO11n baseline",
        "metrics": {k: float(v) for k, v in metrics.results_dict.items()},
        "parameters_after_fusion": sum(p.numel() for p in best_model.model.parameters()),
        "changes": getattr(best_model.model, "nano_changes", {}),
        "best_weights": str(best_path),
        "speed_ms_on_training_machine": metrics.speed,
    }
    (save_dir / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBest model: {best_path}")
    print(f"Gửi lại results.csv, results.png và summary.json trong: {save_dir}")


def main():
    check_dataset()
    train_and_validate()


if __name__ == "__main__":
    main()
