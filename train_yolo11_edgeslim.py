"""YOLO11-EdgeSlim: tải một file và chạy python train_yolo11_edgeslim.py.

Sửa DATA_YAML và SOURCE_WEIGHTS ở đầu file. Không ghi đè dataset YAML.
Giảm kênh backbone/neck, giữ Conv, C3k2, SPPF, C2PSA và Detect P3/P4/P5.
Khởi tạo bằng cách lấy các kênh từ YOLO11n gốc, có xử lý Split/Concat/Attention.
Đây là khởi tạo mạng nhỏ để fine-tune, không phải pruning theo độ quan trọng.
Checkpoint chỉ chứa module Ultralytics chuẩn, không phụ thuộc file train này.
Đã kiểm tra bằng PyTorch 2.11.0 CPU và Ultralytics 8.4.50.
"""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
import yaml
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.modules import Conv, C2f, C3, Bottleneck, SPPF, C2PSA, Detect, Concat
from ultralytics.nn.modules.block import Attention, PSABlock
from ultralytics.nn.tasks import DetectionModel, yaml_model_load
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import get_flops, init_seeds


# ==================== CẤU HÌNH BẠN SỬA ====================
DATA_YAML = Path(r"E:/UTE/UTE HK6/DA1/Drone/Dataset/RGBT-3M/RGBT_Thermal_YOLO/thermal.yaml")

# Ưu tiên best.pt YOLO11n GỐC đã train của bạn; không dùng bản UIBLite/SCDown.
# Nếu đường dẫn này không tồn tại, chương trình dùng yolo11n.pt COCO.
SOURCE_WEIGHTS = r"E:/UTE HK6/DA1/Drone/Train_Thermal/runs/detect/runs_thermal/yolo11n_thermal-2/weights/best.pt"
IMG_SIZE = 640
EPOCHS = 30                 # Fine-tune; dùng nguồn đã train sẽ khác ngân sách học baseline.
BATCH_SIZE = 4
WORKERS = 0
PATIENCE = 10
SEED = 42
DEVICE = 0 if torch.cuda.is_available() else "cpu"
PROJECT = str(Path(__file__).resolve().parent / "runs_thermal")
EXPERIMENT = "yolo11_edgeslim_thermal"


# ==================== KIẾN TRÚC NẰM NGAY TRONG FILE ====================
# Kênh ở P3/P4/P5 của backbone: 96/96/128; đầu Detect nhận 48/96/128.
# Không giảm độ phân giải P3. Các block native vẫn có DWConv vốn có trong YOLO11.
MODEL_YAML = """
nc: 3
scale: n
depth_multiple: 1.0
width_multiple: 1.0
backbone:
  - [-1, 1, Conv, [16, 3, 2]]
  - [-1, 1, Conv, [24, 3, 2]]
  - [-1, 1, C3k2, [48, false, 0.25]]
  - [-1, 1, Conv, [48, 3, 2]]
  - [-1, 1, C3k2, [96, false, 0.25]]
  - [-1, 1, Conv, [96, 3, 2]]
  - [-1, 1, C3k2, [96, true]]
  - [-1, 1, Conv, [128, 3, 2]]
  - [-1, 1, C3k2, [128, true]]
  - [-1, 1, SPPF, [128, 5]]
  - [-1, 1, C2PSA, [128]]
head:
  - [-1, 1, nn.Upsample, [null, 2, nearest]]
  - [[-1, 6], 1, Concat, [1]]
  - [-1, 1, C3k2, [96, false]]
  - [-1, 1, nn.Upsample, [null, 2, nearest]]
  - [[-1, 4], 1, Concat, [1]]
  - [-1, 1, C3k2, [48, false]]
  - [-1, 1, Conv, [48, 3, 2]]
  - [[-1, 13], 1, Concat, [1]]
  - [-1, 1, C3k2, [96, false]]
  - [-1, 1, Conv, [96, 3, 2]]
  - [[-1, 10], 1, Concat, [1]]
  - [-1, 1, C3k2, [128, true]]
  - [[16, 19, 22], 1, Detect, [nc]]
"""


# ==================== CHUYỂN TRỌNG SỐ THEO ĐƯỜNG ĐI CỦA KÊNH ====================
def first(n):
    return list(range(n))


def joined(parts, source_width):
    return [j * source_width + i for j, part in enumerate(parts) for i in part]


@torch.no_grad()
def copy_conv(source, target, inputs, outputs=None):
    """Chọn cả trục vào/ra và BN; DWConv phải chọn cùng kênh vào và ra."""
    s = source.conv if isinstance(source, Conv) else source
    t = target.conv if isinstance(target, Conv) else target
    if outputs is None:
        outputs = inputs if t.groups == t.in_channels == t.out_channels else first(t.out_channels)
    if s.kernel_size != t.kernel_size or len(inputs) != t.in_channels or len(outputs) != t.out_channels:
        raise ValueError("Nguồn không phải YOLO11n tương thích với EdgeSlim.")
    weights = s.weight[outputs]
    if s.groups == t.groups == 1:
        weights = weights[:, inputs]
    elif not (s.groups == s.in_channels == s.out_channels and
              t.groups == t.in_channels == t.out_channels and outputs == inputs):
        raise ValueError("Không hỗ trợ phép chọn kênh grouped-convolution này.")
    t.weight.copy_(weights)
    if t.bias is not None:
        t.bias.copy_(s.bias[outputs] if s.bias is not None else torch.zeros_like(t.bias))
    if isinstance(target, Conv):
        if not hasattr(source, "bn"):
            raise ValueError("Hãy dùng best.pt/last.pt chưa fuse của YOLO11n gốc.")
        for key in ("weight", "bias", "running_mean", "running_var"):
            getattr(target.bn, key).copy_(getattr(source.bn, key)[outputs])
        target.bn.num_batches_tracked.copy_(source.bn.num_batches_tracked)
    return outputs


def copy_block(source, target, inputs):
    """Theo dõi đúng vị trí kênh tại các nhánh CSP và attention."""
    if type(source) is not type(target):
        raise ValueError("SOURCE_WEIGHTS cần là YOLO11n gốc, không phải bản thay block.")
    if isinstance(target, (Conv, nn.Conv2d)):
        return copy_conv(source, target, inputs)
    if isinstance(target, nn.Sequential):
        if len(source) != len(target):
            raise ValueError("Số block của nguồn không khớp YOLO11n.")
        for s, t in zip(source, target):
            inputs = copy_block(s, t, inputs)
        return inputs
    if isinstance(target, C2f):
        h, hs = first(target.c), source.c
        copy_conv(source.cv1, target.cv1, inputs, joined([h, h], hs))
        if len(source.m) != len(target.m):
            raise ValueError("Độ sâu CSP nguồn không tương thích.")
        parts = [h, h]
        for s, t in zip(source.m, target.m):
            parts.append(copy_block(s, t, parts[-1]))
        return copy_conv(source.cv2, target.cv2, joined(parts, hs))
    if isinstance(target, C3):
        a = copy_block(source.cv1, target.cv1, inputs)
        b = copy_block(source.cv2, target.cv2, inputs)
        a = copy_block(source.m, target.m, a)
        return copy_conv(source.cv3, target.cv3, joined([a, b], source.cv1.conv.out_channels))
    if isinstance(target, Bottleneck):
        out = copy_block(source.cv2, target.cv2, copy_block(source.cv1, target.cv1, inputs))
        if target.add and out != inputs:
            raise ValueError("Kênh residual không khớp.")
        return out
    if isinstance(target, SPPF):
        h = copy_block(source.cv1, target.cv1, inputs)
        return copy_conv(source.cv2, target.cv2, joined([h] * 4, source.cv1.conv.out_channels))
    if isinstance(target, C2PSA):
        h = first(target.c)
        copy_conv(source.cv1, target.cv1, inputs, joined([h, h], source.c))
        b = copy_block(source.m, target.m, h)
        return copy_conv(source.cv2, target.cv2, joined([h, b], source.c))
    if isinstance(target, PSABlock):
        out = copy_block(source.attn, target.attn, inputs)
        return copy_block(source.ffn, target.ffn, out)
    if isinstance(target, Attention):
        if (source.head_dim, source.key_dim) != (target.head_dim, target.key_dim):
            raise ValueError("Kích thước attention head nguồn không tương thích.")
        copy_conv(source.qkv, target.qkv, inputs)
        h = first(target.proj.conv.in_channels)
        copy_conv(source.pe, target.pe, h, h)
        return copy_conv(source.proj, target.proj, h)
    raise TypeError(f"Không hỗ trợ chuyển trọng số block {type(target).__name__}.")


@torch.no_grad()
def warm_start(source, target, names):
    """Nguồn COCO: chỉ sao chép dòng classifier có tên lớp trùng nhau."""
    if len(source.model) != 24 or len(target.model) != 24:
        raise ValueError("Cần checkpoint YOLO11n detection 24 layer.")
    maps, widths = {}, {}
    source_names = {str(v).strip().casefold(): int(k) for k, v in source.names.items()}
    class_pairs = [(int(k), source_names[str(v).strip().casefold()])
                   for k, v in names.items() if str(v).strip().casefold() in source_names]
    for i, (s, t) in enumerate(zip(source.model, target.model)):
        refs = t.f if isinstance(t.f, list) else [t.f]
        ids = [i + r if r < 0 else r for r in refs]
        branches = [maps[j] if j >= 0 else first(3) for j in ids]
        if isinstance(t, Detect):
            if s.legacy != t.legacy or s.reg_max != t.reg_max:
                raise ValueError("Detection head nguồn không tương thích YOLO11n.")
            for j, channels in enumerate(branches):
                copy_block(s.cv2[j], t.cv2[j], channels)
                cls_inputs = channels
                for a, b in zip(list(s.cv3[j])[:-1], list(t.cv3[j])[:-1]):
                    cls_inputs = copy_block(a, b, cls_inputs)
                for new_id, old_id in class_pairs:
                    t.cv3[j][-1].weight[new_id].copy_(s.cv3[j][-1].weight[old_id, cls_inputs])
                    t.cv3[j][-1].bias[new_id].copy_(s.cv3[j][-1].bias[old_id])
            t.dfl.load_state_dict(s.dfl.state_dict())
        elif isinstance(t, Concat):
            offset, result = 0, []
            for j, channels in zip(ids, branches):
                result += [offset + k for k in channels]
                offset += widths[j]
            maps[i], widths[i] = result, offset
        elif isinstance(t, nn.Upsample):
            maps[i], widths[i] = branches[0], widths[ids[0]]
        else:
            maps[i] = copy_block(s, t, branches[0])
            widths[i] = (s.conv if isinstance(s, Conv) else s.cv2.conv).out_channels
    target.names = names
    return [names[a] for a, _ in class_pairs]


# ==================== TRAIN VÀ BÁO KẾT QUẢ ====================
def architecture_stats(model):
    fused = deepcopy(model).cpu().float().fuse(verbose=False)
    return {"parameters_fused": sum(p.numel() for p in fused.parameters()),
            "gflops": float(get_flops(fused, IMG_SIZE))}


def main():
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Không tìm thấy {DATA_YAML}. Sửa DATA_YAML ở đầu file.")
    data = check_det_dataset(str(DATA_YAML), autodownload=False)
    names = dict(enumerate(data["names"])) if isinstance(data["names"], list) else data["names"]
    init_seeds(SEED, deterministic=True)
    print(f"PyTorch: {torch.__version__} | Dataset: {DATA_YAML}")
    print("Tên lớp:", names)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    source_path = SOURCE_WEIGHTS if SOURCE_WEIGHTS and Path(SOURCE_WEIGHTS).is_file() else "yolo11n.pt"
    if source_path != SOURCE_WEIGHTS:
        print("Không thấy checkpoint gốc đã train; dùng yolo11n.pt COCO để khởi tạo.")
    source = YOLO(source_path, task="detect").model.cpu().float()

    # YAML và checkpoint khởi tạo được tạo tự động; người dùng chỉ cần file .py.
    with TemporaryDirectory(prefix="yolo11_edgeslim_") as temporary:
        cfg = yaml.safe_load(MODEL_YAML)
        cfg["nc"] = len(names)
        # Ultralytics suy ra scale từ tên file; chữ n giữ đúng nhánh C3k2 nano.
        yaml_path = Path(temporary) / "yolo11n_edgeslim.yaml"
        yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        model = YOLO(str(yaml_path), task="detect")
        copied_classes = warm_start(source, model.model, names)
        del source
        stats = architecture_stats(model.model)
        baseline = DetectionModel(yaml_model_load("yolo11n.yaml"), nc=len(names), verbose=False)
        baseline_stats = architecture_stats(baseline)
        del baseline
        print("EdgeSlim:", stats, "| YOLO11n gốc:", baseline_stats)
        print("Đã chuyển đặc trưng và classifier các lớp:", copied_classes)
        # Nạp lại qua API chuẩn để trainer giữ cả cấu hình và trọng số đã chọn.
        initial = Path(temporary) / "edgeslim_init.pt"
        model.save(str(initial))
        model = YOLO(str(initial), task="detect")
        model.train(
            data=str(DATA_YAML), imgsz=IMG_SIZE, epochs=EPOCHS, batch=BATCH_SIZE,
            device=DEVICE, workers=WORKERS, optimizer="SGD", lr0=0.01,
            momentum=0.937, weight_decay=0.0005, patience=PATIENCE,
            project=PROJECT, name=EXPERIMENT, exist_ok=False, save=True, plots=True,
            seed=SEED, deterministic=True, amp=torch.cuda.is_available(),
        )
    save_dir = Path(model.trainer.save_dir)
    best_path = save_dir / "weights" / "best.pt"
    best = YOLO(str(best_path), task="detect")
    checkpoint_stats = architecture_stats(best.model)
    if checkpoint_stats["parameters_fused"] != stats["parameters_fused"]:
        raise RuntimeError("Kiến trúc trong checkpoint không còn đúng EdgeSlim.")
    metrics = best.val(data=str(DATA_YAML), imgsz=IMG_SIZE, batch=BATCH_SIZE,
                       device=DEVICE, workers=WORKERS, plots=True, conf=0.001, iou=0.7,
                       project=str(save_dir), name="validation", exist_ok=False)
    box = metrics.box
    print("\nKẾT QUẢ VALIDATION (đơn vị %)")
    print(f"{'Class':<16}{'Precision':>12}{'Recall':>12}{'mAP50':>12}{'mAP50-95':>12}")
    rows = [("all", box.mp, box.mr, box.map50, box.map)]
    rows += [(metrics.names[int(c)], *box.class_result(i)) for i, c in enumerate(box.ap_class_index)]
    for name, *values in rows:
        print(f"{name:<16}" + "".join(f"{float(x) * 100:>12.2f}" for x in values))
    report = {"model": "YOLO11-EdgeSlim", "source_weights": source_path,
              "initialization": "channel selection with Split/Concat/Attention mappings; not distillation",
              "copied_classifier_classes": copied_classes,
              "architecture": stats, "baseline_architecture": baseline_stats,
              "imgsz": IMG_SIZE, "epochs_requested": EPOCHS, "seed": SEED,
              "metrics": {k: float(v) for k, v in metrics.results_dict.items()},
              "per_class": [{"name": n, "precision": float(p), "recall": float(r),
                             "map50": float(a), "map50_95": float(b)} for n, p, r, a, b in rows],
              "speed_ms_on_training_machine": metrics.speed, "best_weights": str(best_path)}
    (save_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info(f"\nBest model: {best_path}\nGửi lại results.csv, results.png và summary.json trong: {save_dir}")


if __name__ == "__main__":
    main()
