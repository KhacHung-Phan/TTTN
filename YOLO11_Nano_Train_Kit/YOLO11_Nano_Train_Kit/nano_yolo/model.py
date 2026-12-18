"""Build the custom YAML safely without changing Ultralytics' parser files."""

from copy import deepcopy
from pathlib import Path

import yaml
from ultralytics.nn.modules import C3k2, SCDown
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import initialize_weights

from . import check_version
from .blocks import C3k2UIB


class NanoDetectionModel(DetectionModel):
    """The complete detector, including neck and the unmodified Detect head.

    SCDown is already understood by the pinned parser. For C3k2UIB we first
    let the stock parser compute width/depth/concat dimensions using a C3k2
    shell, then replace only the specified shells' internal blocks. The saved
    YAML remains the real custom YAML, so rebuilding/resuming preserves the
    changes. This avoids the common error where train() rebuilds stock YOLO.
    """

    def __init__(self, cfg, ch=3, nc=None, verbose=True):
        check_version()
        if isinstance(cfg, dict):
            original = deepcopy(cfg)
        else:
            with Path(cfg).open(encoding="utf-8") as handle:
                original = yaml.safe_load(handle)
            original["yaml_file"] = str(Path(cfg).resolve())
        if original.get("scale") != "n":
            raise ValueError("This initial experiment is defined for YOLO11n (scale: n).")
        if nc is not None:
            original["nc"] = int(nc)
        original["channels"] = ch
        parsed = deepcopy(original)
        targets = []
        for i, layer in enumerate(parsed["backbone"] + parsed["head"]):
            if layer[2] == "C3k2UIB":
                if len(layer[3]) < 2 or layer[3][1] is not False:
                    raise ValueError("C3k2UIB requires c3k=False in this kit.")
                if i not in (13, 19):
                    raise ValueError("Only the tested UIB positions 13 and 19 are supported.")
                targets.append(i)
                layer[2] = "C3k2"
        # DetectionModel computes the stock graph, strides and Detect biases.
        super().__init__(cfg=parsed, ch=ch, nc=nc, verbose=False)
        for index in targets:
            old = self.model[index]
            if not isinstance(old, C3k2):
                raise TypeError(f"Unexpected module at layer {index}: {type(old)}")
            c1 = old.cv1.conv.in_channels
            c2 = old.cv2.conv.out_channels
            new = C3k2UIB(c1, c2, n=len(old.m), e=old.c / c2)
            # Preserve shell names, dimensions and initialization for transfer.
            new.cv1, new.cv2 = old.cv1, old.cv2
            initialize_weights(new)
            for attr in ("i", "f"):
                setattr(new, attr, getattr(old, attr))
            new.type = "nano_yolo.blocks.C3k2UIB"
            new.np = sum(p.numel() for p in new.parameters())
            self.model[index] = new
        self.yaml = original
        self.nano_changes = {
            "uib_layers": targets,
            "scdown_layers": [i for i, m in enumerate(self.model) if isinstance(m, SCDown)],
        }
        if verbose:
            print("Actual custom graph:", self.nano_changes)
            self.info()


def wrap_for_yolo(model):
    """Create a YOLO frontend around an already built custom detector."""
    from ultralytics import YOLO

    yolo = YOLO("yolo11n.yaml", task="detect")
    yolo.model = model
    yolo.overrides["task"] = "detect"
    return yolo
