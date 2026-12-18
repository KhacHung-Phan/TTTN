"""Explicit, exportable blocks. No attention plugins or site-packages edits."""

import torch.nn as nn
from ultralytics.nn.modules import C2f, Conv


class UIBLite(nn.Module):
    """A report-inspired inverted bottleneck, NOT the full MobileNetV4 UIB.

    PW 1x1 + BN + SiLU -> DW 3x3 + BN + SiLU -> PW 1x1 + BN.
    expansion=1.0 keeps the hidden width equal to c1. The last projection
    has no activation. An identity residual is used only for matching shapes.
    """

    def __init__(self, c1, c2, expansion=1.0, shortcut=True):
        super().__init__()
        hidden = max(8, int(round(c1 * expansion / 8)) * 8)
        self.expand = Conv(c1, hidden, k=1, s=1)
        self.depthwise = Conv(hidden, hidden, k=3, s=1, g=hidden)
        self.project = Conv(hidden, c2, k=1, s=1, act=False)
        self.add = bool(shortcut and c1 == c2)

    def forward(self, x):
        y = self.project(self.depthwise(self.expand(x)))
        return x + y if self.add else y


class C3k2UIB(C2f):
    """Preserve the C2f-style split/concat shell, change its inner blocks.

    The kit only substitutes C3k2(c3k=False) at YOLO11n layers 13 and 19.
    The YAML `e` sets the shell hidden width; `uib_expansion` is a separate
    ratio inside each UIBLite, fixed to 1.0 in the supplied experiment.
    """

    def __init__(self, c1, c2, n=1, e=0.5, uib_expansion=1.0):
        super().__init__(c1, c2, n=n, shortcut=True, e=e)
        self.m = nn.ModuleList(
            UIBLite(self.c, self.c, expansion=uib_expansion, shortcut=True)
            for _ in range(n)
        )
