"""A trainer that reconstructs the custom architecture on every build."""

from ultralytics.models.yolo.detect import DetectionTrainer

from .model import NanoDetectionModel


class NanoDetectionTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = NanoDetectionModel(
            cfg=cfg, ch=self.data.get("channels", 3), nc=self.data["nc"], verbose=verbose
        )
        if weights is not None:
            model.load(weights)
        return model
