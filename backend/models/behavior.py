"""Frozen ImageNet EfficientNet-B0 crop embedder (shared by training and inference).

Crops are expanded by CONTEXT on each side (cows' heads/legs often touch the box
edge), squashed to 224x224 and normalised with ImageNet statistics.
"""
import numpy as np
import torch
import torchvision

from backend import config

CONTEXT = 0.10
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop_boxes(rgb, boxes_xyxy, size=config.BEHAVIOR_IMGSZ):
    """rgb: HxWx3 uint8; boxes: Nx4 pixel xyxy -> N x 3 x size x size float32 tensor-ready array."""
    import cv2
    h, w = rgb.shape[:2]
    out = np.zeros((len(boxes_xyxy), 3, size, size), np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes_xyxy):
        bw, bh = x2 - x1, y2 - y1
        a = int(max(0, x1 - CONTEXT * bw)), int(max(0, y1 - CONTEXT * bh))
        b = int(min(w, x2 + CONTEXT * bw)), int(min(h, y2 + CONTEXT * bh))
        c = rgb[a[1]:max(a[1] + 1, b[1]), a[0]:max(a[0] + 1, b[0])]
        c = cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        out[i] = ((c - _MEAN) / _STD).transpose(2, 0, 1)
    return out


class LabeledClassifier:
    """Fits an sklearn estimator on integer-encoded labels and exposes string labels.

    (MLPClassifier with early_stopping fails on string targets in scikit-learn 1.7.)
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.classes_, yi = np.unique(np.asarray(y), return_inverse=True)
        self.estimator.fit(X, yi)
        return self

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class CropEmbedder:
    def __init__(self, batch_size=32):
        weights = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1
        m = torchvision.models.efficientnet_b0(weights=weights)
        m.classifier = torch.nn.Identity()
        self.model = m.eval().to(memory_format=torch.channels_last)
        self.batch_size = batch_size
        self.name = "torchvision efficientnet_b0 IMAGENET1K_V1 (frozen)"

    @torch.inference_mode()
    def __call__(self, crops):
        out = []
        for i in range(0, len(crops), self.batch_size):
            x = torch.from_numpy(crops[i:i + self.batch_size]).contiguous(memory_format=torch.channels_last)
            out.append(self.model(x).numpy())
        return np.concatenate(out) if out else np.zeros((0, 1280), np.float32)
