"""Inference for the released RacketVision MS-TrackNetV3 checkpoint. See NOTICE."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import pickle
import pickletools
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SHA = "00d707b9db7a49561c411e4765956e79bcd7c7e20c7a0a535073440b3e972342"


def _weights(path):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != SHA:
        raise ValueError("Expected the released balltrack_best.pth checksum")
    # In this exact archive the final top-level item is MMEngine's training
    # history. Drop it before loading so no extra pickle globals are needed.
    clean = BytesIO()
    with ZipFile(BytesIO(raw)) as src, ZipFile(clean, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name == "archive/data.pkl":
                end = next(pos for _, key, pos in pickletools.genops(data)
                           if key == "message_hub")
                data = data[:end] + pickle.SETITEMS + pickle.STOP
            dst.writestr(name, data)
    clean.seek(0)
    return torch.load(clean, weights_only=True, map_location="cpu")["state_dict"]


def _block(inputs, outputs, depth):
    layers = nn.Sequential()
    for i in range(1, depth + 1):
        layer = nn.Sequential()
        layer.add_module("conv", nn.Conv2d(inputs, outputs, 3, padding=1, bias=False))
        layer.add_module("bn", nn.BatchNorm2d(outputs))
        layer.add_module("relu", nn.ReLU(inplace=True))
        layers.add_module(f"conv_{i}", layer)
        inputs = outputs
    return layers


class _TrackNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_block_1 = _block(15, 64, 2)
        self.down_block_2 = _block(64, 128, 2)
        self.down_block_3 = _block(128, 256, 3)
        self.bottleneck = _block(256, 512, 3)
        self.up_block_1 = _block(768, 256, 3)
        self.up_block_2 = _block(384, 128, 2)
        self.up_block_3 = _block(192, 64, 2)
        self.predictor = nn.Conv2d(64, 4, 1)

    def forward(self, x):
        a = self.down_block_1(x)
        b = self.down_block_2(F.max_pool2d(a, 2))
        c = self.down_block_3(F.max_pool2d(b, 2))
        x = self.bottleneck(F.max_pool2d(c, 2))
        for block, skip in ((self.up_block_1, c), (self.up_block_2, b), (self.up_block_3, a)):
            x = block(torch.cat((F.interpolate(x, scale_factor=2), skip), dim=1))
        return self.predictor(x)


def _center(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, 0
    # BallMetrics takes the first largest bounding box in OpenCV contour order.
    x, y, w, h = max(map(cv2.boundingRect, contours), key=lambda r: r[2] * r[3])
    return x + w // 2, y + h // 2


class Tracker:
    def __init__(self, path, device="cpu"):
        torch.set_num_threads(1)
        self.device = torch.device(device)
        self.model = _TrackNet()
        self.model.load_state_dict(_weights(path), strict=True)
        self.model.eval().to(self.device)
        self.scale = torch.tensor([255.0], device=self.device)

    @torch.inference_mode()
    def predict(self, x):
        """Return integer (x, y) or (0, 0) for each [median, t-3, t-2, t-1, t] BGR stack."""
        if x.ndim != 5 or x.shape[1:] != (5, 288, 512, 3) or x.dtype not in (np.uint8, np.float32):
            raise ValueError("Expected (B, 5, 288, 512, 3) BGR uint8 or float32 in [0, 255]")
        if not len(x):
            return np.empty((0, 2), np.int32)
        frames = torch.from_numpy(x).to(self.device, torch.float32)
        frames = frames.permute(0, 1, 4, 2, 3).flatten(1, 2) / self.scale
        logits = self.model(frames)[:, -1]
        finite = torch.isfinite(logits).all()
        masks = (logits.sigmoid() > 0.5).byte().cpu().numpy()
        if not finite.item():
            raise ValueError("non-finite heatmap")
        return np.array([_center(mask) for mask in masks], dtype=np.int32)
