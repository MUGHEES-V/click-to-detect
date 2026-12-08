"""The two frozen feature models. torch is imported only when one of them is built.

dino        DINOv2 ViT-S/14 (Oquab et al.), Apache-2.0, last-layer patch tokens, 384 channels, one cell per 14 pixels.
shuffle-s2  torchvision ShuffleNetV2 x0.5 with ImageNet weights, output of stage 2, 48 channels, one cell per 8 pixels.
shuffle-s3  the same network, output of stage 3, 96 channels, one cell per 16 pixels.

Weights are downloaded once by torch hub and torchvision into TORCH_HOME. Nothing is trained or fine-tuned.
"""
from __future__ import annotations

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)

NAMES = ("dino", "shuffle-s2", "shuffle-s3")


def _tensor(bgr: np.ndarray):
    import torch
    rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
    x = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]


class DinoBackbone:
    key = "dino"
    stride = 14
    max_cells = 6000  # attention grows with the square of this
    tile = 700        # 50 patches
    margin = 84       # 6 patches

    def __init__(self, threads: int = 8):
        import torch
        torch.set_num_threads(threads)
        try:
            self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True, verbose=False)
        except Exception:
            # Second try from the copy of the repository that torch hub keeps on disk.
            hub = torch.hub.get_dir() + "/facebookresearch_dinov2_main"
            self.model = torch.hub.load(hub, "dinov2_vits14", source="local", verbose=False)
        self.model.eval()

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        import torch
        with torch.inference_mode():
            out = self.model.forward_features(_tensor(bgr))["x_norm_patchtokens"][0]
        rows, cols = bgr.shape[0] // self.stride, bgr.shape[1] // self.stride
        return out.reshape(rows, cols, -1).numpy()


class ShuffleBackbone:
    max_cells = 40000
    tile = 1024
    margin = 64

    def __init__(self, stage: int = 2, threads: int = 8):
        import torch
        from torchvision.models import ShuffleNet_V2_X0_5_Weights, shufflenet_v2_x0_5
        torch.set_num_threads(threads)
        assert stage in (2, 3)
        self.stage = stage
        self.key = f"shuffle-s{stage}"
        self.stride = 8 if stage == 2 else 16
        self.model = shufflenet_v2_x0_5(weights=ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1).eval()

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        import torch
        m = self.model
        with torch.inference_mode():
            x = m.maxpool(m.conv1(_tensor(bgr)))
            x = m.stage2(x)
            if self.stage == 3:
                x = m.stage3(x)
        return x[0].permute(1, 2, 0).numpy()


def build(name: str, threads: int = 8):
    if name == "dino":
        return DinoBackbone(threads)
    if name in ("shuffle-s2", "shuffle-s3"):
        return ShuffleBackbone(int(name[-1]), threads)
    raise ValueError(f"unknown engine {name!r}; choose from {', '.join(NAMES)}")
