"""Patch feature extraction with a frozen encoder.

Encoders:
- "resnet50_trunc": ImageNet ResNet-50 cut after layer3 + global avg pool
  (1024-d). The classic CLAM baseline; no sign-up needed.
- "uni": UNI pathology foundation model (ViT-L/16, 1024-d) from Hugging Face
  (MahmoodLab/UNI). Much better features, but you must accept its terms on
  Hugging Face and run `huggingface-cli login` first.
- "random": untrained tiny CNN, for tests only.

Output per slide: an HDF5 file with
  features [N, D] float16, coords [N, 2] int64 (level-0 xy),
  attrs: src_size, patch_size, mpp, width, height, encoder.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn

from .slide import Slide, to_array
from .tiling import TileConfig, patch_coords

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _ResNetTrunc(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        import torchvision

        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        r = torchvision.models.resnet50(weights=weights)
        self.body = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return self.pool(self.body(x)).flatten(1)


class _TinyRandom(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 7, stride=4), nn.ReLU(), nn.Conv2d(16, dim, 5, stride=4),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )

    def forward(self, x):
        return self.net(x)


def build_encoder(name: str) -> tuple[nn.Module, int, tuple, tuple]:
    """Return (model, feature_dim, mean, std)."""
    if name == "resnet50_trunc":
        return _ResNetTrunc(pretrained=True), 1024, IMAGENET_MEAN, IMAGENET_STD
    if name == "uni":
        import timm

        model = timm.create_model(
            "hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True
        )
        return model, 1024, IMAGENET_MEAN, IMAGENET_STD
    if name == "random":
        torch.manual_seed(0)
        return _TinyRandom(), 64, IMAGENET_MEAN, IMAGENET_STD
    raise ValueError(f"Unknown encoder '{name}'. Use resnet50_trunc, uni or random.")


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def extract_slide(
    slide_path: str | Path,
    out_path: str | Path,
    encoder: nn.Module,
    encoder_name: str,
    mean: tuple,
    std: tuple,
    tile_cfg: TileConfig,
    device: torch.device,
    batch_size: int = 64,
    progress: bool = True,
) -> int:
    """Tile one slide, embed every tissue patch, save to HDF5. Returns #patches."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)
    use_amp = device.type == "cuda"

    with Slide(slide_path) as slide:
        coords, src_size = patch_coords(slide, tile_cfg)
        feats = []
        it = range(0, len(coords), batch_size)
        if progress:
            from tqdm import tqdm

            it = tqdm(it, desc=Path(slide_path).name, unit="batch", leave=False)
        for start in it:
            batch = coords[start : start + batch_size]
            imgs = np.stack(
                [to_array(slide.read_patch(int(x), int(y), src_size, tile_cfg.patch_size)) for x, y in batch]
            )
            x = torch.from_numpy(imgs).to(device).permute(0, 3, 1, 2).float().div_(255)
            x = (x - mean_t) / std_t
            with torch.autocast(device_type="cuda", enabled=use_amp):
                f = encoder(x)
            feats.append(f.float().cpu().numpy().astype(np.float16))
        W, H = slide.dimensions
        mpp = slide.mpp

    dim = feats[0].shape[1] if feats else 0
    features = np.concatenate(feats) if feats else np.zeros((0, dim), np.float16)
    tmp = out_path.with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("features", data=features)
        f.create_dataset("coords", data=coords)
        f.attrs.update(
            src_size=src_size, patch_size=tile_cfg.patch_size, mpp=mpp,
            width=W, height=H, encoder=encoder_name, slide=Path(slide_path).name,
        )
    tmp.replace(out_path)  # atomic: half-written files never look finished
    return len(coords)


def load_bag(h5_path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    with h5py.File(h5_path, "r") as f:
        return f["features"][:], f["coords"][:], dict(f.attrs)
