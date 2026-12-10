"""Patch feature extraction with a frozen encoder.

Encoders:
- "resnet50_trunc": ImageNet ResNet-50 cut after layer3 + global avg pool
  (1024-d). The classic CLAM baseline; no sign-up needed.
- "uni": UNI pathology foundation model (ViT-L/16, 1024-d), MahmoodLab/UNI.
- "uni2": UNI2-h (ViT-H/14, 1536-d), MahmoodLab/UNI2-h. Stronger successor.
- "hoptimus0": H-optimus-0 (ViT-g/14, 1.1B params, 1536-d), bioptimus/H-optimus-0.
  Needs a GPU with ~6 GB+ free; slowest but among the strongest.
- "random": untrained tiny CNN, for tests only.

The three foundation models are gated: accept each model's terms on its
Hugging Face page and run `huggingface-cli login` once.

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
HOPTIMUS_MEAN = (0.707223, 0.578729, 0.703617)
HOPTIMUS_STD = (0.211883, 0.230117, 0.177517)
ENCODERS = ["resnet50_trunc", "uni", "uni2", "hoptimus0", "random"]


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
    if name == "uni2":
        import timm

        # Architecture kwargs from the UNI2-h model card.
        kwargs = dict(
            img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
            embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
            mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
            reg_tokens=8, dynamic_img_size=True,
        )
        model = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **kwargs)
        return model, 1536, IMAGENET_MEAN, IMAGENET_STD
    if name == "hoptimus0":
        import timm

        model = timm.create_model(
            "hf-hub:bioptimus/H-optimus-0", pretrained=True, init_values=1e-5, dynamic_img_size=False
        )
        # H-optimus-0 was trained with its own normalisation constants.
        return model, 1536, HOPTIMUS_MEAN, HOPTIMUS_STD
    if name == "random":
        torch.manual_seed(0)
        return _TinyRandom(), 64, IMAGENET_MEAN, IMAGENET_STD
    raise ValueError(f"Unknown encoder '{name}'. Options: {ENCODERS}")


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
    stain_norm: bool = False,
    quality_filter: bool = True,
) -> int:
    """Tile one slide, embed every good tissue patch, save to HDF5. Returns #patches.

    stain_norm: Macenko-normalise patches (stain matrix fitted once per slide).
    quality_filter: drop blurry / glass / pen-marked patches.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)
    use_amp = device.type == "cuda"

    with Slide(slide_path) as slide:
        coords, src_size = patch_coords(slide, tile_cfg)
        normalizer = None
        if stain_norm:
            from .stain import MacenkoNormalizer
            from .tiling import tissue_mask

            thumb = slide.thumbnail(tile_cfg.thumb_size)
            normalizer = MacenkoNormalizer().fit(to_array(thumb), tissue_mask(thumb))
        if quality_filter:
            from .quality import patch_ok

        feats, kept = [], []
        it = range(0, len(coords), batch_size)
        if progress:
            from tqdm import tqdm

            it = tqdm(it, desc=Path(slide_path).name, unit="batch", leave=False)
        for start in it:
            batch_imgs, batch_coords = [], []
            for x, y in coords[start : start + batch_size]:
                arr = to_array(slide.read_patch(int(x), int(y), src_size, tile_cfg.patch_size))
                if quality_filter and not patch_ok(arr):
                    continue
                if normalizer is not None:
                    arr = normalizer.transform(arr)
                batch_imgs.append(arr)
                batch_coords.append((x, y))
            if not batch_imgs:
                continue
            kept.extend(batch_coords)
            imgs = np.stack(batch_imgs)
            x = torch.from_numpy(imgs).to(device).permute(0, 3, 1, 2).float().div_(255)
            x = (x - mean_t) / std_t
            with torch.autocast(device_type=device.type, enabled=use_amp):
                f = encoder(x)
            feats.append(f.float().cpu().numpy().astype(np.float16))
        W, H = slide.dimensions
        mpp = slide.mpp

    dim = feats[0].shape[1] if feats else 0
    features = np.concatenate(feats) if feats else np.zeros((0, dim), np.float16)
    coords = np.asarray(kept, dtype=np.int64).reshape(-1, 2)
    tmp = out_path.with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("features", data=features)
        f.create_dataset("coords", data=coords)
        f.attrs.update(
            src_size=src_size, patch_size=tile_cfg.patch_size, mpp=mpp,
            width=W, height=H, encoder=encoder_name, slide=Path(slide_path).name,
            stain_norm=bool(stain_norm), quality_filter=bool(quality_filter),
        )
    tmp.replace(out_path)  # atomic: half-written files never look finished
    return len(coords)


def load_bag(h5_path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    with h5py.File(h5_path, "r") as f:
        return f["features"][:], f["coords"][:], dict(f.attrs)
