"""Model zoo. Every model takes a (B, 1, H, W) float tensor in [0, 1] and returns (B,) logits.

Input normalisation lives inside the model, so training, ONNX export and serving all feed
the same raw [0, 1] grayscale tensor.

* ``simple_cnn``            - small CNN trained from scratch (the original 2020 project).
* ``xrv_densenet121``       - DenseNet-121 pre-trained on chest X-rays (TorchXRayVision,
                              CheXpert weights), i.e. in-domain transfer learning.
* ``rad_dino``              - Microsoft's RAD-DINO ViT-B/14 (MIT licence), pre-trained without labels
                              (DINOv2) on 882k chest X-rays from five datasets.
* any ``timm`` model name   - ImageNet-pre-trained backbone, e.g. ``resnet50.a1_in1k``,
                              ``efficientnet_b0.ra_in1k``, ``convnext_tiny.fb_in22k_ft_in1k``.
"""

from __future__ import annotations

from pathlib import Path

import timm
import torch
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
RAD_DINO_MEAN, RAD_DINO_STD = 0.5307, 0.2583  # its preprocessor_config.json

# Our data sources whose images a backbone's pre-trained weights have seen: testing such a model
# there is not an external test. TorchXRayVision's "chex" weights were trained on the CheXpert
# training set (images and labels), which our CheXpert split is drawn from. RAD-DINO saw CheXpert
# and NIH ChestX-ray14 (the source of RSNA's images) without labels.
# Sources whose images a backbone saw during pre-training (without our labels). RAD-DINO used
# MIMIC-CXR, CheXpert, NIH ChestX-ray14 (RSNA is a subset) and PadChest, among others.
PRETRAINING_SOURCES = {"xrv_densenet121": ("chexpert",), "rad_dino": ("chexpert", "rsna", "padchest")}


class SimpleCNN(nn.Module):
    """Four conv blocks + global pooling, roughly the Keras CNN of the original project."""

    def __init__(self, widths: tuple[int, ...] = (32, 64, 128, 256), dropout: float = 0.3):
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 1
        for w in widths:
            layers += [
                nn.Conv2d(in_ch, w, 3, padding=1, bias=False),
                nn.BatchNorm2d(w),
                nn.ReLU(inplace=True),
                nn.Conv2d(w, w, 3, padding=1, bias=False),
                nn.BatchNorm2d(w),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            in_ch = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_ch, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class XRVDenseNet(nn.Module):
    """TorchXRayVision DenseNet-121 backbone with a new single-logit head."""

    def __init__(self, weights: str | None = "densenet121-res224-chex"):
        super().__init__()
        import torchxrayvision as xrv

        base = xrv.models.DenseNet(weights=weights) if weights else xrv.models.DenseNet()
        self.features = base.features
        self.head = nn.Linear(base.classifier.in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = torch.relu(self.features(x))
        return self.head(torch.flatten(nn.functional.adaptive_avg_pool2d(f, 1), 1))


class _PatchMap(nn.Module):
    """A ViT's patch tokens (after its final LayerNorm) as a (B, C, h, w) map: the Grad-CAM layer."""

    def __init__(self, vit: nn.Module):
        super().__init__()
        self.vit = vit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.vit.forward_features(x)[:, self.vit.num_prefix_tokens :]
        p = self.vit.patch_embed.patch_size[0]
        return tokens.transpose(1, 2).reshape(x.shape[0], -1, x.shape[2] // p, x.shape[3] // p)


class _NormLinearHead(nn.Module):
    """Mean pool -> LayerNorm -> Linear, the same form as ConvNeXt's head (closed-form Grad-CAM)."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.fc = nn.Linear(dim, 1)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.fc(self.norm(f.mean((2, 3))))


class RadDino(nn.Module):
    """RAD-DINO backbone (Perez-Garcia et al., Nature Machine Intelligence 2025) with a new head.

    The head pools the patch tokens (not the CLS token), so the explanation map comes from the same
    features the prediction does. Weights: ``microsoft/rad-dino`` on Hugging Face (346 MB, cached).
    """

    def __init__(self, pretrained: bool = True, img_size: int = 224, drop_path_rate: float = 0.0):
        super().__init__()
        vit = timm.create_model(
            "vit_base_patch14_dinov2", pretrained=False, num_classes=0, img_size=img_size, drop_path_rate=drop_path_rate
        )
        if pretrained:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
            from timm.models.vision_transformer import checkpoint_filter_fn

            state = load_file(hf_hub_download("microsoft/rad-dino", "backbone_compatible.safetensors"))
            missing, unexpected = vit.load_state_dict(checkpoint_filter_fn(state, vit), strict=False)
            if missing or set(unexpected) - {"mask_token"}:
                raise RuntimeError(f"RAD-DINO weights do not fit: missing {missing}, unexpected {unexpected}")
        self.features = _PatchMap(vit)
        self.head = _NormLinearHead(vit.embed_dim)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        self.features.vit.set_grad_checkpointing(enable)


class PneumoniaNet(nn.Module):
    def __init__(self, backbone: nn.Module, input_mode: str):
        super().__init__()
        if input_mode not in {"raw", "imagenet", "xrv", "rad_dino"}:
            raise ValueError(input_mode)
        self.backbone = backbone
        self.input_mode = input_mode
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def normalise(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_mode == "imagenet":
            return (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        if self.input_mode == "xrv":
            return (x * 2.0 - 1.0) * 1024.0  # TorchXRayVision expects [-1024, 1024]
        if self.input_mode == "rad_dino":
            return ((x - RAD_DINO_MEAN) / RAD_DINO_STD).expand(-1, 3, -1, -1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.normalise(x)).squeeze(-1)


def build_model(arch: str, pretrained: bool = True, drop_path_rate: float = 0.0, img_size: int = 224) -> PneumoniaNet:
    if arch == "simple_cnn":
        return PneumoniaNet(SimpleCNN(), "raw")
    if arch == "xrv_densenet121":
        return PneumoniaNet(XRVDenseNet("densenet121-res224-chex" if pretrained else None), "xrv")
    if arch == "rad_dino":
        return PneumoniaNet(RadDino(pretrained, img_size, drop_path_rate), "rad_dino")
    kwargs = {"drop_path_rate": drop_path_rate} if drop_path_rate else {}
    backbone = timm.create_model(arch, pretrained=pretrained, num_classes=1, **kwargs)
    return PneumoniaNet(backbone, "imagenet")


def cam_target_layer(model: PneumoniaNet) -> nn.Module:
    """Last spatial feature map, used by Grad-CAM."""
    b = model.backbone
    if isinstance(b, SimpleCNN | XRVDenseNet | RadDino):
        return b.features
    for attr in ("stages", "layer4", "features", "blocks"):  # convnext / resnet / densenet / effnet
        if hasattr(b, attr):
            layer = getattr(b, attr)
            if attr == "blocks" and hasattr(b, "conv_head"):
                return b.conv_head
            return layer[-1] if isinstance(layer, nn.Sequential) and attr != "features" else layer
    raise ValueError(f"Don't know the Grad-CAM layer for {type(b).__name__}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu")


def load_checkpoint(run_dir: str | Path, device: torch.device | None = None) -> tuple[PneumoniaNet, dict]:
    """Load ``<run_dir>/model.pt`` (a run folder or the released ``models/`` folder)."""
    device = device or get_device()
    ckpt = torch.load(Path(run_dir) / "model.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["arch"], pretrained=False, drop_path_rate=0.0, img_size=cfg.get("img_size", 224))
    model.load_state_dict(ckpt["state_dict"])  # float16-stored weights are cast to float32 here
    return model.to(device).eval(), ckpt
