"""Backbones and the dual-view head.

`build_backbone` returns a headless feature extractor plus its feature width,
so the same code wraps torchvision and timm models. `MultiViewNet` then runs
one or two views through it and classifies the concatenated features.
"""

from __future__ import annotations

import timm
import torch
from torch import nn
from torchvision import models as tvm

# Models that benefit from channels_last on Ampere.
CONVOLUTIONAL = {"convnext_tiny", "efficientnet", "mobilenet_v3", "resnet50", "deepten"}


def _strip(module: nn.Module, attribute: str) -> int:
    """Replace a classifier with Identity and report its input width."""
    head = module
    *path, last = attribute.split(".")
    for part in path:
        head = head[int(part)] if part.isdigit() else getattr(head, part)
    layer = head[int(last)] if last.isdigit() else getattr(head, last)
    width = layer.in_features
    if last.isdigit():
        head[int(last)] = nn.Identity()
    else:
        setattr(head, last, nn.Identity())
    return width


def build_backbone(name: str) -> tuple[nn.Module, int]:
    """A pretrained, headless backbone and the width of its feature vector."""
    torchvision_zoo = {
        "resnet50": (tvm.resnet50, "fc"),
        "convnext_tiny": (tvm.convnext_tiny, "classifier.2"),
        "efficientnet": (tvm.efficientnet_v2_s, "classifier.1"),
        "mobilenet_v3": (tvm.mobilenet_v3_large, "classifier.3"),
        "swint": (tvm.swin_v2_t, "head"),
    }
    if name in torchvision_zoo:
        factory, attribute = torchvision_zoo[name]
        model = factory(weights="DEFAULT")
        return model, _strip(model, attribute)

    timm_zoo = {
        "deit": "deit_tiny_patch16_224",
        "dino": "vit_small_plus_patch16_dinov3_qkvb.lvd1689m",
    }
    if name in timm_zoo:
        model = timm.create_model(timm_zoo[name], pretrained=True, num_classes=0)
        return model, model.num_features

    raise KeyError(f"unknown model {name!r}; choose from {sorted({*torchvision_zoo, *timm_zoo})}")


class MultiViewNet(nn.Module):
    """Classifies one or two co-located views of the same place.

    The micro view is native resolution (2.37 mm, the ink microstructure); the
    macro view is the same tile band-limited down to give ~9.5 mm of layout
    context. Keeping them in separate streams means neither is resampled to
    accommodate the other -- a single resized crop would trade away exactly the
    2-16 px band the printing process lives in.
    """

    def __init__(
        self,
        name: str,
        num_classes: int,
        num_views: int = 2,
        share: bool = True,
        channels_last: bool = False,
    ):
        super().__init__()
        backbone, width = build_backbone(name)
        self.num_views = num_views
        self.share = share or num_views == 1
        if self.share:
            self.backbones = nn.ModuleList([backbone])
        else:
            extra = [build_backbone(name)[0] for _ in range(num_views - 1)]
            self.backbones = nn.ModuleList([backbone, *extra])
        self.head = nn.Linear(width * num_views, num_classes)

        # Applied here rather than by the caller: the input arrives as a 5-D
        # (batch, view, channel, H, W) tensor, and channels_last needs rank 4.
        self.channels_last = channels_last
        if channels_last:
            self.to(memory_format=torch.channels_last)

    def _encode(self, images: torch.Tensor) -> torch.Tensor:
        if self.channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        return images

    def features(self, views: torch.Tensor) -> torch.Tensor:
        """The concatenated per-view features the head reads, (batch, width * views).

        Exposed separately because the head is a rank-4 projection of this: the
        four logits see four directions of it and nothing else. Anything asking
        whether the remaining dimensions carry information has to start here.
        """
        batch, count = views.shape[:2]
        if self.share:
            # Fold the views into the batch: one backbone pass for all of them.
            flat = self.backbones[0](self._encode(views.flatten(0, 1)))
            return flat.reshape(batch, count * flat.shape[-1])
        return torch.cat(
            [net(self._encode(views[:, i])) for i, net in enumerate(self.backbones)], dim=-1
        )

    def forward(self, views: torch.Tensor) -> torch.Tensor:
        """`views` is (batch, num_views, 3, H, W)."""
        return self.head(self.features(views))

    def head_parameters(self) -> list[nn.Parameter]:
        return list(self.head.parameters())
