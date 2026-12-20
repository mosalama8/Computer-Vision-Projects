"""Models. Every model has the same shape:  input adapter -> backbone -> head.

  small_cnn        : a small CNN trained from scratch (the 'no transfer learning' reference)
  resnet18         : ImageNet-pretrained ResNet-18
  mobilenet_v3_small : ImageNet-pretrained MobileNetV3-Small

Modes for the pretrained models:
  frozen   : backbone frozen (kept in eval mode so BatchNorm statistics do not drift), only the new head is trained
  finetune : everything trained, backbone with a 10x smaller learning rate
  scratch  : same architecture, random initialisation (does ImageNet pre-training help at all?)

Inputs are (N, 1, 32, 32) float tensors: light background = 1.0, dark ink = 0.0."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PretrainedAdapter(nn.Module):
    """1 x 32 x 32 glyph -> 3 x S x S ImageNet-normalised image."""

    def __init__(self, size: int = 64):
        super().__init__()
        self.size = size
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return (x.repeat(1, 3, 1, 1) - self.mean) / self.std


class CenterAdapter(nn.Module):
    def forward(self, x):
        return (x - 0.5) / 0.5


class Net(nn.Module):
    def __init__(self, adapter: nn.Module, backbone: nn.Module, head: nn.Module, freeze_backbone: bool = False):
        super().__init__()
        self.adapter, self.backbone, self.head = adapter, backbone, head
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()          # keep BatchNorm running statistics fixed
        return self

    def forward(self, x):
        return self.head(self.backbone(self.adapter(x)))


def _small_cnn(num_classes: int) -> Net:
    def block(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                             nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                             nn.MaxPool2d(2), nn.Dropout(0.1))
    backbone = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), nn.Flatten())     # 128 x 4 x 4 = 2048
    head = nn.Sequential(nn.Linear(2048, 256), nn.ReLU(inplace=True), nn.Dropout(0.4), nn.Linear(256, num_classes))
    return Net(CenterAdapter(), backbone, head, False)


def build_model(name: str, num_classes: int, mode: str = "finetune", pretrained: bool = True) -> Net:
    """pretrained is ignored (treated as False) when mode == 'scratch' or name == 'small_cnn'."""
    if name == "small_cnn":
        return _small_cnn(num_classes)
    from torchvision import models
    use_weights = pretrained and mode != "scratch"
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if use_weights else None)
        backbone, dim = nn.Sequential(*list(m.children())[:-1], nn.Flatten()), 512
    elif name == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if use_weights else None)
        backbone, dim = nn.Sequential(m.features, m.avgpool, nn.Flatten()), 576
    else:
        raise ValueError(f"unknown model '{name}'")
    head = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim, num_classes))
    return Net(PretrainedAdapter(64), backbone, head, freeze_backbone=(mode == "frozen"))


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
