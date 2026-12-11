"""
models.py — Projede kullanılan tüm modeller.

  OwnCNN                       : sıfırdan tasarlanan sade CNN (02 notebook)
  resnet18_regressor           : büyük/klasik standart model (03 notebook)
  mobilenetv3_small_regressor  : verimli standart model (03 notebook)

Tüm modeller aynı girişi alır: (B, 1, S, S), [0,1] aralığında gri görüntü,
ve aynı çıkışı verir: (B, 1) = hücre sayısı / 100.
"""
from collections import OrderedDict

import torch
import torch.nn as nn


# ============================================================== Kendi CNN
class OwnCNN(nn.Module):
    """
    5 × [Conv3x3 → BN → ReLU], ilk 4'ünden sonra MaxPool(2).
    Ardından Global Average Pool ve küçük bir MLP regresyon kafası.

    widths  : her conv bloğunun çıkış kanal sayısı
    dropout : kafadaki dropout oranı
    """

    def __init__(self, widths=(16, 32, 64, 128, 128), hidden=64, dropout=0.2):
        super().__init__()
        layers = OrderedDict()
        c_in = 1
        for i, c_out in enumerate(widths, start=1):
            # bias=False: hemen ardından gelen BN zaten bir öteleme (beta) öğreniyor
            layers[f"conv{i}"] = nn.Conv2d(c_in, c_out, kernel_size=3, stride=1, padding=1, bias=False)
            layers[f"bn{i}"] = nn.BatchNorm2d(c_out)
            layers[f"relu{i}"] = nn.ReLU(inplace=True)
            if i < len(widths):
                layers[f"pool{i}"] = nn.MaxPool2d(kernel_size=2, stride=2)
            c_in = c_out
        self.features = nn.Sequential(layers)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(OrderedDict(
            flatten=nn.Flatten(),
            fc1=nn.Linear(c_in, hidden),
            relu_fc=nn.ReLU(inplace=True),
            dropout=nn.Dropout(dropout),
            fc2=nn.Linear(hidden, 1),
        ))
        self._init_weights()

    def _init_weights(self):
        # Kaiming (He) init: ReLU sonrası aktivasyon varyansını katmanlar boyunca korur
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.gap(self.features(x)))


# ============================================================== Standart modeller
class ImageNetInput(nn.Module):
    """Gri (B,1,H,W) girişi 3 kanala kopyalar ve ImageNet ortalama/std ile normalize eder."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return (x.repeat(1, 3, 1, 1) - self.mean) / self.std


def resnet18_regressor(pretrained: bool = True) -> nn.Module:
    from torchvision.models import resnet18, ResNet18_Weights
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, 1)                     # 512 → 1
    return nn.Sequential(OrderedDict(inp=ImageNetInput(), net=m))


def mobilenetv3_small_regressor(pretrained: bool = True) -> nn.Module:
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)   # 1024 → 1
    return nn.Sequential(OrderedDict(inp=ImageNetInput(), net=m))
