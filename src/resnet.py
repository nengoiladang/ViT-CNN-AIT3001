"""CIFAR post-activation ResNet with option-A shortcuts (He et al., 2016).

Written for this project from the architecture in arXiv:1512.03385, section 4.2.
Uses PyTorch layers; no pretrained weights or copied model implementation.
"""
import torch
from torch import nn
from torch.nn import functional as F


class OptionA(nn.Module):
    def forward(self, x):
        x = x[:, :, ::2, ::2]
        channels = x.shape[1]
        return F.pad(x, (0, 0, 0, 0, channels // 2, channels - channels // 2))


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        if (stride, out_channels) not in [(1, in_channels), (2, 2 * in_channels)]:
            raise ValueError('Option A supports identity or stride-2 channel doubling')
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Identity() if stride == 1 else OptionA()

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(y)) + self.shortcut(x))


class CifarResNet(nn.Module):
    def __init__(self, depth=20, width=16, num_classes=10):
        super().__init__()
        if depth < 8 or (depth - 2) % 6 or width < 1 or num_classes < 2:
            raise ValueError('depth must be 6n+2 with n>=1; width>=1; num_classes>=2')
        n = (depth - 2) // 6
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        self.stage1 = nn.Sequential(*[BasicBlock(width, width) for _ in range(n)])
        self.stage2 = nn.Sequential(BasicBlock(width, width * 2, 2), *[BasicBlock(width * 2, width * 2) for _ in range(n - 1)])
        self.stage3 = nn.Sequential(BasicBlock(width * 2, width * 4, 2), *[BasicBlock(width * 4, width * 4) for _ in range(n - 1)])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(width * 4, num_classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(layer, nn.BatchNorm2d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, images):
        x = self.stage3(self.stage2(self.stage1(self.stem(images))))
        return self.classifier(self.pool(x).flatten(1))
