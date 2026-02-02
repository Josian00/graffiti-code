import torch
import torch.nn as nn
import torch.nn.functional as F

class EncodingLayer(nn.Module):
    def __init__(self, in_channels, num_codewords=32):
        super().__init__()
        self.num_codewords = num_codewords
        self.codewords = nn.Parameter(torch.randn(num_codewords, in_channels))
        self.scale = nn.Parameter(torch.randn(num_codewords))

    def forward(self, x):
        # x: (B, C, H, W) → (B, H*W, C)
        B, C, H, W = x.shape
        x = x.view(B, C, -1).transpose(1, 2)  # (B, N, C)
        
        # Compute assignment weights
        # (B, N, C) - (1, K, C) → (B, N, K)
        residuals = x.unsqueeze(2) - self.codewords  # (B, N, K, C)
        scaled_l2 = self.scale.exp().unsqueeze(0).unsqueeze(0) * (residuals ** 2).sum(dim=3)
        assignment_weights = F.softmax(-scaled_l2, dim=2)

        # Aggregate residuals
        encoded = (assignment_weights.unsqueeze(3) * residuals).sum(dim=1)  # (B, K, C)
        encoded = encoded.view(B, -1)  # (B, K*C)
        return encoded

from torchvision.models import resnet18, resnet50

class DeepTEN(nn.Module):
    def __init__(self, num_classes=23, backbone='resnet50', num_codewords=32):
        super().__init__()
        base = resnet50(pretrained=True)
        
        out_channels = 2048 if backbone == 'resnet50' else 512
        # Extract layers up to conv5_x
        self.backbone = nn.Sequential(
            base.conv1, base.bn1, base.relu,
            base.maxpool,
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4  # Output: (B, 2048, H/32, W/32)
        )
        
        self.encoding = EncodingLayer(in_channels=out_channels, num_codewords=num_codewords)
        self.bn = nn.BatchNorm1d(num_codewords * out_channels)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(num_codewords * out_channels, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        encoded = self.encoding(features)
        encoded = self.bn(encoded)
        encoded = self.dropout(encoded)
        out = self.fc(encoded)
        return out
