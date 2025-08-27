
import os

import torch
import torch.nn as nn
import torchvision.models as models

class EncoderCNN(nn.Module):
    def __init__(self, encoded_image_size=14, feature_dim=256):
        super(EncoderCNN, self).__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        modules = list(resnet.children())[:-2]  # Remove avgpool & fc
        self.resnet = nn.Sequential(*modules)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((encoded_image_size, encoded_image_size))
        self.feature_proj = nn.Conv2d(2048, feature_dim, kernel_size=1)  # Project to feature_dim

    def forward(self, images):
        features = self.resnet(images)  # [batch, 2048, H/32, W/32]
        features = self.adaptive_pool(features)  # [batch, 2048, 14, 14]
        features = self.feature_proj(features)   # [batch, feature_dim, 14, 14]
        features = features.flatten(2).permute(0, 2, 1)  # [batch, num_pixels, feature_dim]
        return features  # num_pixels = 14*14 = 196
