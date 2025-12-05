import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


class ThumbNet(nn.Module):
    def __init__(self, num_classes):
        super(ThumbNet, self).__init__()
        
        self.backbone = models.resnet18(weights=ResNet18_Weights.DEFAULT)

        # congela os pesos do backbone
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # substitui a camada final para classificação personalizada
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
    
    def forward(self, x):
        return self.backbone(x)
