import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


class ThumbNetMultiTask(nn.Module):
    def __init__(self, num_classes):
        super(ThumbNetMultiTask, self).__init__()
        
        self.backbone = models.resnet18(weights=ResNet18_Weights.DEFAULT)

        self.features = nn.Sequential(*list(self.backbone.children())[:-1])

        # congela os pesos do backbone
        for param in self.features.parameters():
            param.requires_grad = False


        # CABEÇA 1: Classificação (Gaming, Sports...)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

        # CABEÇA 2: Regressão (Predição de Views)
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1)
        )
    
    def forward(self, x):
        embeddings = self.features(x)
        
        class_out = self.classifier(embeddings)
        views_out = self.regressor(embeddings)
        
        return class_out, views_out
