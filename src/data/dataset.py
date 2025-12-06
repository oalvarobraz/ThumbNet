import os
import torch
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import numpy as np


class ThumbnailDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.annotations = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform

        self.class_to_idx = {
            'Gaming': 0,
            'Sports': 1,
            'Music': 2,
            'Science_Tech': 3
        }

        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}


    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        img_path_csv = self.annotations.iloc[idx]['image_path']

        filename = os.path.basename(img_path_csv)
        img_path = os.path.join(self.root_dir, filename)

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            return torch.zeros(3, 224, 224), 0, torch.tensor(0.0)
        
        label_name = self.annotations.iloc[idx]['category_name']
        y_label = torch.tensor(self.class_to_idx[label_name])

        raw_views = self.annotations.iloc[idx]['view_count']
        log_views = np.log10(raw_views + 1)
        y_views = torch.tensor(log_views, dtype=torch.float32)

        if self.transform:
            image = self.transform(image)
        return image, y_label, y_views
