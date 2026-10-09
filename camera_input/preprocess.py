import torch
import json, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

from torchvision import transforms, models
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import torch.nn as nn
from pathlib import Path
import cv2

class GarbageDataset(Dataset):

    def __init__(self, dataframe, transform=None, class_to_idx=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
        self.class_to_idx = class_to_idx

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image = Image.open(row["path"]).convert("RGB")

        label = self.class_to_idx[row["class"]]

        if self.transform:
            image = self.transform(image)

        return image, label

BATCH_SIZE = 32

def preprocess_image(image: pd.DataFrame, idx):
    image_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    image_dataset = GarbageDataset(
        image,
        transform=image_transform,
        class_to_idx=idx
    )

    image_loader = DataLoader(
        image_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    ) 


    return image_loader


def preprocess_frame(frame):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # OpenCV: BGR -> RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # numpy -> PIL
    image = Image.fromarray(frame_rgb)

    # preprocessing
    image = transform(image)

    # [3, 224, 224] -> [1, 3, 224, 224]
    image = image.unsqueeze(0)

    return image