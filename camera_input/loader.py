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

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

def create_model(model_name, num_classes):

    if model_name == "ResNet18":

        model = models.resnet18(
            weights=None
        )

        model.fc = nn.Linear(
            model.fc.in_features,
            num_classes
        )

    elif model_name == "ResNet50":

        model = models.resnet50(
            weights=None
        )

        model.fc = nn.Linear(
            model.fc.in_features,
            num_classes
        )

    elif model_name == "DenseNet121":

        model = models.densenet121(
            weights=None
        )

        model.classifier = nn.Linear(
            model.classifier.in_features,
            num_classes
        )

    elif model_name == "EfficientNet-B0":

        model = models.efficientnet_b0(
            weights=None
        )

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            num_classes
        )

    elif model_name == "MobileNetV3-Large":

        model = models.mobilenet_v3_large(
            weights=None
        )

        model.classifier[3] = nn.Linear(
            model.classifier[3].in_features,
            num_classes
        )

    else:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    return model.to(device)


def load_model(model_name, num_classes):

    model = create_model(model_name, num_classes)
    model_path = (
        f"model_training/train/best_{model_name}.pth"
    )

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device
        )
    )

    model.eval()
    return model

def load_classes():
    with open(
        "model_training/train/class_to_idx.json",
        "r",
        encoding="utf-8"
    ) as f:
        class_to_idx = json.load(f)

    idx_to_class = {
        idx: cls
        for cls, idx in class_to_idx.items()
    }

    class_names = [
        idx_to_class[i]
        for i in range(len(idx_to_class))
    ]

    return idx_to_class, class_names