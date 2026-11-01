import torch, json
from torchvision import models
import torch.nn as nn
from ultralytics import YOLO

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
        f"../model_training/trained_models/classification/best_{model_name}.pt"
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
        "../model_training/saved_metadata/class_to_idx.json",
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

def load_annotation_model(model_name):
    model_path = f"../model_training/train_annotation/{model_name}.pt"
    model = YOLO(model_path)


