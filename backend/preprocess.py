import torch
from PIL import Image
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def preprocess_image(image: Image.Image):

    # Đảm bảo ảnh RGB
    image = image.convert("RGB")

    # PIL -> Tensor
    image = transform(image)

    # [3, 224, 224]
    #        |
    #        v
    # [1, 3, 224, 224]
    image = image.unsqueeze(0)

    return image