from fastapi import (
    FastAPI,
    File,
    UploadFile
)

from fastapi.middleware.cors import (
    CORSMiddleware
)

from PIL import Image

import io
import torch

from loader import (
    load_model,
    load_classes,
    device
)

from preprocess import (
    preprocess_image
)

app = FastAPI(
    title="Garbage Classification API",
    version="1.0.0"
)


# CORS
app.add_middleware(
    CORSMiddleware,

    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],

    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Load model

MODEL_NAME = "ResNet50"
NUM_CLASSES = 6

idx_to_class, class_names = load_classes()
model = load_model(
    MODEL_NAME,
    len(class_names)
)

# Routes
@app.get("/")
def root():
    return {
        "message": "Garbage Classification API"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(device),
        "model": MODEL_NAME
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):

    # Đọc ảnh từ frontend
    image_bytes = await file.read()

    # JPEG bytes -> PIL Image
    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    # Preprocessing
    tensor = preprocess_image(
        image
    )

    tensor = tensor.to(device)

    # Model inference
    with torch.no_grad():

        output = model(tensor)

        probabilities = torch.softmax(
            output,
            dim=1
        )

        confidence, class_id = torch.max(
            probabilities,
            dim=1
        )

    # Tensor -> Python
    class_id = class_id.item()
    confidence = confidence.item()
    prediction = idx_to_class[class_id]

    # Trả JSON cho React
    return {
        "class": prediction,
        "class_id": class_id,
        "confidence": confidence
    }
