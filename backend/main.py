from fastapi import (
    FastAPI,
    File,
    UploadFile,
    HTTPException
)

from fastapi.middleware.cors import CORSMiddleware

from PIL import Image

import io
import time
import torch
from ultralytics import YOLO

from loader import (
    load_model,
    load_classes,
    device,
)

from preprocess import (
    preprocess_image,
)

from pathlib import Path

# APP
app = FastAPI(
    title="Garbage Classification API",
    version="1.0.0",
)


# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


MODEL_NAME = "ResNet50"

CONFIDENCE_THRESHOLD = 0.60

idx_to_class, class_names = load_classes()

classification_model = load_model(
    MODEL_NAME,
    len(class_names),
)

classification_model.eval()
BASE_DIR = Path(__file__).resolve().parent

ANNOTATION_MODEL_PATH = (
    BASE_DIR.parent
    / "model_training"
    / "saved_metadata"
    / "runs"
    / "detect"
    / "experiment"
    / "weights"
    / "best.pt"
)


print("YOLO model:", ANNOTATION_MODEL_PATH)

if not ANNOTATION_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"YOLO model not found: {ANNOTATION_MODEL_PATH}"
    )

loaded_annotation_model = YOLO(
    str(ANNOTATION_MODEL_PATH)
)

print(
    "YOLO classes:",
    loaded_annotation_model.names
)

print("YOLO model loaded successfully.")


# ROUTES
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
        "classification_model": MODEL_NAME,
        "detection_model": str(
            ANNOTATION_MODEL_PATH
        ),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # 1. READ IMAGE
    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Empty image file"
        )

    try:
        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

    # 2. OBJECT DETECTION - YOLO
    detection_start = time.perf_counter()

    annotation_results = loaded_annotation_model.predict(
        source=image,
        imgsz=640,
        conf=0.5,
        device=device,
        save=False,
        verbose=False
    )

    detection_time = (
        time.perf_counter() - detection_start
    ) * 1000

    result = annotation_results[0]
    detections = []

    best_detection = None

    if result.boxes is not None and len(result.boxes) > 0:

        for box in result.boxes:

            detection_class_id = int(box.cls[0])
            detection_confidence = float(box.conf[0])

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detection_class_name = (
                loaded_annotation_model.names[
                    detection_class_id
                ]
            )

            detections.append({
                "class_id": detection_class_id,
                "class_name": detection_class_name,
                "confidence": detection_confidence,
                "bbox": {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                },
            })

        # Select the detection with highest confidence
        best_detection = max(
            detections,
            key=lambda x: x["confidence"]
        )

    
    # 3. SELECT IMAGE REGION FOR CLASSIFICATION
    if best_detection is not None:

        bbox = best_detection["bbox"]

        x1 = max(0, int(bbox["x1"]))
        y1 = max(0, int(bbox["y1"]))

        x2 = min(image.width, int(bbox["x2"]))
        y2 = min(image.height, int(bbox["y2"]))

        if x2 > x1 and y2 > y1:
            classification_image = image.crop(
                (x1, y1, x2, y2)
            )
        else:
            classification_image = image
    else:
        classification_image = image

    # 4. CLASSIFICATION - RESNET50
    tensor = preprocess_image(classification_image)
    tensor = tensor.to(device)

    classification_start = time.perf_counter()

    with torch.inference_mode():

        output = classification_model(tensor)

        probabilities = torch.softmax(
            output,
            dim=1
        )

    classification_time = (
        time.perf_counter() - classification_start
    ) * 1000

    confidence_tensor, classification_id_tensor = (
        torch.max(probabilities, dim=1)
    )

    classification_id = classification_id_tensor.item()
    classification_confidence = confidence_tensor.item()

    prediction = idx_to_class[classification_id]

    if classification_confidence < CONFIDENCE_THRESHOLD:
        prediction = "unknown"

    # 5. CLASS PROBABILITIES
    class_probabilities = {
        idx_to_class[i]: probabilities[0][i].item()
        for i in range(len(class_names))
    }

    # 6. ASSIGN CLASSIFIER PREDICTION TO YOLO BOX
    if best_detection is not None:

        detections = [{
            "class_id": classification_id,
            "class_name": prediction,
            "confidence": classification_confidence,
            "bbox": best_detection["bbox"],
        }]

    else:
        detections = []

    # 7. RESPONSE
    return {
        "class": prediction,
        "class_id": classification_id,
        "confidence": classification_confidence,
        "inference_time": (
            classification_time + detection_time
        ),
        "classification_time": classification_time,
        "detection_time": detection_time,
        "probabilities": class_probabilities,
        "detections": detections,
    }

