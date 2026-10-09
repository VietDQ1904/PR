import cv2
import time
from loader import load_model, load_classes
from preprocess import preprocess_frame
import torch
import pandas as pd

# Load model
idx_to_class, class_names = load_classes()
model = load_model("ResNet50", 6)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Không thể mở webcam")

INFERENCE_INTERVAL = 1.5
last_inference_time = 0

prediction = ""
confidence = 0.0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    current_time = time.time()

    # Chỉ inference mỗi k giây
    if current_time - last_inference_time >= INFERENCE_INTERVAL:
        last_inference_time = current_time

        image = preprocess_frame(frame)
        image = image.to(next(model.parameters()).device)

        with torch.no_grad():
            output = model(image)

        probabilities = torch.softmax(output, dim=1)

        confidence, class_id = torch.max(probabilities, dim=1)

        confidence = confidence.item()
        class_id = class_id.item()

        prediction = class_names[class_id]

        print(
            f"Prediction: {prediction}, "
            f"Confidence: {confidence:.2%}"
        )

    # Hiển thị frame camera
    cv2.putText(
        frame,
        f"{prediction} ({confidence:.2%})",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Garbage Classification", frame)

    # Q để thoát
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()