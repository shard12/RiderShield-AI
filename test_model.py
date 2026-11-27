
from ultralytics import YOLO
import os

MODEL_PATH = "models/best.pt"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

print("Loading YOLO helmet detection model...")

model = YOLO(MODEL_PATH)

print("\nModel loaded successfully!")
print("Model classes:", model.names)
print("Number of classes:", len(model.names))

print("\nYOLO model is ready!")
