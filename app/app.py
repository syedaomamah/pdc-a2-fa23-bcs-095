import json
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from flask import Flask, request, jsonify

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "artifacts" / "model.pt"
METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"
SPLIT_PATH = BASE_DIR / "data" / "train.txt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load metrics
with open(METRICS_PATH, "r") as f:
    metrics = json.load(f)

# Get the same alphabetical class order used during training
with open(SPLIT_PATH, "r") as f:
    classes = sorted({
        line.strip().split("/")[0]
        for line in f
        if line.strip()
    })

# Load trained ResNet-50
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


@app.route("/accuracy", methods=["GET"])
def accuracy():
    return jsonify(metrics)


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Image file is required"}), 400

    try:
        image = Image.open(request.files["image"]).convert("RGB")
        image_tensor = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        return jsonify({
            "label": classes[predicted.item()],
            "confidence": round(confidence.item(), 4)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
