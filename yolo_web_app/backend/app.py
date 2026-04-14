from flask import Flask, render_template, request, jsonify, send_from_directory
from ultralytics import YOLO
import cv2
import os
import uuid
import base64
import numpy as np

app = Flask(__name__,
            template_folder="../templates",
            static_folder="../static")

UPLOAD_FOLDER = "../uploads"
DATASET_FOLDER = "../dataset"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DATASET_FOLDER, exist_ok=True)

# Load model
model = YOLO(r"../model/best.pt")


@app.route("/")
def home():
    return render_template("index.html")


# ---------------- IMAGE UPLOAD ----------------
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    filename = str(uuid.uuid4()) + ".jpg"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    return run_detection(filepath, filename)


# ---------------- WEBCAM FRAME ----------------
@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    data = request.json["image"]

    # Decode base64 image
    img_data = base64.b64decode(data.split(",")[1])
    np_arr = np.frombuffer(img_data, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    filename = str(uuid.uuid4()) + ".jpg"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    cv2.imwrite(filepath, img)

    return run_detection(filepath, filename)


# ---------------- SAVE DATASET ----------------
@app.route("/save_frame", methods=["POST"])
def save_frame():
    data = request.json["image"]

    img_data = base64.b64decode(data.split(",")[1])
    np_arr = np.frombuffer(img_data, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    filename = "dataset_" + str(uuid.uuid4()) + ".jpg"
    filepath = os.path.join(DATASET_FOLDER, filename)
    cv2.imwrite(filepath, img)

    return jsonify({"message": "Frame saved to dataset"})


# ---------------- DETECTION FUNCTION ----------------
def run_detection(filepath, filename):
    results = model(filepath)

    img = cv2.imread(filepath)
    predictions = []

    if results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.tolist()
        classes = results[0].boxes.cls.tolist()
        scores = results[0].boxes.conf.tolist()

        for box, cls, score in zip(boxes, classes, scores):
            x1, y1, x2, y2 = map(int, box)
            label = model.names[int(cls)]

            color = (0, 0, 255) if label == "person_adv" else (0, 255, 0)

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            text = f"{label} {score:.2f}"
            cv2.putText(img, text, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2)

            predictions.append({
                "class": label,
                "confidence": float(score),
                "bbox": [x1, y1, x2, y2]
            })

    result_filename = "result_" + filename
    result_path = os.path.join(UPLOAD_FOLDER, result_filename)
    cv2.imwrite(result_path, img)

    return jsonify({
        "image": "/uploads/" + result_filename,
        "predictions": predictions,
        "summary": f"{len(predictions)} objects detected"
    })


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory("../uploads", filename)


if __name__ == "__main__":
    app.run(debug=True)