"""Flask web app for browser webcam face detection."""

from __future__ import annotations

import base64
import binascii
import threading

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

from face_detect import (
    create_detector,
    detect_faces,
    ensure_model,
)


MAX_IMAGE_BYTES = 5 * 1024 * 1024
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

detector = create_detector(
    ensure_model(),
    input_size=(320, 320),
    score_threshold=0.7,
    nms_threshold=0.3,
    top_k=5000,
)
detector_lock = threading.Lock()


def decode_image(encoded_image: str) -> np.ndarray:
    if not isinstance(encoded_image, str):
        raise ValueError("image must be a base64 string")
    if encoded_image.startswith("data:image/"):
        _, encoded_image = encoded_image.split(",", 1)

    try:
        image_bytes = base64.b64decode(encoded_image, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("image is not valid base64") from error

    if not image_bytes:
        raise ValueError("image is empty")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("image exceeds the 5 MB limit")

    frame = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if frame is None:
        raise ValueError("image could not be decoded")
    return frame


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/api/detect")
def api_detect():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "image" not in payload:
        return jsonify({"error": "JSON payload must contain an image"}), 400

    try:
        frame = decode_image(payload["image"])
        with detector_lock:
            detections = detect_faces(detector, frame)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    return jsonify(
        {
            "width": frame.shape[1],
            "height": frame.shape[0],
            "faces": [
                {
                    "x": detection.x,
                    "y": detection.y,
                    "width": detection.width,
                    "height": detection.height,
                    "confidence": detection.confidence,
                    "landmarks": [
                        {"x": x, "y": y} for x, y in detection.landmarks
                    ],
                }
                for detection in detections
            ],
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
