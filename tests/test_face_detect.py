import cv2
import numpy as np
import pytest

import app
import face_detect


def test_parse_source_handles_camera_and_path():
    assert face_detect.parse_source("0") == 0
    assert face_detect.parse_source("-1") == -1
    assert face_detect.parse_source("recording.mp4") == "recording.mp4"


def test_face_detection_from_yunet_row():
    row = np.array(
        [10, 20, 100, 120, 30, 40, 70, 45, 50, 70, 35, 90, 65, 95, 0.97]
    )
    detection = face_detect.FaceDetection.from_row(row)

    assert detection.box() == (10, 20, 100, 120)
    assert detection.confidence == pytest.approx(0.97)
    assert detection.landmarks == (
        (30.0, 40.0),
        (70.0, 45.0),
        (50.0, 70.0),
        (35.0, 90.0),
        (65.0, 95.0),
    )


def test_face_detection_rejects_short_row():
    with pytest.raises(ValueError, match="15 values"):
        face_detect.FaceDetection.from_row(np.zeros(14))


def test_parser_rejects_invalid_confidence():
    parser = face_detect.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--confidence", "1.5"])


def test_parser_accepts_video_size():
    parser = face_detect.build_parser()
    args = parser.parse_args(["--input-size", "640x480"])
    assert args.input_size == (640, 480)


def test_yunet_detects_demo_face():
    frame = cv2.imread("demop.png")
    assert frame is not None
    detector = face_detect.create_detector(
        face_detect.ensure_model(), (320, 320), 0.7, 0.3, 5000
    )

    detections = face_detect.detect_faces(detector, frame)

    assert len(detections) == 1
    assert detections[0].confidence >= 0.7
    assert len(detections[0].landmarks) == 5


def test_web_health():
    client = app.app.test_client()
    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_web_detect_demo_face():
    import base64

    client = app.app.test_client()
    with open("demop.png", "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("ascii")

    response = client.post("/api/detect", json={"image": encoded})

    assert response.status_code == 200
    result = response.get_json()
    assert len(result["faces"]) == 1
    assert result["faces"][0]["confidence"] >= 0.7


def test_web_detect_rejects_invalid_image():
    client = app.app.test_client()
    response = client.post("/api/detect", json={"image": "not-base64"})

    assert response.status_code == 400
    assert "error" in response.get_json()
