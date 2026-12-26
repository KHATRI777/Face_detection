"""High-precision real-time face detection powered by OpenCV YuNet."""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import numpy as np


MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
BUNDLED_MODEL = Path(__file__).resolve().parent / "models" / MODEL_FILENAME
CACHE_MODEL = Path.home() / ".cache" / "face_detection" / MODEL_FILENAME


@dataclass(frozen=True)
class FaceDetection:
    x: float
    y: float
    width: float
    height: float
    landmarks: tuple[tuple[float, float], ...]
    confidence: float

    @classmethod
    def from_row(cls, row: np.ndarray) -> "FaceDetection":
        if row.shape[0] < 15:
            raise ValueError("YuNet detection rows must contain at least 15 values")

        landmarks = tuple(
            (float(row[index]), float(row[index + 1])) for index in range(4, 14, 2)
        )
        return cls(
            x=float(row[0]),
            y=float(row[1]),
            width=float(row[2]),
            height=float(row[3]),
            landmarks=landmarks,
            confidence=float(row[14]),
        )

    def box(self) -> tuple[int, int, int, int]:
        return (
            round(self.x),
            round(self.y),
            round(self.width),
            round(self.height),
        )


def parse_source(value: str) -> int | str:
    try:
        return int(value)
    except ValueError:
        return value


def bounded_float(minimum: float, maximum: float):
    def converter(value: str) -> float:
        number = float(value)
        if not minimum <= number <= maximum:
            raise argparse.ArgumentTypeError(
                f"expected a value from {minimum} to {maximum}, got {value}"
            )
        return number

    return converter


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_size(value: str) -> tuple[int, int]:
    parts = value.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("expected WIDTHxHEIGHT, for example 320x320")
    width, height = (int(part) for part in parts)
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("width and height must be positive")
    return width, height


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"YuNet model not found: {path}")
    actual = sha256(path)
    if actual != MODEL_SHA256:
        raise RuntimeError(
            f"YuNet model checksum mismatch for {path}: "
            f"expected {MODEL_SHA256}, got {actual}"
        )


def download_model(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with urlopen(MODEL_URL, timeout=30) as response:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=destination.parent, delete=False
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    temporary_file.write(chunk)
        verify_model(temporary_path)
        temporary_path.replace(destination)
        return destination
    except (OSError, URLError) as error:
        raise RuntimeError(f"Could not download YuNet model from {MODEL_URL}") from error
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def ensure_model(model_path: Path | None = None) -> Path:
    if model_path is not None:
        verify_model(model_path)
        return model_path

    if BUNDLED_MODEL.is_file():
        verify_model(BUNDLED_MODEL)
        return BUNDLED_MODEL

    if CACHE_MODEL.is_file():
        try:
            verify_model(CACHE_MODEL)
            return CACHE_MODEL
        except RuntimeError:
            CACHE_MODEL.unlink()

    return download_model(CACHE_MODEL)


def create_detector(
    model_path: Path,
    input_size: tuple[int, int],
    score_threshold: float,
    nms_threshold: float,
    top_k: int,
) -> cv2.FaceDetectorYN:
    detector = cv2.FaceDetectorYN.create(
        str(model_path),
        "",
        input_size,
        score_threshold,
        nms_threshold,
        top_k,
        cv2.dnn.DNN_BACKEND_OPENCV,
        cv2.dnn.DNN_TARGET_CPU,
    )
    detector.setInputSize(input_size)
    return detector


def detect_faces(
    detector: cv2.FaceDetectorYN, frame: np.ndarray
) -> list[FaceDetection]:
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, rows = detector.detect(frame)
    if rows is None:
        return []
    return [FaceDetection.from_row(row) for row in rows]


def draw_detections(
    frame: np.ndarray,
    detections: Sequence[FaceDetection],
    *,
    show_landmarks: bool,
) -> np.ndarray:
    output = frame.copy()
    for detection in detections:
        x, y, width, height = detection.box()
        cv2.rectangle(
            output,
            (x, y),
            (x + width, y + height),
            (0, 255, 180),
            2,
            cv2.LINE_AA,
        )
        label = f"{detection.confidence:.0%}"
        cv2.putText(
            output,
            label,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 180),
            2,
            cv2.LINE_AA,
        )
        if show_landmarks:
            for landmark_x, landmark_y in detection.landmarks:
                cv2.circle(
                    output,
                    (round(landmark_x), round(landmark_y)),
                    2,
                    (255, 120, 0),
                    -1,
                    cv2.LINE_AA,
                )
    return output


def open_capture(source: int | str) -> cv2.VideoCapture:
    backend = cv2.CAP_ANY
    if isinstance(source, int) and source >= 0 and sys.platform == "darwin":
        backend = cv2.CAP_AVFOUNDATION
    capture = cv2.VideoCapture(source, backend)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open video source: {source}")
    return capture


def create_writer(
    output_path: Path, frame_width: int, frame_height: int, fps: float
) -> cv2.VideoWriter:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_width, frame_height),
    )
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Could not create video output: {output_path}")
    return writer


def run(args: argparse.Namespace) -> int:
    model_path = ensure_model(args.model)
    detector = create_detector(
        model_path,
        args.input_size,
        args.confidence,
        args.nms,
        args.top_k,
    )
    capture = open_capture(args.source)
    writer: cv2.VideoWriter | None = None
    previous_time = time.perf_counter()
    frame_count = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)

            detections = detect_faces(detector, frame)
            output = draw_detections(
                frame, detections, show_landmarks=args.landmarks
            )

            frame_count += 1
            if args.show_fps:
                now = time.perf_counter()
                fps = 1.0 / max(now - previous_time, 1e-6)
                previous_time = now
                cv2.putText(
                    output,
                    f"FPS {fps:.1f}",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            if writer is None and args.output is not None:
                writer = create_writer(
                    args.output,
                    output.shape[1],
                    output.shape[0],
                    capture.get(cv2.CAP_PROP_FPS) or 30.0,
                )
            if writer is not None:
                writer.write(output)

            if not args.no_display:
                cv2.imshow("Face Detection - YuNet", output)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

        if args.output is not None and frame_count == 0:
            raise RuntimeError("No frames were read from the video source")
        return 0
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect faces in a webcam or video with OpenCV YuNet."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="camera index or video/image path (default: 0)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="path to a YuNet ONNX model; uses the bundled model when available",
    )
    parser.add_argument(
        "--input-size",
        type=parse_size,
        default=(320, 320),
        metavar="WIDTHxHEIGHT",
        help="detector input size (default: 320x320)",
    )
    parser.add_argument(
        "--confidence",
        type=bounded_float(0.0, 1.0),
        default=0.7,
        help="minimum face confidence (default: 0.7)",
    )
    parser.add_argument(
        "--nms",
        type=bounded_float(0.0, 1.0),
        default=0.3,
        help="non-max suppression threshold (default: 0.3)",
    )
    parser.add_argument(
        "--top-k",
        type=positive_int,
        default=5000,
        help="maximum detections retained before NMS (default: 5000)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="write annotated video to this MP4 file",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="process without opening a preview window",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="do not horizontally flip camera frames",
    )
    parser.add_argument(
        "--no-landmarks",
        action="store_true",
        help="hide facial landmarks",
    )
    parser.add_argument(
        "--show-fps",
        action="store_true",
        help="display the processing frame rate",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.source = parse_source(args.source)
    args.mirror = not args.no_mirror
    args.landmarks = not args.no_landmarks
    try:
        return run(args)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
