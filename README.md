# Face Detection with OpenCV YuNet

A fast, accurate, real-time face detector for webcams and videos. It uses
OpenCV's YuNet 2023 model, which offers substantially better accuracy and
precision than the older Haar cascade approach.

## Highlights

- High-precision face detection with configurable confidence thresholds
- Five facial landmarks for each detected face
- Webcam, video-file, and image-path input
- Annotated MP4 output
- Optional FPS display and landmark rendering
- Automatic model download with SHA-256 verification
- Cross-platform OpenCV camera support
- Tested on Python 3.10-3.13

## Install

```bash
git clone https://github.com/KHATRI777/Face_detection.git
cd Face_detection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Run

Use your default camera:

```bash
python face_detect.py
```

Process a video without opening a preview window:

```bash
python face_detect.py --source recording.mp4 --no-display --output annotated.mp4
```

Use a stricter threshold for fewer false positives:

```bash
python face_detect.py --confidence 0.95
```

Press `Esc` to stop preview mode.

## Browser webcam app

Run the browser app locally:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000`, allow camera access, and press **Start camera**.
The browser sends JPEG frames to the server for detection; frames are not stored.

## Deploy to Render

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/KHATRI777/Face_detection)

The repository includes [`render.yaml`](render.yaml), which creates a free
web service using Gunicorn. Render will ask you to authorize the GitHub
repository and then build and start the app. Once deployment finishes, open
the generated `https://...onrender.com` URL and allow camera access.

The camera requires HTTPS, which Render provides automatically.

## Options

```text
--source SOURCE          Camera index or video path (default: 0)
--model PATH             Path to a YuNet ONNX model
--input-size WIDTHxHEIGHT
                         Detector input size (default: 320x320)
--confidence FLOAT       Minimum confidence from 0 to 1 (default: 0.7)
--nms FLOAT              Non-max suppression threshold (default: 0.3)
--top-k INTEGER          Maximum detections before NMS (default: 5000)
--output PATH            Write annotated MP4 video
--no-display             Process without a preview window
--no-mirror              Do not flip camera frames
--no-landmarks           Hide facial landmarks
--show-fps               Display processing frame rate
```

The YuNet model is bundled in `models/`. If the bundled file is missing, the
application downloads the official OpenCV Zoo model to the user cache and
verifies its SHA-256 checksum before loading it.

The bundled YuNet model is released under the MIT License; see
[`models/LICENSE`](models/LICENSE). YuNet was developed by Shiqi Yu and
contributors.

## Development

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```
