const video = document.querySelector("#camera");
const overlay = document.querySelector("#overlay");
const context = overlay.getContext("2d");
const startMessage = document.querySelector("#start-message");
const startButton = document.querySelector("#start-camera");
const statusText = document.querySelector("#status");
const faceCount = document.querySelector("#face-count");
const frameCanvas = document.createElement("canvas");

let stream;
let running = false;
let detecting = false;

function setStatus(message) {
  statusText.textContent = message;
}

function resizeCanvas() {
  overlay.width = overlay.clientWidth;
  overlay.height = overlay.clientHeight;
}

function drawFaces(result) {
  context.clearRect(0, 0, overlay.width, overlay.height);
  const scaleX = overlay.width / result.width;
  const scaleY = overlay.height / result.height;

  context.lineWidth = 3;
  context.strokeStyle = "#55e8c8";
  context.fillStyle = "#55e8c8";
  context.font = "600 16px system-ui";

  for (const face of result.faces) {
    const x = overlay.width - (face.x + face.width) * scaleX;
    const y = face.y * scaleY;
    const width = face.width * scaleX;
    const height = face.height * scaleY;

    context.strokeRect(x, y, width, height);
    context.fillText(`${Math.round(face.confidence * 100)}%`, x, Math.max(18, y - 8));

    context.fillStyle = "#ffb45a";
    for (const landmark of face.landmarks) {
      context.beginPath();
      context.arc(
        overlay.width - landmark.x * scaleX,
        landmark.y * scaleY,
        2.5,
        0,
        Math.PI * 2,
      );
      context.fill();
    }
    context.fillStyle = "#55e8c8";
  }

  faceCount.textContent = `${result.faces.length} face${result.faces.length === 1 ? "" : "s"}`;
}

async function detectFrame() {
  if (!running || detecting || video.readyState < 2) {
    return;
  }

  detecting = true;
  frameCanvas.width = video.videoWidth;
  frameCanvas.height = video.videoHeight;
  const frameContext = frameCanvas.getContext("2d");
  frameContext.drawImage(video, 0, 0);

  try {
    const response = await fetch("/api/detect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: frameCanvas.toDataURL("image/jpeg", 0.82) }),
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "Detection failed");
    }
    drawFaces(result);
    setStatus("Detecting");
  } catch (error) {
    setStatus(error.message);
  } finally {
    detecting = false;
  }
}

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    running = true;
    startMessage.classList.add("hidden");
    resizeCanvas();
    setStatus("Camera ready");
    window.setInterval(detectFrame, 140);
  } catch (error) {
    setStatus(`Camera unavailable: ${error.message}`);
  }
}

startButton.addEventListener("click", startCamera);
window.addEventListener("resize", resizeCanvas);
window.addEventListener("beforeunload", () => {
  running = false;
  stream?.getTracks().forEach((track) => track.stop());
});
