
const MODEL_URL = "model/facial-detection2.onnx";
const INPUT_SIZE = 640;
const NUM_BOXES = 8400;
const SAMMY = 1; // class 0 = Other, class 1 = Prosper

const fileInput = document.getElementById("file-input");
const statusBox = document.getElementById("status");
const confidenceInput = document.getElementById("confidence");
const confidenceValue = document.getElementById("confidence-value");
const bestOnly = document.getElementById("best-only");
const resultBox = document.getElementById("result");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const cameraBtn = document.getElementById("camera-btn");
const cameraPanel = document.getElementById("camera-panel");
const video = document.getElementById("video");
const captureBtn = document.getElementById("capture-btn");
const cameraClose = document.getElementById("camera-close");

let session = null;
let cameraStream = null;
let lastRun = null;

// ---- Pure functions start ----

function iou(a, b) {
  const iw = Math.max(
    0,
    Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1)
  );

  const ih = Math.max(
    0,
    Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1)
  );

  const inter = iw * ih;

  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);

  return inter / (areaA + areaB - inter + 1e-9);
}

// Model output: 6 rows x 8400 columns
// Rows 0-3 = box centre x, centre y, width, height
// Rows 4-5 = scores for Other and Prosper

function decode(output, threshold) {
  const n = NUM_BOXES;
  const candidates = [];

  for (let i = 0; i < n; i++) {
    const s0 = output[4 * n + i];
    const s1 = output[5 * n + i];

    const score = Math.max(s0, s1);

    if (score < threshold) continue;

    const cx = output[i];
    const cy = output[n + i];
    const w = output[2 * n + i];
    const h = output[3 * n + i];

    candidates.push({
      x1: cx - w / 2,
      y1: cy - h / 2,
      x2: cx + w / 2,
      y2: cy + h / 2,
      score,
      cls: s1 > s0 ? 1 : 0,
    });
  }

  // Remove overlapping duplicate boxes

  candidates.sort((a, b) => b.score - a.score);

  const kept = [];

  for (const c of candidates) {
    if (kept.every((k) => iou(k, c) < 0.5)) {
      kept.push(c);
    }
  }

  return kept;
}

// Convert model coordinates back to original photo coordinates

function toImageSpace(box, scale, dx, dy, width, height) {
  return {
    x1: Math.max(0, (box.x1 - dx) / scale),
    y1: Math.max(0, (box.y1 - dy) / scale),
    x2: Math.min(width, (box.x2 - dx) / scale),
    y2: Math.min(height, (box.y2 - dy) / scale),
    score: box.score,
    cls: box.cls,
  };
}

// ---- Pure functions end ----

function setStatus(message) {
  statusBox.textContent = message;
}

// Load the ONNX model

async function loadModel() {
  try {
    ort.env.wasm.numThreads = 1;

    session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["wasm"],
    });

    setStatus("Model ready. Choose a photo or use your camera.");

    fileInput.disabled = false;
    cameraBtn.disabled = false;

  } catch (error) {
    setStatus("Could not load the model. Check the model path and refresh the page.");

    console.error("Model loading error:", error);
  }
}

// Resize photo into 640 x 640 with grey padding

function preprocess(img) {
  const scale = Math.min(
    INPUT_SIZE / img.naturalWidth,
    INPUT_SIZE / img.naturalHeight
  );

  const nw = Math.round(img.naturalWidth * scale);
  const nh = Math.round(img.naturalHeight * scale);

  const dx = Math.floor((INPUT_SIZE - nw) / 2);
  const dy = Math.floor((INPUT_SIZE - nh) / 2);

  const work = document.createElement("canvas");

  work.width = INPUT_SIZE;
  work.height = INPUT_SIZE;

  const wctx = work.getContext("2d");

  wctx.fillStyle = "rgb(114,114,114)";
  wctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);

  wctx.drawImage(img, dx, dy, nw, nh);

  const pixels = wctx.getImageData(
    0,
    0,
    INPUT_SIZE,
    INPUT_SIZE
  ).data;

  const size = INPUT_SIZE * INPUT_SIZE;
  const data = new Float32Array(3 * size);

  for (let i = 0; i < size; i++) {
    data[i] = pixels[i * 4] / 255;
    data[size + i] = pixels[i * 4 + 1] / 255;
    data[2 * size + i] = pixels[i * 4 + 2] / 255;
  }

  return {
    tensor: new ort.Tensor(
      "float32",
      data,
      [1, 3, INPUT_SIZE, INPUT_SIZE]
    ),
    scale,
    dx,
    dy,
  };
}

// Render detection results

function render() {
  if (!lastRun) return;

  const { output, scale, dx, dy, img } = lastRun;

  const width = img.naturalWidth;
  const height = img.naturalHeight;

  canvas.width = width;
  canvas.height = height;

  ctx.drawImage(img, 0, 0, width, height);

  const threshold = Number(confidenceInput.value) / 100;

  let boxes = decode(output, threshold)
    .filter((b) => b.cls === SAMMY)
    .map((b) =>
      toImageSpace(b, scale, dx, dy, width, height)
    );

  if (bestOnly.checked && boxes.length > 1) {
    boxes = [boxes[0]];
  }

  const longSide = Math.max(width, height);

  const lineWidth = Math.max(3, Math.round(longSide / 250));
  const fontSize = Math.max(16, Math.round(longSide / 40));

  ctx.lineWidth = lineWidth;
  ctx.font = `bold ${fontSize}px Arial`;
  ctx.textBaseline = "bottom";

  boxes.forEach((b) => {
    ctx.strokeStyle = "#38BDF8";

    ctx.strokeRect(
      b.x1,
      b.y1,
      b.x2 - b.x1,
      b.y2 - b.y1
    );

    const label = `Prosper ${Math.round(b.score * 100)}%`;
    const textWidth = ctx.measureText(label).width;

    const labelY =
      b.y1 - lineWidth > fontSize + 4
        ? b.y1
        : b.y1 + fontSize + 6;

    ctx.fillStyle = "#A78BFA";

    ctx.fillRect(
      b.x1 - lineWidth / 2,
      labelY - fontSize - 4,
      textWidth + 12,
      fontSize + 6
    );

    ctx.fillStyle = "#10172A";
    ctx.fillText(label, b.x1 + 4, labelY);
  });

  canvas.classList.remove("hidden");
  resultBox.classList.remove("hidden");

  if (boxes.length === 0) {
    resultBox.textContent =
      "Prosper's face was not found at this confidence level.";

  } else if (boxes.length === 1) {
    resultBox.textContent =
      `Prosper's face found (confidence ${Math.round(boxes[0].score * 100)}%).`;

  } else {
    resultBox.textContent =
      `${boxes.length} faces marked as Prosper. Raise the confidence or tick "best match only" to narrow it down.`;
  }
}

// Run detection on an image

async function detect(img) {
  if (!session) {
    setStatus("The model is not ready yet.");
    return;
  }

  setStatus("Detecting Prosper's face...");

  fileInput.disabled = true;
  cameraBtn.disabled = true;

  try {
    const { tensor, scale, dx, dy } = preprocess(img);

    const results = await session.run({
      images: tensor,
    });

    const output = results[session.outputNames[0]].data;

    lastRun = {
      output,
      scale,
      dx,
      dy,
      img,
    };

    render();

    setStatus("Detection complete. Choose another photo to try again.");

  } catch (error) {
    setStatus("Something went wrong while detecting. Please try another photo.");

    console.error("Detection error:", error);

  } finally {
    fileInput.disabled = false;
    cameraBtn.disabled = false;
  }
}

// Handle uploaded photos

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];

  if (!file) return;

  const url = URL.createObjectURL(file);

  fileInput.value = "";

  const img = new Image();

  img.onload = () => {
    URL.revokeObjectURL(url);
    detect(img);
  };

  img.onerror = () => {
    URL.revokeObjectURL(url);
    setStatus("That file could not be opened as an image.");
  };

  img.src = url;
});

// Start camera

async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus("Camera access is not supported by this browser.");
    return;
  }

  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
      },
      audio: false,
    });

    video.srcObject = cameraStream;

    cameraPanel.classList.remove("hidden");

    setStatus("Camera ready. Position your face and take a photo.");

  } catch (error) {
    console.error("Camera error:", error);

    setStatus(
      "Unable to access the camera. Check your camera permissions and try again."
    );
  }
}

// Stop camera

function stopCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach((track) => track.stop());
    cameraStream = null;
  }

  video.srcObject = null;
  cameraPanel.classList.add("hidden");
}

// Open camera

cameraBtn.addEventListener("click", startCamera);

// Close camera

cameraClose.addEventListener("click", () => {
  stopCamera();

  setStatus("Camera closed. Choose a photo or use the camera again.");
});

// Capture photo from camera

captureBtn.addEventListener("click", () => {
  if (!video.videoWidth || !video.videoHeight) {
    setStatus("Camera is not ready. Please wait a moment.");
    return;
  }

  const capturedCanvas = document.createElement("canvas");

  capturedCanvas.width = video.videoWidth;
  capturedCanvas.height = video.videoHeight;

  const capturedContext = capturedCanvas.getContext("2d");

  capturedContext.drawImage(
    video,
    0,
    0,
    capturedCanvas.width,
    capturedCanvas.height
  );

  const img = new Image();

  img.onload = () => {
    stopCamera();
    detect(img);
  };

  img.onerror = () => {
    setStatus("Could not process the captured photo.");
    stopCamera();
  };

  img.src = capturedCanvas.toDataURL("image/jpeg", 0.95);
});

// Update confidence value

confidenceInput.addEventListener("input", () => {
  confidenceValue.textContent = confidenceInput.value + "%";
  render();
});

// Show best match only

bestOnly.addEventListener("change", render);

// Stop camera when leaving page

window.addEventListener("pagehide", stopCamera);

// Initial setup

fileInput.disabled = true;
cameraBtn.disabled = true;

loadModel();
