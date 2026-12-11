let video;
let faceMesh;
let faces = [];
let pixelScale = 0.8;
let pixelMode = "3-color";
const webcam = document.getElementById("webcam");
const livePixelCam = document.getElementById("livePixelCam");
const canvas = document.getElementById("snapshot");

function preload() {
  // Load the faceMesh model from ml5.js
  faceMesh = ml5.faceMesh({ maxFaces: 2, flipped: false });
}

window.addEventListener("DOMContentLoaded", () => {
  // Set initial visibility
  document.getElementById("step1").classList.remove("hidden");
  document.getElementById("step2").classList.add("hidden");
  document.getElementById("step3").classList.add("hidden");
});

navigator.mediaDevices.getUserMedia({ video: true }).then((stream) => {
  webcam.srcObject = stream;
  renderPixelatedLiveView();
});

function showSection(id) {
  document.getElementById("step1").classList.add("hidden");
  document.getElementById("step2").classList.add("hidden");
  document.getElementById("step3").classList.add("hidden");
  document.getElementById(id).classList.remove("hidden");
}

function startScan() {
  showSection("step2");
  setTimeout(() => {
    // captureSnapshot();
    showSection("step3");
    triggerConfetti();
  }, 3000);
}

function resetScan() {
  showSection("step1");
}

function triggerConfetti() {
  const confetti = document.getElementById("confetti");
  confetti.style.display = "block";
  for (let i = 0; i < 50; i++) {
    const dot = document.createElement("div");
    dot.className = "dot";
    dot.style.left = Math.random() * 100 + "%";
    dot.style.top = Math.random() * 100 + "%";
    dot.style.setProperty("--x", `${(Math.random() - 0.5) * 200}px`);
    dot.style.setProperty("--y", `${(Math.random() - 0.5) * 200}px`);
    confetti.appendChild(dot);
    setTimeout(() => dot.remove(), 1000);
  }
}

function applyPixelationMode(imageData, tempCanvas) {
  const data = imageData.data;
  const cx = Math.floor(tempCanvas.width / 2);
  const cy = Math.floor(tempCanvas.height / 2);
  const idx = (cy * tempCanvas.width + cx) * 4;
  const skinR = data[idx],
    skinG = data[idx + 1],
    skinB = data[idx + 2];

  for (let i = 0; i < data.length; i += 4) {
    const r = data[i],
      g = data[i + 1],
      b = data[i + 2];
    const avg = (r + g + b) / 3;
    if (pixelMode === "2-color") {
      const bw = avg < 128 ? 0 : 255;
      data[i] = data[i + 1] = data[i + 2] = bw;
    } else if (pixelMode === "3-color") {
      if (avg < 85) data[i] = data[i + 1] = data[i + 2] = 0;
      else if (avg > 170) data[i] = data[i + 1] = data[i + 2] = 255;
      else (data[i] = skinR), (data[i + 1] = skinG), (data[i + 2] = skinB);
    } else if (pixelMode === "16-color") {
      const level = (v) => Math.round(v / 64) * 64;
      let newR = level(r),
        newG = level(g),
        newB = level(b);
      const gray = newR === newG && newG === newB;
      if (gray && newR !== 0 && newR !== 255) {
        // newR = 253;
        // newG = 202;
        // newB = 92;
        newR = 255;
        newG = 65;
        newB = 0;
      }
      data[i] = newR;
      data[i + 1] = newG;
      data[i + 2] = newB;
    }
  }
  return imageData;
}

function renderPixelatedLiveView() {
  const ctx = livePixelCam.getContext("2d");
  function draw() {
    if (webcam.readyState === webcam.HAVE_ENOUGH_DATA) {
      const width = webcam.videoWidth,
        height = webcam.videoHeight;
      livePixelCam.width = width;
      livePixelCam.height = height;
      const tempCanvas = document.createElement("canvas");
      tempCanvas.width = width * pixelScale;
      tempCanvas.height = height * pixelScale;
      const tempCtx = tempCanvas.getContext("2d");
      tempCtx.drawImage(webcam, 0, 0, tempCanvas.width, tempCanvas.height);
      const img = tempCtx.getImageData(
        0,
        0,
        tempCanvas.width,
        tempCanvas.height
      );
      const processed = applyPixelationMode(img, tempCanvas);
      tempCtx.putImageData(processed, 0, 0);

      ctx.save();
      ctx.clearRect(0, 0, width, height);
      ctx.beginPath();
      ctx.ellipse(
        width / 2,
        height / 2,
        width * 0.25,
        height * 0.4,
        0,
        0,
        2 * Math.PI
      );
      ctx.clip();
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(
        tempCanvas,
        0,
        0,
        tempCanvas.width,
        tempCanvas.height,
        0,
        0,
        width,
        height
      );
      ctx.restore();
    }
    requestAnimationFrame(draw);
  }

  recta

  draw();
}

function captureSnapshot() {
  const ctx = canvas.getContext("2d");
  canvas.width = webcam.videoWidth;
  canvas.height = webcam.videoHeight;
  const tempCanvas = document.createElement("canvas");
  const tempCtx = tempCanvas.getContext("2d");
  tempCanvas.width = canvas.width * pixelScale;
  tempCanvas.height = canvas.height * pixelScale;
  tempCtx.drawImage(webcam, 0, 0, tempCanvas.width, tempCanvas.height);
  const imageData = tempCtx.getImageData(
    0,
    0,
    tempCanvas.width,
    tempCanvas.height
  );
  const processed = applyPixelationMode(imageData, tempCanvas);
  tempCtx.putImageData(processed, 0, 0);
  ctx.save();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.beginPath();
  ctx.ellipse(
    canvas.width / 2,
    canvas.height / 2,
    canvas.width * 0.25,
    canvas.height * 0.4,
    0,
    0,
    2 * Math.PI
  );
  ctx.clip();
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(
    tempCanvas,
    0,
    0,
    tempCanvas.width,
    tempCanvas.height,
    0,
    0,
    canvas.width,
    canvas.height
  );
  ctx.restore();
}
