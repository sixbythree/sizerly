let w, h;
let video;
let faceMesh;
let faces = [];
let handPose;
let hands = [];
let overlay;
let easedOffsetX = 0;
let easedOffsetY = 0;
let pixelBuffer;
let pixelScale = 0.5;
let lastPixelScale = pixelScale;
let pixelMode = "Full color"; // default from dropdown
let scanned = false;
let scanCountdown = 3;
let countdownTimer = null;
let countdownActive = false;
let resetHoldStart = null;
let enteredStep3At = null;
let step3ReadyForReset = false;
let gesture6PreviouslyHeld = false;
let canResetScan = false;
let gesture6ReleasedSinceScan = false;

let predictor;
let predicting = false;
let labelFM = "";

let classifier;
let classifying = false;
let labelHP = "";

function preload() {
  faceMesh = ml5.faceMesh({ maxFaces: 2, flipped: false });
  handPose = ml5.handPose();
}

function setup() {
  const wrapper = select("#canvas-wrapper");
  w = wrapper.elt.offsetWidth;
  h = wrapper.elt.offsetHeight;
  createCanvas(w, h).parent("canvas-wrapper");
  video = createCapture(VIDEO);
  video.size(1280, 960);
  video.hide();
  overlay = createGraphics(w, h);
  faceMesh.detectStart(video, gotFaces);
  handPose.detectStart(video, gotHands);

  let optionsFM = { task: "regression", debug: true };
  predictor = ml5.neuralNetwork(optionsFM);
  predictor.load(
    {
      model: "./hs-weights/model (1).json",
      metadata: "./hs-weights/model_meta (1).json",
      weights: "./hs-weights/model.weights (1).bin",
    },
    modelLoaded
  );

  let optionsHP = { task: "classification", debug: true };
  classifier = ml5.neuralNetwork(optionsHP);
  classifier.load(
    {
      model: "./hp-weights/modelHP.json",
      metadata: "./hp-weights/model_metaHP.json",
      weights: "./hp-weights/model.weightsHP.bin",
    },
    modelLoaded
  );

  updatePixelBuffer();
}

function draw() {
  clear();

  if (pixelScale !== lastPixelScale) {
    updatePixelBuffer();
    lastPixelScale = pixelScale;
  }

  drawingContext.imageSmoothingEnabled = false;

  const videoAspect = video.width / video.height;
  const canvasAspect = w / h;
  let baseDrawWidth = videoAspect > canvasAspect ? h * videoAspect : w;
  let baseDrawHeight = videoAspect > canvasAspect ? h : w / videoAspect;
  let drawX = (w - baseDrawWidth) / 2;
  let drawY = (h - baseDrawHeight) / 2;

  let offsetX = 0;
  let offsetY = 0;

  if (faces.length > 0) {
    let box = faces[0].box;
    let faceCenterX = box.xMin + box.width / 2;
    let faceCenterY = box.yMin + box.height / 2;
    let scaleX = baseDrawWidth / video.width;
    let scaleY = baseDrawHeight / video.height;
    offsetX = w / 2 - (faceCenterX * scaleX + drawX);
    offsetY = h / 2 - (faceCenterY * scaleY + drawY);
  }

  let easing = 0.1;
  easedOffsetX =
    abs(offsetX - easedOffsetX) < 1
      ? offsetX
      : easedOffsetX + (offsetX - easedOffsetX) * easing;
  easedOffsetY =
    abs(offsetY - easedOffsetY) < 1
      ? offsetY
      : easedOffsetY + (offsetY - easedOffsetY) * easing;

  let marginX = Math.abs(easedOffsetX);
  let marginY = Math.abs(easedOffsetY);
  let scaleFactorX = (w + 2 * marginX) / baseDrawWidth;
  let scaleFactorY = (h + 2 * marginY) / baseDrawHeight;
  let scaleFactor = constrain(max(scaleFactorX, scaleFactorY), 1.0, 1.3);

  let drawWidth = baseDrawWidth * scaleFactor;
  let drawHeight = baseDrawHeight * scaleFactor;
  let finalX = (w - drawWidth) / 2 + easedOffsetX;
  let finalY = (h - drawHeight) / 2 + easedOffsetY;

  if (pixelBuffer) {
    pixelBuffer.noSmooth();
    pixelBuffer.image(video, 0, 0, pixelBuffer.width, pixelBuffer.height);
    let ctx = pixelBuffer.canvas.getContext("2d");
    let frame = ctx.getImageData(0, 0, pixelBuffer.width, pixelBuffer.height);
    let processed = applyPixelationMode(frame, pixelBuffer.canvas);
    ctx.putImageData(processed, 0, 0);
    drawingContext.imageSmoothingEnabled = false;
    image(pixelBuffer, finalX, finalY, drawWidth, drawHeight);
  }

  createOverlay();
  image(overlay, 0, 0);
  dashedEllipse();
  drawFaceBox(drawWidth, drawHeight, finalX, finalY);

  // Gesture handling
  if (labelHP == "0") {
    pixelScale = constrain(pixelScale - 0.02, 0.05, 1.0);
  } else if (labelHP == "1") {
    pixelMode = "Full-color";
  } else if (labelHP == "2") {
    pixelMode = "2-color";
  } else if (labelHP == "3") {
    pixelMode = "3-color";
  } else if (labelHP == "4") {
    pixelMode = "Multi-color";
  } else if (labelHP == "5") {
    pixelScale = constrain(pixelScale + 0.02, 0.05, 1.0);
  }
}

function updatePixelBuffer() {
  const pw = video.width * pixelScale;
  const ph = video.height * pixelScale;
  pixelBuffer = createGraphics(pw, ph);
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
      else {
        data[i] = skinR;
        data[i + 1] = skinG;
        data[i + 2] = skinB;
      }
    } else if (pixelMode === "Multi-color") {
      const level = (v) => Math.round(v / 64) * 64;
      let newR = level(r),
        newG = level(g),
        newB = level(b);
      const gray = newR === newG && newG === newB;
      if (gray && newR !== 0 && newR !== 255) {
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

function gotFaces(results) {
  faces = results;
  if (!predicting && faces.length > 0) {
    predicting = true;
    predictData();
  }
}

function gotHands(results) {
  hands = results;
  if (!classifying && hands.length > 0) {
    classifying = true;
    classifyData();
  }
}

function classifyData() {
  const hand = hands[0];
  const inputData = flattenDataHP(hand);
  classifier.classify(inputData, gotResultsHP);
}

function flattenDataHP(hand) {
  let inputData = [];
  for (let kp of hand.keypoints) {
    inputData.push(kp.x);
    inputData.push(kp.y);
  }
  return inputData;
}

function gotResultsHP(results) {
  labelHP = results[0].label;
  classifying = false;
}

function predictData() {
  const face = faces[0];
  const inputData = flattenDataNormalized(face);
  predictor.predict(inputData, () => {
    predicting = false;
  });
}

function flattenDataNormalized(face) {
  const templeIndices = [
    21, 54, 139, 71, 68, 156, 70, 284, 251, 368, 301, 298, 383, 300,
  ];
  const box = face.box;
  let inputData = {};
  let i = 0;
  for (let idx of templeIndices) {
    const kp = face.keypoints[idx];
    let xNorm = (kp.x - box.xMin) / box.width;
    let yNorm = (kp.y - box.yMin) / box.height;
    inputData[i++] = xNorm;
    inputData[i++] = yNorm;
  }
  return inputData;
}

function createOverlay() {
  overlay.clear();
  overlay.fill(253, 202, 92);
  overlay.noStroke();
  overlay.rect(0, 0, w, h);
  overlay.erase();
  overlay.ellipse(w / 2, h / 2, w * 0.9, h * 0.7);
  overlay.noErase();
}

function dashedEllipse() {
  drawingContext.setLineDash([10, 10]);
  stroke("white");
  strokeWeight(4);
  noFill();
  ellipse(w / 2, h / 2, w * 0.9, h * 0.7);
  drawingContext.setLineDash([]);
}

function drawFaceBox(drawWidth, drawHeight, finalX, finalY) {
  if (faces.length > 0) {
    let box = faces[0].box;
    let scaleX = drawWidth / video.width;
    let scaleY = drawHeight / video.height;
    let x = finalX + box.xMin * scaleX;
    let y = finalY + box.yMin * scaleY;
    let boxW = box.width * scaleX;
    let boxH = box.height * scaleY;
    noFill();
    stroke(255, 0, 0);
    strokeWeight(2);
    rect(x, y, boxW, boxH);
  }
}

function modelLoaded() {
  console.log("✅ Model loaded");
}
