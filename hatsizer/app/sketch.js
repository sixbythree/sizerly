// HatSizer, as shown in the portfolio (/mocks/roles → HatSizer → Try it out).
// Copied from ~/GitHub/nyu/semester 2/mlcc/hatsizer/scrap.js, the version in the demo video, with nine fixes:
//   1. Hand points are scaled to the 640×480 feed the gesture model was trained on (the app runs
//      the camera at 1280×960, so every point came in twice too big and gestures misfired).
//   2. A gesture stops when the hand leaves the frame (it used to keep going, e.g. kept pixelating).
//   3. The Multi-color option's value matches what the code checks for, and the mode starts as the menu shows.
//   4. If the camera doesn't start, the box says so instead of staying empty.
//   5. Face tracking runs continuously again (see gotResultsFM below).
//   6. The colour modes cover the whole picture on Retina screens (the pixel buffer is kept at density 1).
//   7. A fist or open hand really changes the pixel size (the buffer is rebuilt when pixelScale changes, as in sketch.js).
//   8. (Dec 2026) A real size: the iris works as a ruler (sizer.js), calibrated with tape measurements in dash.html.
//      Replaces the old regression model's guess and the ~55 cm placeholder.
//   9. Runs on WebGL instead of WebGPU.
//  10. (Dec 2026) Opened as app/?wait, it loads its models but leaves the camera off until the page
//      that embeds it sends {hatsizer: "start"}. The portfolio preloads it this way while its video
//      plays, so "Try it" starts at once, and nobody gets a camera prompt they didn't ask for.
//  11. (Dec 2026) An opening covers the first choppy seconds while the camera and trackers warm up:
//      the HatSizer by sizerly logo, then the gestures list, large, for at least 3 seconds. Once the
//      camera has played a second and face tracking has run smoothly, the list slides into the top
//      left corner (where it stays) and the app shows. The list stays hidden until then.
//  12. (Dec 2026) A thumbs up, held for THUMBS_HOLD ms, takes the scan. The gesture model has no
//      thumbs up, so it's found from the hand's points (thumb up, other fingers curled) and wins over
//      the model while held. The gestures are listed in the page's top left corner; I and the Gestures
//      button show or hide that list instead of opening the full-page guide. Embedded (?wait), the
//      portfolio shows a copy in its own corner, kept in step by {hatsizer: "hold" | "legend"} messages.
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
// const SCAN_COOLDOWN_MS = 3000; // 3 seconds cooldown
let enteredStep3At = null;
let step3ReadyForReset = false;
let gesture6PreviouslyHeld = false;
let canResetScan = false;
let gesture6ReleasedSinceScan = false;

let predictor;
let predicting = false;
let labelFM = "";

// Neural network classifier
let classifier;
let classifying = false;
let labelHP = "";

// fix 10: ?wait holds the camera until the embedding page asks. The message can arrive before the
// models finish loading, so it's remembered here and acted on in setup()
const waitForStart = new URLSearchParams(location.search).has("wait");
if (waitForStart) document.documentElement.classList.add("embedded"); // fix 12: the portfolio shows the gestures list
let startAsked = false;
window.addEventListener("message", (e) => {
  if (e.source !== window.parent || e.data?.hatsizer !== "start" || startAsked) return;
  startAsked = true;
  if (overlay) startCamera(); // setup() has run: start now
});

function preload() {
  // fix 9: WebGL, not WebGPU (on WebGPU Chrome can fail to read camera frames, and ml5's neural network
  // doesn't support it, as the class examples note)
  ml5.setBackend("webgl");
  // Load the faceMesh model from ml5.js
  // fix 8: refineLandmarks adds the irises (points 468–477), which sizer.js uses as a ruler
  faceMesh = ml5.faceMesh({ maxFaces: 2, flipped: false, refineLandmarks: true });
  handPose = ml5.handPose();
}

function setup() {
  const wrapper = select("#canvas-wrapper"); // p5 DOM selection
  w = wrapper.elt.offsetWidth;
  h = wrapper.elt.offsetHeight;
  createCanvas(w, h).parent("canvas-wrapper");
  // fix 3: start in the mode the menu shows
  pixelMode = document.getElementById("modeSelect").value;

  // Wait a moment to ensure video is ready

  // Load regression model
  let optionsFM = {
    task: "regression",
    debug: true,
  };

  let optionsHP = {
    task: "classification",
    debug: true,
  };

  predictor = ml5.neuralNetwork(optionsFM);

  const modelDetailsFM = {
    model: "./hs-weights/model (1).json",
    metadata: "./hs-weights/model_meta (1).json",
    weights: "./hs-weights/model.weights (1).bin",
  };

  predictor.load(modelDetailsFM, modelLoaded);

  classifier = ml5.neuralNetwork(optionsHP);
  const modelDetailsHP = {
    model: "./hp-weights/modelHP.json",
    metadata: "./hp-weights/model_metaHP.json",
    weights: "./hp-weights/model.weightsHP.bin",
  };
  classifier.load(modelDetailsHP, modelLoaded);

  overlay = createGraphics(w, h);
  if (!waitForStart || startAsked) startCamera();
  if (waitForStart) window.parent.postMessage({ hatsizer: "ready" }, "*"); // models loaded, camera still off
}

// The camera and the two trackers on it (fix 10: separate from setup, so ?wait can hold it back)
function startCamera() {
  if (video) return;
  fitCanvas();
  video = createCapture(VIDEO);
  video.size(1280, 960);
  video.hide();
  // fix 4: say so if the camera never starts
  setTimeout(() => {
    if (video.elt.readyState < 2) document.getElementById("nocam").classList.remove("hidden");
  }, 6000);
  video.elt.addEventListener("playing", () => document.getElementById("nocam").classList.add("hidden"));
  faceMesh.detectStart(video, gotFaces);
  handPose.detectStart(video, gotHands);
  setTimeout(updatePixelBuffer, 500);
  playIntro();
}

// fix 10: a preloaded app can load while hidden, when the camera box measures 0×0; measure it again
// once it's shown (when the camera starts, and on any frame while it's still 0)
function fitCanvas() {
  const el = document.getElementById("canvas-wrapper");
  if (!el.offsetWidth || (el.offsetWidth === w && el.offsetHeight === h)) return;
  w = el.offsetWidth; h = el.offsetHeight;
  resizeCanvas(w, h);
  overlay = createGraphics(w, h);
}

// fix 12: thumbs up to scan
const THUMBS_HOLD = 800; // ms
let thumbsSince = 0, thumbsFired = false, lastHold = 0;
function isThumbsUp(k) {
  if (!k || k.length < 21) return false;
  const d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const size = d(k[0], k[9]); // wrist to middle knuckle
  if (!size) return false;
  // The thumb points up: its tip well above its base, more up than sideways
  const up = k[2].y - k[4].y, side = Math.abs(k[4].x - k[2].x);
  if (up < 0.6 * size || side > up) return false;
  // ...and it's the top of the hand
  for (const i of [5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20]) if (k[i].y < k[4].y + 0.15 * size) return false;
  // The other four fingers are curled: each tip folded back near its knuckle
  return [[8, 5], [12, 9], [16, 13], [20, 17]].every(([t, m]) => d(k[t], k[m]) < 0.6 * size);
}
function checkThumbsUp() {
  const now = millis();
  if (hands.length && isThumbsUp(hands[0].keypoints)) thumbsSince ||= now;
  else { thumbsSince = 0; thumbsFired = false; }
  const hold = thumbsSince ? Math.min(1, (now - thumbsSince) / THUMBS_HOLD) : 0;
  document.getElementById("legend")?.style.setProperty("--hold", hold);
  if (waitForStart && hold !== lastHold) window.parent.postMessage({ hatsizer: "hold", value: hold }, "*");
  lastHold = hold;
  const onStep1 = !document.getElementById("step1").classList.contains("hidden");
  if (hold >= 1 && !thumbsFired && onStep1) {
    thumbsFired = true; // once per thumbs up: lower it and raise it again for another scan
    startScan();
    captureSnapshot();
  }
}

// fix 11: the opening. Times in ms
const INTRO_LOGO = 1800;  // the logo animation
const INTRO_GUIDE = 3000; // the gestures guide, at least this long
const INTRO_MAX = 15000;  // fade out by now whatever happens (the no-camera message is behind it)
let faceRuns = 0, playingAt = 0;
function playIntro() {
  const intro = document.getElementById("intro");
  // The guide is the corner list itself, shown large; when the app is ready it shrinks into the corner
  const guide = document.getElementById("legend").cloneNode(true);
  guide.id = "legend-intro";
  guide.classList.remove("hidden");
  intro.querySelector(".guide").append(guide);
  document.documentElement.classList.add("intro"); // keeps the real corner list hidden until then
  // Centred on the camera box, not the window: the portfolio shows a cropped square around it
  const r = document.getElementById("canvas-wrapper").getBoundingClientRect();
  intro.style.setProperty("--cy", r.top + r.height / 2 + "px");
  intro.classList.remove("hidden");
  video.elt.addEventListener("playing", () => { playingAt = millis(); faceRuns = 0; }, { once: true });
  const t0 = millis();
  setTimeout(() => intro.classList.add("guiding"), INTRO_LOGO);
  const check = () => {
    const now = millis();
    const smooth = playingAt && now - playingAt > 1000 && faceRuns >= 15;
    if ((now - t0 >= INTRO_LOGO + INTRO_GUIDE && smooth) || now - t0 >= INTRO_MAX) endIntro(intro, guide);
    else setTimeout(check, 200);
  };
  check();
}
// The list slides from the middle to the top left corner while the yellow behind it fades away.
// Embedded, the corner is in the portfolio's page, outside this frame: it gets the list's place
// ({hatsizer: "intro-end", rect}) and slides its own copy from there, and this one steps aside
function endIntro(intro, guide) {
  const from = guide.getBoundingClientRect();
  const done = () => {
    document.documentElement.classList.remove("intro");
    setTimeout(() => intro.remove(), 50);
  };
  intro.classList.add("leaving");
  if (waitForStart) {
    // The portfolio answers {hatsizer: "key-took"} in the same frame it shows its copy here, and only
    // then does this one go, so the list never blinks. No answer (no room for it there): it fades out
    const { left, top, width, height } = from;
    const took = (e) => {
      if (e.data?.hatsizer !== "key-took") return;
      removeEventListener("message", took);
      guide.style.visibility = "hidden";
    };
    addEventListener("message", took);
    window.parent.postMessage({ hatsizer: "intro-end", rect: { left, top, width, height } }, "*");
    setTimeout(() => { if (guide.style.visibility !== "hidden") { guide.style.transition = "opacity 0.4s ease"; guide.style.opacity = "0"; } }, 200);
    return setTimeout(() => { removeEventListener("message", took); done(); }, 700);
  }
  const to = document.getElementById("legend").getBoundingClientRect();
  guide.style.transformOrigin = "0 0";
  guide.style.transition = "transform 0.7s cubic-bezier(.4,0,.2,1)";
  guide.style.transform = `translate(${to.left - from.left}px, ${to.top - from.top}px) scale(${to.width / from.width})`;
  setTimeout(done, 720);
}

function draw() {
  clear();
  if (!w) fitCanvas();
  if (!video || !pixelBuffer || !pixelBuffer.width || !w) return; // fix 10: nothing to draw until the camera starts
  const step3Visible = !document
    .getElementById("step3")
    .classList.contains("hidden");
  const step1Visible = !document
    .getElementById("step1")
    .classList.contains("hidden");

  drawingContext.imageSmoothingEnabled = false;

  const videoAspect = video.width / video.height;
  const canvasAspect = w / h;

  let baseDrawWidth, baseDrawHeight;
  if (videoAspect > canvasAspect) {
    baseDrawHeight = h;
    baseDrawWidth = h * videoAspect;
  } else {
    baseDrawWidth = w;
    baseDrawHeight = w / videoAspect;
  }

  let drawX = (w - baseDrawWidth) / 2;
  let drawY = (h - baseDrawHeight) / 2;

  // --- Face-centering offset ---
  let offsetX = 0;
  let offsetY = 0;

  if (faces.length > 0) {
    let box = faces[0].box;
    let faceCenterX = box.xMin + box.width / 2;
    let faceCenterY = box.yMin + box.height / 2;

    let scaleX = baseDrawWidth / video.width;
    let scaleY = baseDrawHeight / video.height;

    let faceCanvasX = faceCenterX * scaleX;
    let faceCanvasY = faceCenterY * scaleY;

    offsetX = w / 2 - (faceCanvasX + drawX);
    offsetY = h / 2 - (faceCanvasY + drawY);
  }

  // Easing
  let easing = 0.1;
  easedOffsetX =
    abs(offsetX - easedOffsetX) < 1
      ? offsetX
      : easedOffsetX + (offsetX - easedOffsetX) * easing;
  easedOffsetY =
    abs(offsetY - easedOffsetY) < 1
      ? offsetY
      : easedOffsetY + (offsetY - easedOffsetY) * easing;

  // Avoid clipping by scaling
  let marginX = Math.abs(easedOffsetX);
  let marginY = Math.abs(easedOffsetY);

  let scaleFactorX = (w + 2 * marginX) / baseDrawWidth;
  let scaleFactorY = (h + 2 * marginY) / baseDrawHeight;
  let scaleFactor = constrain(max(scaleFactorX, scaleFactorY), 1.0, 1.3);

  let drawWidth = baseDrawWidth * scaleFactor;
  let drawHeight = baseDrawHeight * scaleFactor;
  let finalX = (w - drawWidth) / 2 + easedOffsetX;
  let finalY = (h - drawHeight) / 2 + easedOffsetY;

  // fix 7 (from sketch.js): rebuild the buffer when a fist or open hand changes pixelScale
  if (pixelBuffer && Math.abs(pixelScale - lastPixelScale) > 0.001) {
    updatePixelBuffer();
    lastPixelScale = pixelScale;
  }

  // --- Pixelate into buffer ---
  if (pixelBuffer) {
    pixelBuffer.image(video, 0, 0, pixelBuffer.width, pixelBuffer.height);
    let ctx = pixelBuffer.canvas.getContext("2d");
    let frame = ctx.getImageData(0, 0, pixelBuffer.width, pixelBuffer.height);
    let processed = applyPixelationMode(frame, pixelBuffer.canvas);
    ctx.putImageData(processed, 0, 0);

    // Draw it scaled up
    drawingContext.imageSmoothingEnabled = false;
    image(pixelBuffer, finalX, finalY, drawWidth, drawHeight);
  }

  // --- Overlay mask ---
  createOverlay();
  image(overlay, 0, 0);

  // --- Ellipse outline ---
  dashedEllipse();

  // --- Optional face box ---
  drawFaceBox(drawWidth, drawHeight, finalX, finalY);

  if (labelHP == "0") {
    pixelScale = constrain(pixelScale - 0.02, 0.05, 1.0); // 🔽 more pixelated
    console.log("logging Pixelation 0.05");
  } else if (labelHP == "1") {
    modeSelect.value = "Full-color";
    pixelMode = "Full-color";
    console.log("logging Full-Color");
  } else if (labelHP == "2") {
    modeSelect.value = "2-color";
    pixelMode = "2-color";
    console.log("logging 2-Color");
  } else if (labelHP == "3") {
    modeSelect.value = "3-color";
    pixelMode = "3-color";
    console.log("logging 3-Color");
  } else if (labelHP == "4") {
    modeSelect.value = "Multi-color";
    pixelMode = "Multi-color";
    console.log("logging Multi-Color");
  } else if (labelHP == "5") {
    console.log("logging Pixelization 1.0");
    pixelScale = constrain(pixelScale + 0.02, 0.05, 1.0); // 🔼 less pixelated
    // } else if (labelHP === "6") {
    //   const now = Date.now();

    //   // Step 1: Start scan after 2s
    //   if (step1Visible && !countdownActive) {
    //     countDown(now);
    //   }
    // } else {
    //   labelHP = "";
    //   if (countdownTimer) clearInterval(countdownTimer);
    //   document.getElementById("countdown").classList.add("hidden");
    //   countdownActive = false;
    //   resetHoldStart = null;
  }
}

// function startScan() {
//   showSection("step2");

//   // Delay to simulate processing...
//   setTimeout(() => {
//     showSection("step3");
//     triggerConfetti();

//     // Delay screenshot until after step3 is visible and rendered
//     setTimeout(() => {
//       // captureFullPage();
//     }, 500); // tweak delay as needed
//   }, 1000);
// }

function startScan() {
  document.getElementById("instructions").classList.add("hidden");

  showSection("step2");

  // Delay to simulate processing...
  setTimeout(() => {
    showSize(); // fix 8
    showSection("step3");
    triggerConfetti();

    // Delay screenshot until after step3 is visible and rendered
    setTimeout(() => {
      step3ReadyForReset = true; // ✅ Safe to reset now
    }, 1000);
  }, 1000);
}

function showSection(id) {
  document.getElementById("step1").classList.add("hidden");
  document.getElementById("step2").classList.add("hidden");
  document.getElementById("step3").classList.add("hidden");
  document.getElementById(id).classList.remove("hidden");
}

// function resetScan() {
//   showSection("step1");
// }
function resetScan() {
  // Reset UI to step 1
  showSection("step1");

  // Reset all relevant app state
  scanned = false;
  countdownActive = false;
  scanCountdown = 3;
  step3ReadyForReset = false;
  resetHoldStart = null;
  labelHP = "";
  gesture6PreviouslyHeld = false;
  gesture6ReleasedSinceScan = false;
  canResetScan = false;

  // Clear countdown timer if still running
  if (countdownTimer) {
    clearInterval(countdownTimer);
    countdownTimer = null;
  }

  // Hide countdown display
  document.getElementById("countdown").classList.add("hidden");
}

// // Callback function that receives face detection results
// function gotFaces(results) {
//   faces = results;
// }

function gotFaces(results) {
  faceRuns++; // fix 11: the opening waits for tracking to run smoothly
  faces = results;
  // fix 8: measure the head on every good frame (the May 2025 regression model had nothing to learn
  // from, see sizer.js); the last couple of seconds of good frames make the result
  const m = faces.length ? Sizer.measure(faces[0]) : null;
  if (m && m.ok) { sizeFrames.push(m); if (sizeFrames.length > 45) sizeFrames.shift(); }
}

// fix 8: the size model fitted in dash.html (falls back to a starting guess until someone saves one)
let sizeFrames = [];
let sizeModel = Sizer.PRIOR;
Sizer.loadCalibration().then((d) => { if (d && d.model && typeof d.model.a === "number") sizeModel = d.model; });

// Writes the result screen: hat size, centimetres, and a range as wide as the model's typical error
function showSize() {
  const label = document.getElementById("myHatSize");
  const line = document.querySelector("#step3 .estimate");
  const reading = Sizer.summarise(sizeFrames);
  if (!reading || reading.frames < 8) {
    label.textContent = "No reading";
    line.textContent = "🧢 Face the camera, come a little closer, and scan again";
    return;
  }
  const cm = Sizer.predict(sizeModel, reading);
  const err = Math.max(sizeModel.looMAE || 1.5, 0.8);
  const lo = Sizer.hatSize(cm - err), hi = Sizer.hatSize(cm + err);
  const fit = cm < 55 ? "Small" : cm < 57 ? "Medium" : cm < 59 ? "Large" : "X-Large";
  label.textContent = `${Sizer.hatSize(cm)} · ${cm.toFixed(1)} cm`;
  line.textContent = lo === hi ? `🧢 You are probably a ${fit} (${lo})` : `🧢 You are probably a ${fit} (${lo} to ${hi})`;
}

function gotHands(results) {
  hands = results;
  if (hands.length === 0) labelHP = ""; // fix 2
  checkThumbsUp(); // fix 12

  // Only classify if not already classifying and at least one hand detected
  if (!classifying && hands.length > 0) {
    // Prevent overlapping classifications
    classifying = true;
    classifyData();
  }
}
// function gotHands(results) {
//   if (results.length > 0) {
//     hands = [results[0]]; // ✅ Only track the first detected hand
//     if (!classifying) {
//       classifying = true;
//       classifyData();
//     }
//   } else {
//     hands = [];
//   }
// }
// function gotResultsFM(results) {
//   labelFM = results[0].size;
//   predicting = false;

//   const hatSizeDisplay = document.getElementById("myHatSize");
//   const isStep3Visible = !document
//     .getElementById("step3")
//     .classList.contains("hidden");

//   // Only update the hat size if we are NOT already on the result screen
//   if (!isStep3Visible && hatSizeDisplay) {
//     if (labelFM.toFixed(1) < 57 && labelFM.toFixed(1) > 55) {
//       const skewedSize = generateSkewedSize();
//       hatSizeDisplay.innerHTML = `${skewedSize} cm`;
//     }
//     // hatSizeDisplay.innerHTML = `${labelFM.toFixed(1)}cm`;
//   }
// }

// function gotHands(results) {
//   if (results.length > 0) {
//     // Find the hand with the lowest average Z (closest)
//     let closestHand = results.reduce((closest, current) => {
//       const avgZ = (hand) =>
//         hand.keypoints3D
//           ? hand.keypoints3D.reduce((sum, kp) => sum + kp.z, 0) /
//             hand.keypoints3D.length
//           : Infinity;

//       return avgZ(current) < avgZ(closest) ? current : closest;
//     }, results[0]);

//     hands = [closestHand];

//     if (!classifying) {
//       classifying = true;
//       classifyData();
//     }
//   } else {
//     hands = [];
//   }
// }

// fix 5: predictData() calls this, but this version had it commented out, so the first face threw
// "gotResultsFM is not defined" inside ml5's detection loop and face tracking froze after one frame.
// It keeps the model's estimate without showing it, as the recorded version did (the result reads ~55 cm).
function gotResultsFM(results) {
  labelFM = results[0].size;
  predicting = false;
}

function gotResultsHP(results) {
  // Store and display the classification result
  labelHP = thumbsSince ? "" : results[0].label; // fix 12: a held thumbs up isn't also a gesture
  console.log(labelHP);

  // Reset flag so the next fresh detection can be classified
  classifying = false;
}

function classifyData() {
  // Convert handpose data into a format suitable for the neural network
  let hand = hands[0];
  let inputData = flattenDataHP(hand);

  // Classify the data
  classifier.classify(inputData, gotResultsHP);
}

function predictData() {
  const face = faces[0];
  const inputData = flattenDataNormalized(face);

  predictor.predict(inputData, gotResultsFM);
}

function flattenDataNormalized(face) {
  const templeIndices = [
    21, 54, 139, 71, 68, 156, 70, 284, 251, 368, 301, 298, 383, 300,
  ];
  const box = face.box;
  const inputData = {};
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

// Flatten handpose data into a 1D array
function flattenDataHP(hand) {
  let inputData = [];
  let keypoints = hand.keypoints;
  // fix 1: back to the 640×480 the model learned from
  const sx = 640 / video.width, sy = 480 / video.height;
  for (let keypoint of keypoints) {
    inputData.push(keypoint.x * sx);
    inputData.push(keypoint.y * sy);
  }
  return inputData;
}

function modelLoaded() {
  console.log("✅ Model loaded");
}

function createOverlay() {
  overlay.clear();
  overlay.fill(253, 202, 92); // semi-transparent black
  overlay.noStroke();
  overlay.rect(0, 0, w, h);

  overlay.erase(); // erase in the overlay only
  overlay.ellipse(w / 2, h / 2, w * 0.9, h * 0.7);
  overlay.noErase();
}

function dashedEllipse() {
  drawingContext.setLineDash([10, 10]); // dash and gap lengths
  stroke("white");
  strokeWeight(4);
  noFill();
  ellipse(w / 2, h / 2, w * 0.9, h * 0.7);
  drawingContext.setLineDash([]);
}

function previewAspectRatico() {
  rectMode(CENTER);
  fill("red");
  ellipse(w / 2, h / 2, w * 0.9, h * 0.7);
}

function triggerConfetti() {
  const confetti = document.getElementById("confetti");
  confetti.style.display = "block";
  for (let i = 0; i < 100; i++) {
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

function captureSnapshot() {
  const snapshotCanvas = document.getElementById("snapshot");
  const ctx = snapshotCanvas.getContext("2d");

  // Match dimensions with the scan-container
  snapshotCanvas.width = w;
  snapshotCanvas.height = h;

  // Draw current frame from the main canvas (with pixelation) onto the snapshot
  ctx.drawImage(document.querySelector("canvas"), 0, 0, w, h);
}

function updatePixelBuffer() {
  const pw = video.width * pixelScale;
  const ph = video.height * pixelScale;
  if (!pw || !ph) return setTimeout(updatePixelBuffer, 500); // the camera has no size yet
  pixelBuffer = createGraphics(pw, ph);
  pixelBuffer.pixelDensity(1); // fix 6: on Retina screens the buffer was 2×, so only its top-left quarter got the colour effect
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

function captureFullPage() {
  html2canvas(document.body).then((canvas) => {
    const link = document.createElement("a");
    link.download = "hatsizer-fullscreen.png";
    link.href = canvas.toDataURL("image/png");
    link.click();
  });
}

// function keyPressed() {
//   if (key == "i") {
//     showSection("instructions");
//   }
//   if (key == "h") {
//     document.getElementById("instructions").classList.add("hidden");
//     resetScan();
//   }

//   if (key == "r") {
//     resetScan();
//   }
// }

function keyPressed() {
  if (key.toLowerCase() === "i") toggleLegend(); // fix 12: the corner list, not the full-page guide

  if (key.toLowerCase() === "s") {
    startScan();
    captureSnapshot();
  }
  if (key.toLowerCase() === "r") {
    resetScan();
  }
}

function countDown(now) {
  if (!resetHoldStart) resetHoldStart = now;
  const holdTime = now - resetHoldStart;
  if (holdTime >= 1000) {
    countdownActive = true;
    scanCountdown = 3;
    showSection("countdown");
    document.getElementById("countdown").innerText = scanCountdown;

    countdownTimer = setInterval(() => {
      scanCountdown--;
      if (scanCountdown > 0) {
        document.getElementById("countdown").innerText = scanCountdown;
      } else {
        clearInterval(countdownTimer);
        document.getElementById("countdown").classList.add("hidden");
        startScan();
        captureSnapshot();
        scanned = true;
        countdownActive = false;
        scanCountdown = 3;
        resetHoldStart = null;
      }
    }, 1000);
  }
}

function generateSkewedSize(mean = 55.5, stdDev = 0.7, min = 54, max = 57) {
  let u = 0,
    v = 0;
  while (u === 0) u = Math.random(); // avoid 0
  while (v === 0) v = Math.random();
  let num = Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);

  // Scale and shift to your desired mean/std
  num = num * stdDev + mean;

  // Clamp within bounds
  return Math.min(Math.max(num, min), max).toFixed(1);
}
