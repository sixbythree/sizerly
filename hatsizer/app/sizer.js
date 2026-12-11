// HatSizer's size model (Dec 2026), shared by the live demo and the data dashboard.
//
// The May 2025 model fed raw keypoint positions to a neural network. Those positions mostly
// say how close someone stood, so it had nothing to learn from. This one measures instead:
// the iris is about 11.7 mm across in almost every adult, so it works as a ruler in the
// picture. Head width is read in iris widths, turned into millimetres, then into a
// circumference by a line fitted to tape measurements (see dash.html).
//
// Needs ml5.faceMesh with refineLandmarks: true (478 points; 468–477 are the irises).
(function () {
  const IRIS_MM = 11.7;
  // Face edges at cheekbone level and at the temples (MediaPipe FaceMesh indices)
  const FACE = [234, 454], TEMPLE = [127, 356], NOSE = 1;
  // Each iris: centre, then right, top, left, bottom of its outline
  const IRIS = [[468, 469, 470, 471, 472], [473, 474, 475, 476, 477]];
  // Before any tape measurements: circumference ≈ 0.40 cm per mm of face width
  // (an average adult face, ~140 mm across, wears about 56 cm)
  const PRIOR = { feature: "faceMM", kind: "ratio", a: 0.4, b: 0, n: 0, looMAE: null };

  const d = (p, q) => Math.hypot(p.x - q.x, p.y - q.y);

  // One frame's measurement, or null if there is no usable face. `ok` says whether the
  // frame is good enough to keep: facing the camera, head level, close enough.
  function measure(face) {
    const k = face && face.keypoints;
    if (!k || k.length < 478) return null;
    const iris = IRIS.map(([, r, t, l, b]) => (d(k[r], k[l]) + d(k[t], k[b])) / 2);
    const irisPx = (iris[0] + iris[1]) / 2;
    const facePx = d(k[FACE[0]], k[FACE[1]]);
    const templePx = d(k[TEMPLE[0]], k[TEMPLE[1]]);
    // Turned head: the nose sits off the middle of the face line. Tilted head: the line slopes.
    const span = k[FACE[1]].x - k[FACE[0]].x;
    const yaw = span ? (k[NOSE].x - k[FACE[0]].x) / span - 0.5 : 1; // 0 = facing the camera
    const roll = (Math.atan2(k[FACE[1]].y - k[FACE[0]].y, k[FACE[1]].x - k[FACE[0]].x) * 180) / Math.PI;
    const eyesMatch = Math.abs(iris[0] - iris[1]) / irisPx < 0.2; // one iris half-hidden = turned
    const issues = [];
    if (irisPx < 9) issues.push("Come closer");
    if (Math.abs(yaw) > 0.07 || !eyesMatch) issues.push("Face the camera");
    if (Math.abs(roll) > 7 && Math.abs(roll) < 173) issues.push("Keep your head level");
    return {
      irisPx, facePx, templePx, yaw, roll,
      faceMM: (facePx / irisPx) * IRIS_MM,
      templeMM: (templePx / irisPx) * IRIS_MM,
      ok: issues.length === 0, issues,
      points: { face: FACE.map((i) => k[i]), temple: TEMPLE.map((i) => k[i]), iris: IRIS.map(([c]) => k[c]), irisPx: iris },
    };
  }

  const median = (a) => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
  const quantile = (a, q) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))))]; };

  // Many good frames → one steady reading (median, so a few bad frames don't matter)
  function summarise(frames) {
    const f = frames.filter((m) => m && m.ok);
    if (!f.length) return null;
    const col = (key) => f.map((m) => m[key]);
    return {
      frames: f.length,
      irisPx: median(col("irisPx")),
      faceMM: median(col("faceMM")),
      templeMM: median(col("templeMM")),
      faceSpread: quantile(col("faceMM"), 0.75) - quantile(col("faceMM"), 0.25),
      templeSpread: quantile(col("templeMM"), 0.75) - quantile(col("templeMM"), 0.25),
    };
  }

  // Fits circumference = a × width (+ b). With few people only the ratio (b = 0) is safe;
  // from 4 people a full line is tried too. Each candidate is scored by leave-one-out error
  // (predict each person from everyone else), and the best one wins.
  function fitOne(people, feature, kind) {
    const xs = people.map((p) => p[feature]), ys = people.map((p) => p.tapeCm);
    if (kind === "ratio") {
      const a = median(ys.map((y, i) => y / xs[i]));
      return { feature, kind, a, b: 0 };
    }
    const n = xs.length, mx = xs.reduce((s, x) => s + x, 0) / n, my = ys.reduce((s, y) => s + y, 0) / n;
    const sxx = xs.reduce((s, x) => s + (x - mx) ** 2, 0);
    if (!sxx) return null;
    const a = xs.reduce((s, x, i) => s + (x - mx) * (ys[i] - my), 0) / sxx;
    return { feature, kind, a, b: my - a * mx };
  }
  function loo(people, feature, kind) {
    if (people.length < 2) return null;
    let err = 0;
    for (let i = 0; i < people.length; i++) {
      const m = fitOne(people.filter((_, j) => j !== i), feature, kind);
      if (!m) return null;
      err += Math.abs(predict(m, people[i]) - people[i].tapeCm);
    }
    return err / people.length;
  }
  function fit(people) {
    if (!people.length) return { ...PRIOR };
    const options = [];
    for (const feature of ["faceMM", "templeMM"]) {
      options.push(["ratio", feature]);
      if (people.length >= 4) options.push(["line", feature]);
    }
    let best = null;
    for (const [kind, feature] of options) {
      const m = fitOne(people, feature, kind);
      if (!m) continue;
      m.n = people.length;
      m.looMAE = loo(people, feature, kind);
      // One person: no error to compare yet, so keep face width (the steadier of the two)
      if (!best || (m.looMAE != null && (best.looMAE == null || m.looMAE < best.looMAE))) best = m;
    }
    return best || { ...PRIOR };
  }

  const predict = (model, reading) => model.a * reading[model.feature] + model.b;

  // US fitted-hat size: circumference in inches ÷ π, to the nearest eighth (57 cm → 7 1/8)
  function hatSize(cm) {
    const eighths = Math.round(((cm / 2.54 / Math.PI) * 8));
    const whole = Math.floor(eighths / 8), rest = eighths % 8;
    const frac = ["", "1/8", "1/4", "3/8", "1/2", "5/8", "3/4", "7/8"][rest];
    return frac ? `${whole} ${frac}` : String(whole);
  }

  // The saved calibration: on the portfolio it's /data/…, in the sizerly repo it's ../data/calibration/…
  async function loadCalibration() {
    for (const url of ["/data/hatsizer-calibration.json", "../data/calibration/hatsizer-calibration.json"]) {
      try { const r = await fetch(url, { cache: "no-store" }); if (r.ok) return await r.json(); } catch (e) {}
    }
    return null;
  }

  window.Sizer = { IRIS_MM, PRIOR, measure, summarise, fit, predict, hatSize, median, loadCalibration };
})();
