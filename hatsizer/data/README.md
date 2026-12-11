# HatSizer data

Numbers only. No pictures of anyone are stored.

## `may-2025-faces/`: the first model's training data (May 9, 2025)

Saved by [`original/ml/ds-regression.js`](../original/ml/ds-regression.js) with ml5's `saveData()`, one file per session, named by the time it was saved. Each row is one camera frame:

- `xs`: 28 numbers, the x ÷ 640 and y ÷ 480 of 14 temple keypoints (FaceMesh indices 21, 54, 139, 71, 68, 156, 70, 284, 251, 368, 301, 298, 383, 300)
- `ys.size`: that person's head circumference from a tape measure, in cm

| File | Tape (cm) | Frames | Note |
| --- | --- | --- | --- |
| 2025-5-9_13-14-56 | 53.8 | 21 | |
| 2025-5-9_13-23-30 | 53.8 | 13 | Saved after normalising twice: unusable |
| 2025-5-9_17-15-56 | 55.0 | 84 | |
| 2025-5-9_17-17-44 | 55.0 | 54 | |
| 2025-5-9_17-19-9 | 56.6 | 60 | |
| 2025-5-9_17-21-10 | 55.0 | 51 | |
| 2025-5-9_17-24-52 | 54.9 | 80 | |
| 2025-5-9_17-27-40 | 56.2 | 88 | |
| 2025-5-9_17-31-57 | 22 | 4 | Test in inches |
| 2025-5-9_17-32-53 | 22 | 3 | Test in inches |
| 2025-5-9_17-35-58 | 57.0 | 34 | |
| 2025-5-9_17-36-39 | | 0 | Empty |
| 2025-5-9_17-38-1 | 44 | 6 | Test |
| 2025-5-9_17-42-48 | 22 | 5 | Test in inches |
| 2025-5-9_17-42-8 | | 0 | Empty |
| 2025-5-9_17-48-11 | 54.1 | 65 | |
| 2025-5-9_17-55-49 | 55.7 | 60 | |
| 2025-5-9_18-0-17 | 55.5 | 50 | |

These positions mostly record how close each person sat, which is why the model trained on them never worked (see the [HatSizer README](../README.md#what-went-wrong-the-first-time)). They're kept as the record of that first attempt.

## `calibration/`: the current model's data

`hatsizer-calibration.json`, written by the dashboard ([`app/dash.html`](../app/dash.html), Export JSON). One entry per person, labelled by initials or a number, never a full name:

- `tapeCm`: head circumference from a tape measure, around the head where a hat sits
- `faceMM`, `templeMM`: face and temple width measured by the camera, in mm, using the iris as a ruler (median of 60 good frames)
- `faceSpread`, `templeSpread`: how much those readings varied across the frames
- `model`: the fitted line the app uses
