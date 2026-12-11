# HatSizer

**Find your hat size with your webcam. No tape measure.**

HatSizer is an interactive exhibit built in May 2025 for *Machine Learning for Creative Coding* (NYU ITP, Spring 2025) and shown on a portrait 50" screen. You line your face up in an oval, it estimates your hat size, and hand gestures restyle your picture in pixel-art colour modes. A QR code lets you take the picture home.

It was rebuilt in December 2026. The first size model never worked, and finding out why is the most useful part of the project.

## Try it

Serve this folder with any static server and open the app (the camera needs `localhost` or `https`):

```sh
cd hatsizer
npx serve .          # or: python3 -m http.server
# open http://localhost:3000/app/      → the exhibit
# open http://localhost:3000/app/dash.html → the data dashboard
```

| Gesture | Does |
| --- | --- |
| ☝️ One finger up | Full colour |
| ✌️ Two fingers up | 2-colour |
| 👌 Three fingers up | 3-colour |
| 🖖 Four fingers up | Multi-colour |
| 🖐️ Open hand | Less pixelated |
| ✊ Closed hand | More pixelated |
| `S` key | Start the scan |
| `I` key | Show or hide instructions |

## How it works

Two models run on every frame, both on top of [ml5.js](https://ml5js.org/) in the browser.

**1. Gestures: a classifier you train yourself.** ml5 `handPose` finds 21 points on the hand (42 numbers). A small neural network, trained on about 1,000 recorded poses across seven labels, turns them into a mode. The record → train → deploy sketches are in [`original/hs-handpose/`](original/hs-handpose/).

**2. Head size: measured, not guessed.** [`app/sizer.js`](app/sizer.js) uses ml5 `faceMesh` with iris tracking:

1. The iris is about **11.7 mm** across in almost every adult, so it works as a ruler in the picture.
2. Face width (cheekbone edge to cheekbone edge) and temple width are measured in iris widths, then converted to millimetres. How far you stand stops mattering.
3. Frames where you're turned, tilted or too far away are thrown out. The median of the good frames becomes the reading.
4. A line fitted to tape measurements turns millimetres into a circumference, then into a US fitted size (57 cm → 7 1/8).
5. The result is shown with a range as wide as the model's measured error.

The fit comes from [`app/dash.html`](app/dash.html): measure someone with a tape, capture 60 good frames of their face, repeat. The dashboard scores the model with leave-one-out error (each person predicted from everyone else) and only uses a full line instead of a simple ratio once there are enough people to justify it.

## What went wrong the first time

The May 2025 size model ([`original/ml/ds-regression.js`](original/ml/ds-regression.js)) recorded 14 temple keypoints per frame, as positions in the camera frame, next to each person's tape measurement, and trained a regression network on them. The loss stayed flat. Two real bugs got fixed along the way (a wrong data path, and normalising the sizes twice), but it still never learned, and the exhibit ended up showing a value near the average, about 55.5 cm.

Going back to the [saved data](data/may-2025-faces/) showed why:

- One person's apparent temple width changed by **about 10%** between samples, just from leaning in or back.
- The real difference between the smallest and largest head in the set was **about 6%** (53.8 to 57.0 cm).
- The correlation between how wide a head looked and its tape measurement was **about 0**.

A single camera can't tell a big head far away from a small head up close. No amount of training fixes that. The data needed something of known size in the frame. The rebuild uses the one everyone already brings: their iris.

## Folders

| Folder | What's in it |
| --- | --- |
| [`app/`](app/) | The current exhibit and the data dashboard. This is what runs on the portfolio. |
| [`original/`](original/) | The May 2025 code as handed in. Only removed: another brand's logo, and local copies of the p5.js libraries (the pages load them from a CDN). `scrap.js` is the version in the demo video. |
| [`data/`](data/) | The May 2025 face sessions and the new calibration data. Numbers only, no pictures. |

## Credits

Built by [Samuel Oge](https://samuel-oge.com). The gesture pipeline follows Daniel Shiffman's [ML for Creative Coding](https://github.com/shiffman/ML-for-Creative-Coding) class examples. Design prototype: [HatSizer by Sizerly on Figma](https://embed.figma.com/proto/xwg4bMPp9EE4AHoO23dUn2/HatSizer-by-Sizerly?page-id=139%3A6&node-id=139-26&p=f&viewport=253%2C259%2C0.1&scaling=scale-down&content-scaling=fixed&embed-host=share).
