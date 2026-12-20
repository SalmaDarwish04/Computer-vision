# Classical Vision Toolkit

|Project|Headline result (synthetic)|
|-|-|
|[Document \& ID scanner](#1-document--id-scanner)|40/40 pages found, mean corner error 2.2 px|
|[Lane detector](#2-lane-detector-with-departure-warning)|94% (day) / 92% (night) frames within 20 px of ground truth|
|[Coin counter](#3-egyptian-coin-counter)|97.5% of photos counted exactly, 100% denomination recall|

## How to run

```bash
git clone https://github.com/<username>/classical-vision-toolkit
cd classical-vision-toolkit
pip install -r requirements.txt
bash run\_all.sh            # regenerates data + results/ in about a minute
```

\---

## 1\. Document \& ID scanner

Turns an angled photo of a page into a flat "scanned" page: Canny edges -> largest convex 4-point contour ->
homography -> `warpPerspective` -> adaptive threshold. If auto-detection ever fails you can pass the corners
manually. Folders of photos can be batch-converted into one multi-page PDF (images only: **not** OCR-searchable yet).

!\[scan](results/doc\_scanner/demo\_0.png)

**Result:** 40/40 pages detected, mean corner error **2.2 px** (tolerance 12 px). Metrics: `results/doc\_scanner/metrics.json`.

```bash
python -m doc\_scanner.evaluate 40
python -m doc\_scanner.scanner --img data/doc\_scanner/photo\_000.jpg
python -m doc\_scanner.scanner --img photo.jpg --corners "120,80,900,60,940,700,100,720"   # manual corners
python -m doc\_scanner.scanner --batch data/doc\_scanner --out results/scan                  # -> results/scan.pdf
```

## 2\. Lane detector with departure warning

Grayscale + blur + CLAHE -> adaptive-threshold Canny -> trapezoid ROI -> `HoughLinesP` -> left/right split by
slope -> length-weighted line fit -> exponential smoothing across frames. Converts the car's offset from the lane
centre to metres (assumes a 3.5 m lane) and flags a departure beyond 0.6 m.

|Day|Night|
|-|-|
|!\[day](results/lane\_detector/lane\_day.gif)|!\[night](results/lane\_detector/lane\_night.gif)|

**Result:** a frame counts as a hit if both lines are within 20 px of ground truth at the bottom row.
Day **94.2%** (mean error 11.6 px), night **92.5%** (11.9 px). The misses are smoothing lag while the simulated
camera drifts sideways quickly (raise `alpha` to trade stability for responsiveness).

```bash
python -m lane\_detector.evaluate
```

## 3\. Egyptian coin counter

A red reference disc of known size gives the mm-per-pixel scale. `HoughCircles` finds the coins, each diameter
in mm is matched to the nearest denomination, and the total value is summed.

!\[coins](results/coin\_counter/demo\_0.png)

**Result:** 40 photos with 5-12 coins each: **97.5%** counted exactly, 100% denomination recall, mean value
error **0.025 EGP**.

> \*\*Before using real coins:\*\* the diameters in `coin\_counter/denominations.json` are \*\*placeholders\*\*.
> Measure your coins with a ruler or caliper and edit the file. Coins of very similar size (see stretch goal in the
> catalog) need a colour/texture check to be told apart.

```bash
python -m coin\_counter.evaluate 40
python -m coin\_counter.counter --img data/coin\_counter/photo\_001.jpg
```

## Using real photos

* **Scanner:** photograph a page on a dark, plain surface (the contour step relies on page-vs-background contrast).
* **Lanes:** replace `render\_clip()` in `lane\_detector/evaluate.py` with frames read via `cv2.VideoCapture`; retune the ROI in `LaneDetector.\_\_init\_\_`.
* **Coins:** print a 40 mm red disc (or edit `reference\_diameter\_mm`), shoot from directly overhead on a plain background.

## What I learned

Building the lane detector taught me that classical pipelines fail in specific, explainable ways: when I first generated test clips with lane lines running off the edge of the frame, detection collapsed, and the fix was in the geometry, not the algorithm. Tuning the temporal smoothing showed me the trade-off between a stable line and one that reacts quickly when the car drifts. Across all three tools, comparing against exact ground truth was what showed me which stage was actually causing errors.



## Built with

Python · OpenCV · NumPy · Pillow .

