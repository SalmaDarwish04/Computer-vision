# Motion \& Segmentation Toolkit

|Project|Headline result (synthetic)|
|-|-|
|[Parking occupancy](#1-smart-parking-occupancy)|100% raw / 98.2% smoothed per-bay accuracy over 360 frames x 12 bays|
|[Junction vehicle counter](#2-cairo-junction-vehicle-counter)|63 counted vs 64 true (1.6% error), 98.4% class accuracy, 1.2 km/h speed MAE|

## How to run

```bash
git clone https://github.com/<username>/motion-segmentation-toolkit
cd motion-segmentation-toolkit
pip install -r requirements.txt
bash run\_all.sh        # about 2 minutes (the vehicle clip is 3000 frames)
```

\---

## 1\. Smart parking occupancy

One-time calibration = an empty-lot reference frame plus bay polygons (`parking\_occupancy/bays.json`). Each frame is
illumination-normalised using pixels outside the bays, differenced against the reference per bay, and smoothed with a
sliding majority vote. A second method (Canny edge-density change) is kept as an ablation.

!\[parking](results/parking\_occupancy/parking.gif)

|Method|per-bay accuracy (raw)|(smoothed)|occupancy-rate MAE|
|-|-|-|-|
|Background difference|100%|98.2%|1.7%|
|Edge density|64.8%|64.1%|35.3%|

Edge density fails because the painted bay lines already create edges in empty bays: a useful negative result.
Smoothing costs \~4 frames of lag on synthetic data (it has almost no flicker); its benefit shows on real, noisy video.
Occupancy-rate chart over time: `results/parking\_occupancy/occupancy\_rate.png`.

```bash
python -m parking\_occupancy.evaluate
```

Real use: take one photo of the empty lot, edit `bays.json` with your bay corner pixels, and feed frames to `ParkingMonitor.update()`.

## 2\. Cairo junction vehicle counter

MOG2 background subtraction -> morphology (open, then a tall close so a bus stays one blob) -> contours -> centroid
tracker -> **count when a track crosses the line** -> per-class tallies. Class comes from the track's median
perspective-normalised width/length (`classify\_track()`: the single function to replace with a CNN). Speed
uses frame-to-frame displacement converted to metres with the camera's ground-plane scale.

!\[vehicles](results/vehicle\_counter/vehicle\_counter.gif)

**Result (3000-frame clip):**

||motorcycle|car|truck|bus|
|-|-|-|-|-|
|ground truth|12|37|10|5|
|counted|12|37|9|5|

63 counted vs 64 true (**1.6% error**). Of 61 events matched to ground truth, **98.4%** got the right class (one truck read
as a car). Speed estimate: mean absolute error **1.2 km/h**.

```bash
python -m vehicle\_counter.evaluate
```

Real use: set `LINE\_Y`, the `scale(y)` perspective function and `PPM0` in `vehicle\_counter/counter.py` from your own camera calibration.

## What's next

* Replace `classify\_track()` with a MobileNetV2 transfer-learning classifier trained on cropped detections (needs a labeled crop dataset and a GPU/Colab session).
* Test both projects on real footage (a car-park window, a traffic camera).

## What I learned

The parking monitor taught me that the obvious feature can be the wrong one: edge density only reached about 65% accuracy because the painted bay lines create edges even in empty bays, while background differencing against an empty-lot reference reached 100%. In the vehicle counter, the biggest improvement came from morphology and perspective-aware sizing, since a tall closing kernel keeps a bus as one blob and normalising by perspective scale makes size a usable cue for classification. Both projects showed me that a count is only trustworthy when I can compare it to ground truth.

## 

## Built with

Python · OpenCV · NumPy · Matplotlib, CSE381 Computer Vision, MSA University

