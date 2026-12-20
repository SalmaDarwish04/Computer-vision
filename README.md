# Camera \& Image Pipeline Suite 

|Project|Headline result (synthetic)|
|-|-|
|[Panorama stitcher](#1-n-image-panorama-stitcher)|3 and 5 shuffled images stitched, mean corner error 0.31 / 0.58 px|
|[Fruit \& produce sizer](#2-fruit--produce-sizer)|172/172 items found, mean size error 1.6 mm|
|[Build-your-own ISP](#3-build-your-own-isp)|bilinear demosaic matches OpenCV's edge-aware one at 34.4 dB|

## How to run

```bash
git clone https://github.com/<username>/camera-image-pipeline-suite
cd camera-image-pipeline-suite
pip install -r requirements.txt
bash run\_all.sh
```

\---

## 1\. N-image panorama stitcher

SIFT (or ORB) -> kNN + ratio test -> RANSAC homography for **every image pair** -> the best-connected image
becomes the reference -> BFS chains the homographies -> inverse warping -> feather blending. Because it builds a
match graph, **photos can be given in any order** (the stretch goal from the catalog).

!\[pano](results/panorama/panorama\_5img.png)

**Result:** 5 shuffled photos (40% overlap) stitched into 3075x707 px; mean corner error vs ground truth
**0.58 px** (3 images: 0.31 px). RANSAC keeps \~190 inliers per adjacent pair.

**Ratio-test ablation** (one pair): loosening the ratio threshold admits more matches but the inlier fraction collapses.

|ratio|good matches|RANSAC inliers|inlier ratio|
|-|-|-|-|
|0.5|193|166|86%|
|0.75|330|203|62%|
|1.0 (no test)|956|228|24%|

Inlier visualisation: `results/panorama/inlier\_matches.png`; no-blend comparison: `results/panorama/panorama\_3img\_noblend.png`.

```bash
python -m panorama\_stitcher.evaluate
python -m panorama\_stitcher.stitch --images photos/ --method sift --out results/panorama.png   # folder, any order
```

## 2\. Fruit \& produce sizer

Place produce on a flat table next to a **blue ID-size card (85.6 x 54 mm)**. The card's four corners give the
table-plane homography, the image is rectified to a metric top-down view, produce is segmented against the table
colour, and each blob is measured with a minimum-area rectangle. A simple size/colour grade is attached.
`fruit\_sizer/calibrate.py` performs one-time chessboard calibration (Zhang's method) and `sizer.py --calib`
undistorts with it.

!\[sizer](results/fruit\_sizer/demo\_0.png)

**Result:** 30 photos, 172 items (dates and tomatoes) at 8-25 degrees camera tilt: all found, mean error
**1.63 mm** (major axis) / **1.58 mm** (minor axis), 95th percentile 3.3 mm. Calibration self-test: RMS
reprojection error **0.046 px**, focal length 1000.2 vs 1000.0 true.

```bash
python -m fruit\_sizer.calibrate --demo                                  # self-test
python -m fruit\_sizer.calibrate --images "calib/\*.jpg" --cols 9 --rows 6 --square-mm 25
python -m fruit\_sizer.evaluate 30
python -m fruit\_sizer.sizer --img data/fruit\_sizer/photo\_002.jpg
```

Limitations: the card must lie flat and axis-aligned with the table edge, and the colour grade thresholds are tuned for the synthetic produce.

## 3\. Build-your-own ISP

A readable ISP: **RAW Bayer -> black-level -> bilinear demosaic -> gray-world white balance -> sRGB gamma**.
Normal photos are first turned into a simulated RGGB sensor frame (10-bit, black level 64, noise, warm illuminant),
so you can watch every stage fix a specific problem.

!\[isp](results/isp\_demo/stages.png)

**Result:** final image is **25.2 dB** PSNR vs the original photo (gray-world is only an approximation of the true
illuminant, gains R 1.86 / G 1.00 / B 1.36); our bilinear demosaic agrees with OpenCV's edge-aware demosaic at **34.4 dB**.

```bash
python -m isp\_demo.evaluate        # writes results/isp\_demo/{stages.png,isp\_stages.gif}
python -m isp\_demo.app             # Gradio web app: upload a photo, drag the stage slider
```

> The Gradio UI (`isp\_demo/app.py`) was \*\*not launched\*\* while preparing this repo (Gradio could not be installed
> in the build environment). Its logic lives in `isp\_demo/pipeline\_view.py`, which is tested. For free hosting create a
> Gradio Space on Hugging Face and upload the repo.

## What I learned

Running a ratio-test ablation on the panorama stitcher showed me why it matters: without it, 956 matches gave only a 24% RANSAC inlier ratio, while a strict threshold gave 86%, so most of RANSAC's work is rejecting bad matches. In the ISP, displaying the early stages as linear data made it obvious what gamma correction does, because the image jumps from dark and colour-cast to natural. Measuring produce with a reference card taught me that one known object in the scene is enough to turn pixels into millimetres.



## Built with

Python · OpenCV · NumPy · Pillow · Gradio.

