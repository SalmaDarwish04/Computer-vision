"""Evaluate corner detection on N synthetic photos with ground truth."""
import json
import os
import sys
import cv2
import numpy as np
from utils import ensure_dir, montage, order_points, put_label
from doc_scanner.synth import make_photo
from doc_scanner.scanner import find_corners, scan

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
TOL_PX = 12          # a detection counts as a success if all 4 corners are within this error
data_dir = ensure_dir("data/doc_scanner")
res_dir = ensure_dir("results/doc_scanner")

errs, ok = [], 0
for seed in range(N):
    img, gt = make_photo(seed)
    cv2.imwrite(f"{data_dir}/photo_{seed:03d}.jpg", img)
    try:
        det = find_corners(img)
        e = np.linalg.norm(det - order_points(gt), axis=1)
    except RuntimeError:
        e = np.full(4, np.inf)
    errs.append(float(e.mean()))
    ok += bool(e.max() < TOL_PX)
    if seed < 3:
        corners, flat, bw = scan(img)
        vis = img.copy()
        cv2.polylines(vis, [corners.astype(np.int32)], True, (0, 255, 0), 4)
        cv2.imwrite(f"{res_dir}/demo_{seed}.png", montage([vis, flat, bw], 420))

finite = [e for e in errs if np.isfinite(e)]
summary = {"images": N, "success_rate": round(ok / N, 3),
           "mean_corner_error_px": round(float(np.mean(finite)), 2),
           "max_mean_error_px": round(float(np.max(finite)), 2), "tolerance_px": TOL_PX}
json.dump(summary, open(f"{res_dir}/metrics.json", "w"), indent=2)
print(summary)
