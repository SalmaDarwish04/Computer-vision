"""Run the detector on synthetic day and night clips and report robustness vs ground truth."""
import json
import cv2
import numpy as np
from utils import ensure_dir, save_gif
from lane_detector.synth import render_clip, gt_lines, W, H
from lane_detector.detector import LaneDetector

N, TOL_PX = 120, 20      # a frame is a "hit" if both lines are within TOL_PX at the bottom row
res_dir = ensure_dir("results/lane_detector")
summary = {}
for name, night in (("day", False), ("night", True)):
    frames = render_clip(N, night, seed=1)
    det = LaneDetector(W, H)
    hits, errs, out_frames, warn_frames = 0, [], [], 0
    for t, f in enumerate(frames):
        r = det.detect(f)
        gl, gr = gt_lines(t, N)
        xl, xr = det.x_at(r["L"], H - 1), det.x_at(r["R"], H - 1)
        if xl is not None and xr is not None:
            e = max(abs(xl - (gl[0] * (H - 1) + gl[1])), abs(xr - (gr[0] * (H - 1) + gr[1])))
            errs.append(e)
            hits += e < TOL_PX
        off = det.departure(r)
        warn_frames += off is not None and abs(off) > 0.6
        if t >= 10:   # skip EMA warm-up in the demo
            out_frames.append(det.draw(f, r))
    summary[name] = {"detection_rate": round(hits / N, 3),
                     "mean_bottom_error_px": round(float(np.mean(errs)), 2),
                     "frames_with_departure_warning": int(warn_frames)}
    save_gif(out_frames[::2], f"{res_dir}/lane_{name}.gif", fps=12, width=480)
    cv2.imwrite(f"{res_dir}/lane_{name}.png", out_frames[len(out_frames) // 2])
json.dump(summary, open(f"{res_dir}/metrics.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
