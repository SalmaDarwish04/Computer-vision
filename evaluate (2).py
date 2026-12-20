import json
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from utils import ensure_dir, save_gif
from parking_occupancy.synth import make_clip
from parking_occupancy.occupancy import ParkingMonitor

res = ensure_dir("results/parking_occupancy")
frames, gt, rois, empty = make_clip(360, seed=2)
json.dump(rois, open("parking_occupancy/bays.json", "w"))
cv2.imwrite(f"{res}/empty_reference.png", empty)
metrics, series = {}, {}
for method in ("diff", "edges"):
    mon = ParkingMonitor(empty, rois, method)
    raws, smooths, out_frames = [], [], []
    for t, f in enumerate(frames):
        raw, sm, _ = mon.update(f)
        raws.append(raw); smooths.append(sm)
        if method == "diff" and t % 6 == 0:
            out_frames.append(mon.draw(f, sm))
    raws, smooths = np.array(raws), np.array(smooths)
    metrics[method] = {"per_bay_accuracy_raw": round(float((raws == gt).mean()), 4),
                       "per_bay_accuracy_smoothed": round(float((smooths == gt).mean()), 4),
                       "occupancy_rate_mae": round(float(np.abs(smooths.mean(1) - gt.mean(1)).mean()), 4)}
    series[method] = smooths.mean(1)
    if method == "diff":
        save_gif(out_frames, f"{res}/parking.gif", fps=8, width=420)
        cv2.imwrite(f"{res}/parking_frame.png", out_frames[len(out_frames) // 2])
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(gt.mean(1) * 100, label="ground truth", lw=2)
ax.plot(series["diff"] * 100, "--", label="estimated (bg diff)")
ax.set_xlabel("frame"); ax.set_ylabel("occupancy rate (%)"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{res}/occupancy_rate.png", dpi=110)
json.dump(metrics, open(f"{res}/metrics.json", "w"), indent=2); print(json.dumps(metrics, indent=1))
