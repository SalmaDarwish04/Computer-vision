import json
import cv2
import numpy as np
from utils import ensure_dir, save_gif
from vehicle_counter.synth import make_clip
from vehicle_counter.counter import VehicleCounter

CLASSES = ["motorcycle", "car", "truck", "bus"]
res = ensure_dir("results/vehicle_counter")
frames, gt = make_clip(3000, seed=1)
vc = VehicleCounter()
out = []
for t, f in enumerate(frames):
    vc.update(f)
    if t % 4 == 0 and 60 < t < 700:
        out.append(vc.draw(f))
cv2.imwrite(f"{res}/vehicle_frame.png", out[len(out) // 2])
save_gif(out[:40], f"{res}/vehicle_counter.gif", fps=10, width=380)

# match predicted crossing events to ground truth (same crossing time +-6 frames, nearest unmatched)
conf = np.zeros((4, 4), int); matched_gt = set(); speed_err = []
for ev, spd in zip(vc.events, vc.speeds):
    cand = [(abs(g["cross"] + 1 - ev["frame"]), i) for i, g in enumerate(gt)
            if i not in matched_gt and abs(g["cross"] + 1 - ev["frame"]) <= 6]
    if not cand:
        continue
    _, i = min(cand); matched_gt.add(i)
    conf[CLASSES.index(gt[i]["cls"]), CLASSES.index(ev["cls"])] += 1
    if spd is not None:
        speed_err.append(abs(spd - gt[i]["kmh"]))
gt_counts = {c: sum(g["cls"] == c for g in gt) for c in CLASSES}
pred_counts = {c: vc.counts.get(c, 0) for c in CLASSES}
n_gt, n_pred = len(gt), sum(pred_counts.values())
m = {"ground_truth_vehicles": n_gt, "counted": n_pred,
     "total_count_error_pct": round(100 * abs(n_pred - n_gt) / n_gt, 2),
     "gt_per_class": gt_counts, "pred_per_class": pred_counts,
     "events_matched_to_gt": int(conf.sum()),
     "classification_accuracy_on_matched": round(float(np.trace(conf) / max(conf.sum(), 1)), 3),
     "confusion_rows_gt_cols_pred": {c: conf[i].tolist() for i, c in enumerate(CLASSES)},
     "speed_mae_kmh": round(float(np.mean(speed_err)), 2) if speed_err else None}
json.dump(m, open(f"{res}/metrics.json", "w"), indent=2); print(json.dumps(m, indent=1))
