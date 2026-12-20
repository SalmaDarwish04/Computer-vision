import json
import sys
import cv2
import numpy as np
from utils import ensure_dir, montage
from fruit_sizer.synth import make_photo
from fruit_sizer.sizer import measure, annotate

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
res = ensure_dir("results/fruit_sizer"); ensure_dir("data/fruit_sizer")
maj, mino, found, total, centre = [], [], 0, 0, []
for seed in range(N):
    img, gt = make_photo(seed)
    cv2.imwrite(f"data/fruit_sizer/photo_{seed:03d}.jpg", img)
    items, top = measure(img)
    total += len(gt)
    for g in gt:
        d = [np.hypot(i["x_mm"] - g["x_mm"], i["y_mm"] - g["y_mm"]) for i in items]
        if d and min(d) < 12:
            it = items[int(np.argmin(d))]
            found += 1
            maj.append(abs(it["major_mm"] - g["major_mm"])); mino.append(abs(it["minor_mm"] - g["minor_mm"]))
    if seed < 3:
        cv2.imwrite(f"{res}/demo_{seed}.png", montage([img, annotate(top, items)], 480))
m = {"photos": N, "items": total, "detected": found, "recall": round(found / total, 3),
     "mean_abs_error_major_mm": round(float(np.mean(maj)), 2),
     "mean_abs_error_minor_mm": round(float(np.mean(mino)), 2),
     "p95_error_major_mm": round(float(np.percentile(maj, 95)), 2)}
json.dump(m, open(f"{res}/metrics.json", "w"), indent=2); print(m)
