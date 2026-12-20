import json
import sys
import cv2
import numpy as np
from utils import ensure_dir
from coin_counter.synth import make_photo, CFG
from coin_counter.counter import count_coins, annotate

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
res = ensure_dir("results/coin_counter"); ensure_dir("data/coin_counter")
val = {c["name"]: c["value_egp"] for c in CFG["coins"]}
count_ok, class_ok, class_total, val_err = 0, 0, 0, []
for seed in range(N):
    img, truth = make_photo(seed)
    cv2.imwrite(f"data/coin_counter/photo_{seed:03d}.jpg", img)
    found, ppm, ref = count_coins(img)
    count_ok += len(found) == len(truth)
    got = sorted(f["coin"]["name"] for f in found)
    # per-denomination histogram agreement
    for name in val:
        class_total += truth.count(name)
        class_ok += min(truth.count(name), got.count(name))
    val_err.append(abs(sum(val[n] for n in got) - sum(val[n] for n in truth)))
    if seed < 3:
        cv2.imwrite(f"{res}/demo_{seed}.png", annotate(img, found, ref)[0])
m = {"photos": N, "exact_count_rate": round(count_ok / N, 3),
     "denomination_recall": round(class_ok / class_total, 3),
     "mean_total_value_error_egp": round(float(np.mean(val_err)), 3),
     "exact_total_rate": round(float(np.mean([e < 1e-6 for e in val_err])), 3)}
json.dump(m, open(f"{res}/metrics.json", "w"), indent=2); print(m)
