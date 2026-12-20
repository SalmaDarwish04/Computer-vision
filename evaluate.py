"""Stitch shuffled synthetic photo series; report inliers, geometric error and a ratio-test ablation."""
import json
import random
import cv2
import numpy as np
from utils import ensure_dir
from panorama_stitcher.synth import make_scene, make_series
from panorama_stitcher.stitch import stitch, detect, match_pair

res = ensure_dir("results/panorama"); data = ensure_dir("data/panorama")
scene = make_scene(0)
cv2.imwrite(f"{data}/scene_ground_truth.png", scene)

metrics = {}
for n in (3, 5):
    imgs, Gs = make_series(scene, n=n, w=900, h=600, overlap=0.40, seed=n)
    order = list(range(n)); random.Random(7).shuffle(order)          # automatic ordering test
    shuffled = [imgs[i] for i in order]
    for k, im in enumerate(shuffled):
        cv2.imwrite(f"{data}/series{n}_{k}.jpg", im)
    pano, Hs, info = stitch(shuffled, "sift", 0.75, "feather")
    cv2.imwrite(f"{res}/panorama_{n}img.png", pano)
    # geometric error: our i->ref vs ground truth i->ref (mean corner displacement, px)
    ref = info["reference"]
    Gs_sh = [Gs[i] for i in order]
    corners = np.float32([[0, 0], [900, 0], [900, 600], [0, 600]]).reshape(-1, 1, 2)
    errs = []
    for i, H in Hs.items():
        gt = np.linalg.inv(Gs_sh[ref]) @ Gs_sh[i]
        a = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
        b = cv2.perspectiveTransform(corners, gt).reshape(-1, 2)
        errs.append(np.linalg.norm(a - b, axis=1).mean())
    metrics[f"{n}_images"] = {"connected": info["connected"], "panorama_size": list(info["panorama_size"]),
                              "mean_corner_error_px": round(float(np.mean(errs)), 2),
                              "inliers_per_pair": info["inliers"]}

# ratio-test ablation on one adjacent pair
imgs, _ = make_series(scene, n=2, seed=2)
f1, f2 = detect(imgs[0]), detect(imgs[1])
abl = {}
for ratio in (0.5, 0.6, 0.75, 0.9, 1.0):
    r = match_pair(f1, f2, "sift", ratio)
    abl[str(ratio)] = None if r is None else {"good_matches": r[2], "ransac_inliers": int(r[1].sum()),
                                              "inlier_ratio": round(float(r[1].mean()), 3)}
metrics["ratio_test_ablation"] = abl
r = match_pair(f1, f2, "sift", 0.75)
vis = cv2.drawMatches(imgs[1], f2[0], imgs[0], f1[0], [m for m, ok in zip(r[3], r[1]) if ok][:60],
                      None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
cv2.imwrite(f"{res}/inlier_matches.png", vis)

# blend ablation picture
imgs3, _ = make_series(scene, n=3, seed=3)
cv2.imwrite(f"{res}/panorama_3img_noblend.png", stitch(imgs3, "sift", 0.75, "none")[0])
json.dump(metrics, open(f"{res}/metrics.json", "w"), indent=2)
print(json.dumps(metrics, indent=1))
