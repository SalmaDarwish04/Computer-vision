"""N-image panorama stitcher with automatic ordering.

SIFT/ORB -> kNN + ratio test -> RANSAC homography for every image pair -> choose the best-connected
image as the reference -> BFS to chain homographies -> inverse warping -> feather blending."""
import argparse
import glob
import os
import cv2
import numpy as np
from collections import deque


def detect(img, method="sift"):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    det = cv2.SIFT_create(4000) if method == "sift" else cv2.ORB_create(4000)
    return det.detectAndCompute(gray, None)


def match_pair(f1, f2, method="sift", ratio=0.75, ransac_px=3.0):
    """Return (H mapping image2 -> image1, inlier_mask, n_good, good_matches) or None."""
    (k1, d1), (k2, d2) = f1, f2
    if d1 is None or d2 is None:
        return None
    norm = cv2.NORM_L2 if method == "sift" else cv2.NORM_HAMMING
    knn = cv2.BFMatcher(norm).knnMatch(d2, d1, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < ratio * n.distance] \
        if ratio < 1 else [p[0] for p in knn if len(p) >= 1]
    if len(good) < 8:
        return None
    src = np.float32([k2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
    if H is None:
        return None
    return H, mask.ravel().astype(bool), len(good), good


def build_graph(feats, method, ratio, min_inliers=20):
    n = len(feats)
    edges = {}
    for i in range(n):
        for j in range(i + 1, n):
            r = match_pair(feats[i], feats[j], method, ratio)
            if r is None:
                continue
            H, inl, ngood, _ = r
            if inl.sum() >= min_inliers:
                edges[(i, j)] = (H, int(inl.sum()), ngood)          # H: j -> i
                edges[(j, i)] = (np.linalg.inv(H), int(inl.sum()), ngood)  # i -> j
    return edges


def global_homographies(n, edges):
    """Pick the best-connected image as reference and BFS to get H_i->ref for all images."""
    strength = [sum(v[1] for (a, _), v in edges.items() if a == i) for i in range(n)]
    ref = int(np.argmax(strength))
    # edges[(a, b)] stores the homography mapping image b -> image a.
    Hs = {ref: np.eye(3)}
    q = deque([ref])
    while q:
        u = q.popleft()
        for v in range(n):
            if v not in Hs and (u, v) in edges:
                Hs[v] = Hs[u] @ edges[(u, v)][0]
                q.append(v)
    return ref, Hs


def blend(imgs, Hs, mode="feather"):
    h, w = imgs[0].shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    allc = np.vstack([cv2.perspectiveTransform(corners, Hs[i]) for i in Hs])
    xmin, ymin = np.floor(allc.min(axis=(0, 1))).astype(int)
    xmax, ymax = np.ceil(allc.max(axis=(0, 1))).astype(int)
    T = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], float)
    size = (int(xmax - xmin), int(ymax - ymin))
    acc = np.zeros((size[1], size[0], 3), np.float64)
    wsum = np.zeros((size[1], size[0]), np.float64)
    for i, H in Hs.items():
        im = imgs[i]
        # feather weight: distance to the image border (1 at the edge -> grows to the centre)
        pad = np.pad(np.ones(im.shape[:2], np.uint8), 1)
        wt = cv2.distanceTransform(pad, cv2.DIST_L2, 3)[1:-1, 1:-1].astype(np.float32)
        if mode == "none":
            wt = (wt > 0).astype(np.float32)
        M = T @ H
        warped = cv2.warpPerspective(im, M, size, flags=cv2.INTER_LINEAR)   # inverse warping inside OpenCV
        ww = cv2.warpPerspective(wt, M, size, flags=cv2.INTER_LINEAR)
        if mode == "none":
            ww = (ww > 0.99).astype(np.float32) * (wsum == 0)
        acc += warped.astype(np.float64) * ww[..., None]
        wsum += ww
    out = (acc / np.maximum(wsum, 1e-6)[..., None]).astype(np.uint8)
    return out, T


def stitch(imgs, method="sift", ratio=0.75, blend_mode="feather"):
    feats = [detect(im, method) for im in imgs]
    edges = build_graph(feats, method, ratio)
    ref, Hs = global_homographies(len(imgs), edges)
    if len(Hs) < len(imgs):
        print(f"warning: only {len(Hs)}/{len(imgs)} images could be connected")
    pano, T = blend(imgs, Hs, blend_mode)
    info = {"reference": ref, "inliers": {f"{i}-{j}": v[1] for (i, j), v in edges.items() if i < j},
            "panorama_size": pano.shape[1::-1], "connected": len(Hs)}
    return pano, Hs, info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", nargs="+", help="image files or a folder (any order)")
    ap.add_argument("--method", choices=["sift", "orb"], default="sift")
    ap.add_argument("--ratio", type=float, default=0.75)
    ap.add_argument("--blend", choices=["feather", "none"], default="feather")
    ap.add_argument("--out", default="results/panorama.png")
    a = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(a.images[0], "*"))) if os.path.isdir(a.images[0]) else a.images
    imgs = [cv2.imread(p) for p in paths]
    pano, _, info = stitch(imgs, a.method, a.ratio, a.blend)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    cv2.imwrite(a.out, pano)
    print(info, "->", a.out)


if __name__ == "__main__":
    main()
