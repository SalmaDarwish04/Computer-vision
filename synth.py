"""Synthetic overhead photos: coins + a red reference disc of known size on a plain table."""
import json
import os
import cv2
import numpy as np

CFG = json.load(open(os.path.join(os.path.dirname(__file__), "denominations.json")))


def make_photo(seed, size=(1000, 750), px_per_mm=None):
    rng = np.random.default_rng(seed)
    W, H = size
    ppm = px_per_mm or rng.uniform(4.0, 5.0)            # camera distance varies per photo
    img = np.full((H, W, 3), (205, 215, 220), np.float32)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    placed, truth = [], []

    def free(x, y, r):
        return all(np.hypot(x - px, y - py) > r + pr + 12 for px, py, pr in placed)

    def place(r):
        for _ in range(500):
            x, y = rng.uniform(r + 10, W - r - 10), rng.uniform(r + 10, H - r - 10)
            if free(x, y, r):
                placed.append((x, y, r)); return x, y
        raise RuntimeError("could not place")

    rr = CFG["reference_diameter_mm"] / 2 * ppm
    x, y = place(rr)
    cv2.circle(img, (int(x), int(y)), int(round(rr)), (40, 40, 210), -1)      # red reference disc
    for _ in range(int(rng.integers(5, 13))):
        c = CFG["coins"][int(rng.integers(len(CFG["coins"])))]
        r = c["diameter_mm"] / 2 * ppm
        x, y = place(r)
        gold = (70, 150, 200) if c["value_egp"] >= 1 else (160, 165, 170)
        cv2.circle(img, (int(x + 3), int(y + 4)), int(r), (150, 160, 165), -1)  # shadow
        cv2.circle(img, (int(x), int(y)), int(round(r)), gold, -1)
        cv2.circle(img, (int(x), int(y)), int(r * 0.82), tuple(int(v * 0.9) for v in gold), 2)
        cv2.putText(img, str(int(c["value_egp"] * 100) if c["value_egp"] < 1 else 1),
                    (int(x - r * 0.3), int(y + r * 0.25)), cv2.FONT_HERSHEY_SIMPLEX,
                    r / 28, tuple(int(v * 0.7) for v in gold), 2, cv2.LINE_AA)
        truth.append(c["name"])
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return np.clip(img, 0, 255).astype(np.uint8), truth
