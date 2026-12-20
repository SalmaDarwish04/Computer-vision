"""Egyptian coin counter: red reference disc -> mm/px scale -> HoughCircles -> diameter binning."""
import argparse
import json
import os
import cv2
import numpy as np
from utils import put_label

CFG = json.load(open(os.path.join(os.path.dirname(__file__), "denominations.json")))


def find_reference(img):
    """Locate the red reference disc by colour. Returns (cx, cy, radius_px)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 120, 80), (10, 255, 255)) | cv2.inRange(hsv, (170, 120, 80), (180, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise RuntimeError("reference disc not found")
    (x, y), r = cv2.minEnclosingCircle(max(cnts, key=cv2.contourArea))
    return x, y, r


def classify(diam_mm):
    coins = CFG["coins"]
    best = min(coins, key=lambda c: abs(c["diameter_mm"] - diam_mm))
    return best


def count_coins(img):
    rx, ry, rr = find_reference(img)
    px_per_mm = (2 * rr) / CFG["reference_diameter_mm"]
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (7, 7), 1.5)
    min_r = int(CFG["coins"][0]["diameter_mm"] / 2 * px_per_mm * 0.8)
    max_r = int(CFG["coins"][-1]["diameter_mm"] / 2 * px_per_mm * 1.2)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min_r * 1.6,
                               param1=100, param2=28, minRadius=min_r, maxRadius=max_r)
    found = []
    if circles is not None:
        for x, y, r in np.asarray(circles).reshape(-1, 3):
            if np.hypot(x - rx, y - ry) < rr:         # skip the reference disc itself
                continue
            diam_mm = 2 * r / px_per_mm
            found.append({"x": float(x), "y": float(y), "r": float(r),
                          "diameter_mm": float(diam_mm), "coin": classify(diam_mm)})
    return found, px_per_mm, (rx, ry, rr)


def annotate(img, found, ref):
    out = img.copy()
    cv2.circle(out, (int(ref[0]), int(ref[1])), int(ref[2]), (255, 0, 0), 3)
    for f in found:
        cv2.circle(out, (int(f["x"]), int(f["y"])), int(f["r"]), (0, 200, 0), 3)
        cv2.putText(out, f["coin"]["name"].split()[0], (int(f["x"] - 18), int(f["y"] + 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    total = sum(f["coin"]["value_egp"] for f in found)
    put_label(out, f"{len(found)} coins = {total:.2f} EGP")
    return out, total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--img", required=True)
    ap.add_argument("--out", default="results/coin_counter/out.png")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    img = cv2.imread(a.img)
    found, ppm, ref = count_coins(img)
    out, total = annotate(img, found, ref)
    cv2.imwrite(a.out, out)
    print(f"{len(found)} coins, total {total:.2f} EGP ({ppm:.2f} px/mm) -> {a.out}")


if __name__ == "__main__":
    main()
