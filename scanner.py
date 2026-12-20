"""Automatic document / ID scanner: Canny -> contour corners -> homography -> threshold."""
import argparse
import glob
import os
import cv2
import numpy as np
from PIL import Image
from utils import order_points, ensure_dir, montage


def find_corners(img, work_height=500):
    """Detect the 4 corners of the page. Returns (4,2) float32 in original coordinates."""
    scale = work_height / img.shape[0]
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]
    min_area = 0.15 * small.shape[0] * small.shape[1]
    quad = None
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = approx.reshape(4, 2)
            break
    if quad is None and cnts:                       # fallback: min-area rectangle
        quad = cv2.boxPoints(cv2.minAreaRect(cnts[0]))
    if quad is None:
        raise RuntimeError("no page found")
    return order_points(quad / scale)


def rectify(img, corners):
    tl, tr, br, bl = corners
    w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(img, M, (w, h))


def scan_look(flat):
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 12)


def scan(img, corners=None):
    corners = find_corners(img) if corners is None else order_points(corners)
    flat = rectify(img, corners)
    return corners, flat, scan_look(flat)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--img", help="single photo")
    ap.add_argument("--batch", help="folder of photos -> one multi-page PDF")
    ap.add_argument("--corners", help="manual corners 'x1,y1,x2,y2,x3,y3,x4,y4' (skip auto-detect)")
    ap.add_argument("--out", default="results/scan")
    a = ap.parse_args()
    ensure_dir(os.path.dirname(a.out) or ".")
    if a.img:
        img = cv2.imread(a.img)
        manual = np.float32(a.corners.split(",")).reshape(4, 2) if a.corners else None
        _, flat, bw = scan(img, manual)
        cv2.imwrite(a.out + ".png", bw)
        print("saved", a.out + ".png")
    elif a.batch:
        pages = []
        for p in sorted(glob.glob(os.path.join(a.batch, "*.[jp][pn]g"))):
            try:
                pages.append(Image.fromarray(scan(cv2.imread(p))[2]).convert("L"))
            except RuntimeError:
                print("skipped (no page found):", p)
        pages[0].save(a.out + ".pdf", save_all=True, append_images=pages[1:])
        print(f"saved {len(pages)}-page PDF -> {a.out}.pdf")
    else:
        ap.error("give --img or --batch")


if __name__ == "__main__":
    main()
