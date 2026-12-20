"""Measure produce in mm from one photo using a reference card on the table plane.

1. (optional) undistort with calibration.npz
2. find the blue reference card (known 85.6 x 54 mm) -> plane homography image -> mm
3. rectify the table to a metric top-down view
4. segment produce (Otsu, with card/invalid pixels masked out)
5. measure each blob with a min-area rectangle -> length/width in mm + colour label"""
import argparse
import os
import cv2
import numpy as np
from utils import order_points, put_label

CARD_MM = (85.6, 54.0)
PPM = 4.0                       # rectified resolution: px per mm


def find_card(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (95, 120, 60), (130, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise RuntimeError("reference card not found")
    c = max(cnts, key=cv2.contourArea)
    approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
    quad = approx.reshape(-1, 2) if len(approx) == 4 else cv2.boxPoints(cv2.minAreaRect(c))
    return order_points(quad), m


def rectify(img, corners, limit_mm=(-350, 450)):
    """Warp so that 1 px = 1/PPM mm, origin at the card's top-left corner (x right, y down)."""
    q = corners
    long_first = np.linalg.norm(q[1] - q[0]) >= np.linalg.norm(q[2] - q[1])
    w, h = CARD_MM if long_first else CARD_MM[::-1]
    card_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    H_img2mm = cv2.getPerspectiveTransform(q, card_pts)
    ih, iw = img.shape[:2]
    ic = np.float32([[0, 0], [iw, 0], [iw, ih], [0, ih]]).reshape(-1, 1, 2)
    mm = cv2.perspectiveTransform(ic, H_img2mm).reshape(-1, 2)
    x0, y0 = np.clip(mm.min(axis=0), *limit_mm)
    x1, y1 = np.clip(mm.max(axis=0), *limit_mm)
    S = np.array([[PPM, 0, -x0 * PPM], [0, PPM, -y0 * PPM], [0, 0, 1]])
    size = (int((x1 - x0) * PPM), int((y1 - y0) * PPM))
    M = S @ H_img2mm
    top = cv2.warpPerspective(img, M, size)
    valid = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), M, size, flags=cv2.INTER_NEAREST)
    return top, valid, (float(x0), float(y0)), (card_pts, w, h)


def px0(x, y, x0, y0):
    return (int((x - x0) * PPM), int((y - y0) * PPM))


def segment_on_table(top, valid, origin, card_dims):
    """Produce = pixels enclosed by the table surface that are neither table-coloured nor card."""
    x0, y0 = origin
    _, w, h = card_dims
    hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
    card = cv2.inRange(hsv, (95, 120, 60), (130, 255, 255))
    # the printed card also has white/black artwork: mask the whole card rectangle (+3 mm margin)
    cv2.rectangle(card, px0(-3, -3, x0, y0), px0(w + 3, h + 3, x0, y0), 255, -1)
    # table colour: median of a ring 6-18 mm outside the card
    ring = np.zeros(card.shape, np.uint8)
    px = lambda x, y: (int((x - x0) * PPM), int((y - y0) * PPM))
    cv2.rectangle(ring, px(-18, -18), px(w + 18, h + 18), 255, -1)
    cv2.rectangle(ring, px(-6, -6), px(w + 6, h + 6), 0, -1)
    ring &= valid
    table_col = np.median(top[ring > 0], axis=0)
    dist = np.linalg.norm(top.astype(np.float32) - table_col, axis=2)
    table = ((dist < 30) & (valid > 0)).astype(np.uint8) * 255
    table = cv2.morphologyEx(table, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(table)
    # largest component that touches the ring = the table
    ids = np.unique(lab[ring > 0]); ids = ids[ids > 0]
    best = max(ids, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    table = (lab == best).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(table, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    work = np.zeros_like(table)
    cv2.drawContours(work, cnts, -1, 255, -1)
    work = cv2.erode(work, np.ones((5, 5), np.uint8))
    fg = ((work > 0) & (table == 0) & (card == 0)).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return fg, hsv


def measure(img, calib=None):
    if calib is not None:
        img = cv2.undistort(img, calib["K"], calib["dist"])
    corners, _ = find_card(img)
    top, valid, origin, card_dims = rectify(img, corners)
    fg, hsv = segment_on_table(top, valid, origin, card_dims)
    x0, y0 = origin
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    items = []
    for c in cnts:
        if cv2.contourArea(c) < (8 * PPM) ** 2:           # ignore blobs < ~8x8 mm
            continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        major, minor = max(w, h) / PPM, min(w, h) / PPM
        m = np.zeros(fg.shape, np.uint8); cv2.drawContours(m, [c], -1, 255, -1)
        hue = float(cv2.mean(hsv, m)[0])
        color = "red" if (hue < 6 or hue > 165) else "brown"      # tune thresholds for your produce
        size = "large" if major > 55 else "medium" if major > 38 else "small"
        items.append({"x_mm": cx / PPM + x0, "y_mm": cy / PPM + y0, "major_mm": major,
                      "minor_mm": minor, "color": color, "grade": f"{size}/{color}",
                      "box": cv2.boxPoints(((cx, cy), (w, h), ang))})
    return items, top


def annotate(top, items):
    out = top.copy()
    for it in items:
        cv2.polylines(out, [it["box"].astype(np.int32)], True, (0, 255, 0), 2)
        p = it["box"].min(axis=0).astype(int)
        cv2.putText(out, f"{it['major_mm']:.0f}x{it['minor_mm']:.0f}mm", (p[0], max(15, p[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--img", required=True); ap.add_argument("--calib")
    ap.add_argument("--out", default="results/fruit_sizer/out.png")
    a = ap.parse_args()
    calib = dict(np.load(a.calib)) if a.calib else None
    items, top = measure(cv2.imread(a.img), calib)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cv2.imwrite(a.out, annotate(top, items))
    for it in items:
        print(f"{it['grade']:>14}: {it['major_mm']:.1f} x {it['minor_mm']:.1f} mm")


if __name__ == "__main__":
    main()
