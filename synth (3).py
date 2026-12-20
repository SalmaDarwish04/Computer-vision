"""Synthetic tilted-camera photos of produce on a table next to a blue reference card.

World plane = table (mm). The camera is a pinhole with known K, so ground-truth sizes in mm are exact."""
import cv2
import numpy as np

K = np.array([[1000.0, 0, 640], [0, 1000.0, 480], [0, 0, 1]])
IMG_SIZE = (1280, 960)
CARD_MM = (85.6, 54.0)          # ISO ID-1 card (credit card / national ID size)
PPM_WORLD = 5                   # px per mm in the top-down texture used for rendering


def pose_homography(rng):
    """Plane(mm)->image homography H = K [r1 r2 t] for a camera ~450 mm above the table, tilted."""
    tilt = np.deg2rad(rng.uniform(8, 25)); yaw = np.deg2rad(rng.uniform(-8, 8))
    rvec = np.array([np.pi + tilt, 0, yaw])        # looking down, then tilted
    R, _ = cv2.Rodrigues(rvec)
    centre = np.array([150.0, 100.0, 0.0])         # look at table centre
    t = -R @ (centre + R.T @ np.array([0, 0, -rng.uniform(430, 520)]))
    H = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return H, R, t


def make_photo(seed, n_items=6):
    rng = np.random.default_rng(seed)
    TW, TH = 300, 200                                              # table size in mm
    tex = np.full((TH * PPM_WORLD, TW * PPM_WORLD, 3), (190, 205, 215), np.uint8)
    tex = np.clip(tex + rng.normal(0, 4, tex.shape), 0, 255).astype(np.uint8)
    gt = []
    # reference card (axis-aligned, long side along x), top-left corner at origin region
    cx0, cy0 = 15, 15
    p0 = (int(cx0 * PPM_WORLD), int(cy0 * PPM_WORLD))
    p1 = (int((cx0 + CARD_MM[0]) * PPM_WORLD), int((cy0 + CARD_MM[1]) * PPM_WORLD))
    cv2.rectangle(tex, p0, p1, (200, 90, 20), -1)                  # blue card (BGR)
    cv2.rectangle(tex, (p0[0] + 20, p0[1] + 20), (p1[0] - 20, p0[1] + 60), (240, 240, 240), -1)
    placed = [(cx0 + CARD_MM[0] / 2, cy0 + CARD_MM[1] / 2, 55)]
    for _ in range(n_items):
        kind = "date" if rng.random() < 0.6 else "tomato"
        if kind == "date":
            a, b = rng.uniform(30, 45), rng.uniform(14, 21); col = (25, 45, 80)
        else:
            a = rng.uniform(45, 68); b = a * rng.uniform(0.88, 1.0); col = (40, 50, 190)
        ang = rng.uniform(0, 180)
        for _ in range(300):
            x, y = rng.uniform(a, TW - a), rng.uniform(a, TH - a)
            if all(np.hypot(x - px, y - py) > a / 2 + pr / 2 + 6 for px, py, pr in placed):
                break
        else:
            continue
        placed.append((x, y, a))
        cv2.ellipse(tex, (int(x * PPM_WORLD), int(y * PPM_WORLD)),
                    (int(a / 2 * PPM_WORLD), int(b / 2 * PPM_WORLD)), ang, 0, 360, col, -1, cv2.LINE_AA)
        gt.append({"kind": kind, "x_mm": x - cx0, "y_mm": (cy0 + CARD_MM[1]) - y,   # card-frame, y down from the card corner nearest the image top-left
                   "major_mm": float(a), "minor_mm": float(b)})
    H, R, t = pose_homography(rng)
    S = np.diag([1 / PPM_WORLD, 1 / PPM_WORLD, 1.0])
    img = cv2.warpPerspective(tex, H @ S, IMG_SIZE, borderValue=(30, 30, 30))
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return img, gt
