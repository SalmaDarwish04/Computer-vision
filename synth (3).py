"""Synthetic 'phone photo of a page' generator with ground-truth corners."""
import cv2
import numpy as np

PAGE_W, PAGE_H = 850, 1100
WORDS = ["vision", "camera", "homography", "kernel", "gradient", "pixel", "corner",
         "contour", "threshold", "feature", "matrix", "edge", "lens", "filter"]


def make_page(rng):
    page = np.full((PAGE_H, PAGE_W, 3), 245, np.uint8)
    cv2.putText(page, "CSE381 Lecture Notes", (60, 100), cv2.FONT_HERSHEY_DUPLEX,
                1.6, (30, 30, 30), 3, cv2.LINE_AA)
    cv2.line(page, (60, 125), (PAGE_W - 60, 125), (60, 60, 60), 3)
    y = 190
    while y < PAGE_H - 80:
        line = " ".join(rng.choice(WORDS, size=int(rng.integers(4, 8))))
        cv2.putText(page, line, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (40, 40, 40), 2, cv2.LINE_AA)
        y += 55
    cv2.rectangle(page, (60, PAGE_H - 260), (360, PAGE_H - 120), (90, 90, 90), 3)
    return page


def make_photo(seed, size=(1280, 960)):
    """Return (photo_bgr, gt_corners TL,TR,BR,BL in photo coordinates)."""
    rng = np.random.default_rng(seed)
    W, H = size
    page = make_page(rng)
    bg = rng.integers(35, 90, size=(1, 1, 3)).astype(np.float32)
    bg = np.tile(bg, (H, W, 1)) + rng.normal(0, 12, (H, W, 1))
    bg = cv2.GaussianBlur(bg, (0, 0), 2)

    src = np.float32([[0, 0], [PAGE_W, 0], [PAGE_W, PAGE_H], [0, PAGE_H]])
    cx, cy = W / 2, H / 2
    scale = rng.uniform(0.62, 0.78) * H / PAGE_H
    ang = np.deg2rad(rng.uniform(-25, 25))
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    pts = (src - [PAGE_W / 2, PAGE_H / 2]) * scale
    pts = pts @ R.T
    pts += rng.uniform(-0.05, 0.05, size=(4, 2)) * [W, H] * [1, 0.6]   # perspective jitter
    pts += [cx, cy]
    pts = np.float32(pts)
    Hm = cv2.getPerspectiveTransform(src, pts)
    warped = cv2.warpPerspective(page, Hm, (W, H))
    mask = cv2.warpPerspective(np.full((PAGE_H, PAGE_W), 255, np.uint8), Hm, (W, H))
    mask = cv2.GaussianBlur(mask, (3, 3), 0)[..., None] / 255.0
    img = warped * mask + bg * (1 - mask)

    # uneven lighting + sensor noise
    gx = np.linspace(rng.uniform(0.6, 1.0), rng.uniform(0.9, 1.15), W)[None, :, None]
    gy = np.linspace(rng.uniform(0.8, 1.05), rng.uniform(0.7, 1.1), H)[:, None, None]
    img = img * gx * gy + rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), pts
