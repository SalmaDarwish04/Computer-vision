"""Procedural, feature-rich 'landmark' scene + overlapping photo series with ground truth."""
import cv2
import numpy as np


def make_scene(seed=0, size=(3300, 700)):
    rng = np.random.default_rng(seed)
    W, H = size
    low = cv2.resize(rng.random((9, 40, 3)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    img = np.clip(60 + 150 * low, 0, 255).astype(np.uint8)
    for _ in range(430):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        col = tuple(int(c) for c in rng.integers(0, 256, 3))
        k = int(rng.integers(0, 3))
        s = int(rng.integers(12, 70))
        if k == 0:
            cv2.circle(img, (x, y), s // 2, col, -1)
        elif k == 1:
            cv2.rectangle(img, (x, y), (x + s, y + int(s * 0.7)), col, -1)
        else:
            pts = (rng.integers(-s, s, (4, 2)) + [x, y]).astype(np.int32)
            cv2.fillPoly(img, [pts], col)
    for _ in range(65):
        cv2.putText(img, str(int(rng.integers(100, 9999))),
                    (int(rng.integers(0, W - 80)), int(rng.integers(20, H - 10))),
                    cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.6, 1.3)),
                    tuple(int(c) for c in rng.integers(0, 120, 3)), 2, cv2.LINE_AA)
    img = cv2.addWeighted(img, 1.0, cv2.GaussianBlur(img, (0, 0), 1.2), 0.0, 0)
    return img


def make_series(scene, n=3, w=900, h=600, overlap=0.40, seed=0):
    """Photos taken left-to-right with the given overlap, small rotation and exposure change.
    Returns (images, G) where G[i] maps image-i coords -> scene coords."""
    rng = np.random.default_rng(seed)
    step = w * (1 - overlap)
    imgs, Gs = [], []
    for i in range(n):
        ang = np.deg2rad(rng.uniform(-2.0, 2.0))
        tx, ty = 40 + i * step, 40 + rng.uniform(-15, 15)
        c, s = np.cos(ang), np.sin(ang)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        C = np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1]])
        T = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]])
        G = T @ C @ R @ np.linalg.inv(C)
        img = cv2.warpPerspective(scene, np.linalg.inv(G), (w, h))
        img = np.clip(img.astype(np.float32) * rng.uniform(0.9, 1.1) + rng.normal(0, 2, img.shape), 0, 255)
        imgs.append(img.astype(np.uint8)); Gs.append(G)
    return imgs, Gs
