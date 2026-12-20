"""Generates a bundled sample photo (colourful procedural scene with fine detail)."""
import cv2
import numpy as np


def sample_image(w=960, h=640, seed=3):
    rng = np.random.default_rng(seed)
    low = cv2.resize(rng.random((6, 9, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    img = np.clip(70 + 160 * low, 0, 255).astype(np.uint8)
    cv2.rectangle(img, (0, int(h * 0.62)), (w, h), (60, 90, 70), -1)
    for _ in range(60):
        x, y, s = int(rng.integers(0, w)), int(rng.integers(0, h)), int(rng.integers(15, 80))
        cv2.circle(img, (x, y), s // 2, tuple(int(c) for c in rng.integers(0, 256, 3)), -1)
    for x in range(0, w, 12):                       # fine stripes: stress-test demosaicing
        cv2.line(img, (x, 40), (x, 160), (240, 240, 240) if (x // 12) % 2 else (20, 20, 20), 1)
    cv2.putText(img, "CSE381 ISP", (60, 330), cv2.FONT_HERSHEY_DUPLEX, 2.4, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.rectangle(img, (w - 260, 330), (w - 60, 430), (128, 128, 128), -1)      # neutral gray patch
    return img
