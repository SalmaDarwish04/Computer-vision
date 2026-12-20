"""Synthetic dashcam clip generator (day / night) with ground-truth lane lines.

Lane geometry is linear in image space: x(y) = vp_x + k * (y - horizon).
The camera drifts sideways over the clip so lane-departure warnings have something to detect.
"""
import cv2
import numpy as np

W, H = 640, 360
HORIZON = 150
LANE_K = 0.95        # |dx/dy| of each lane line (left = -K, right = +K) at zero lateral offset


def gt_lines(t, n_frames):
    """Ground-truth line params (a, b) for x = a*y + b, per side, at frame t."""
    drift = 85 * np.sin(2 * np.pi * t / n_frames)          # lateral camera drift in px at the bottom
    vpx = W / 2 + 12 * np.sin(2 * np.pi * t / (n_frames * 1.7))
    left = (-LANE_K, vpx + LANE_K * HORIZON + drift)       # x at horizon = vpx + drift*0 ...
    right = (LANE_K, vpx - LANE_K * HORIZON + drift)
    return left, right


def render_frame(t, n_frames, night=False, seed=0):
    rng = np.random.default_rng(seed * 1000 + t)
    img = np.zeros((H, W, 3), np.float32)
    img[:HORIZON] = (200, 170, 130)                         # sky (BGR)
    img[HORIZON:] = (95, 95, 95)                            # asphalt
    cv2.rectangle(img, (0, HORIZON - 25), (W, HORIZON), (70, 110, 70), -1)   # tree line
    left, right = gt_lines(t, n_frames)

    # asphalt texture + a tyre-mark / crack distractor
    img[HORIZON:] += rng.normal(0, 6, (H - HORIZON, W, 1))
    crack_x = int(W * 0.5 + 40 * np.sin(t / 15))
    cv2.line(img, (crack_x, HORIZON + 5), (crack_x + 60, H), (70, 70, 70), 2)

    dash_phase = (t * 0.9) % 10
    for y in range(HORIZON + 4, H):
        d = y - HORIZON
        w = max(1.0, 0.045 * d)
        xl = left[0] * y + left[1]
        xr = right[0] * y + right[1]
        z = 260.0 / d                                       # pseudo depth
        # left: solid yellow, right: dashed white
        cv2.line(img, (int(xl - w), y), (int(xl + w), y), (40, 200, 235), 1)
        if int(z + dash_phase) % 10 < 5:
            cv2.line(img, (int(xr - w), y), (int(xr + w), y), (235, 235, 235), 1)
    # a lead vehicle in the lane
    cx = int((left[0] * 260 + left[1] + right[0] * 260 + right[1]) / 2)
    cv2.rectangle(img, (cx - 38, 225), (cx + 38, 268), (40, 40, 160), -1)
    cv2.rectangle(img, (cx - 30, 232), (cx + 30, 246), (30, 30, 30), -1)

    if night:
        img *= 0.22
        glow = np.zeros_like(img)
        cv2.circle(glow, (W // 2, int(H * 0.8)), 220, (60, 60, 60), -1)
        img += cv2.GaussianBlur(glow, (0, 0), 70)
        img += rng.normal(0, 7, img.shape)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return np.clip(img, 0, 255).astype(np.uint8)


def render_clip(n_frames=90, night=False, seed=0):
    return [render_frame(t, n_frames, night, seed) for t in range(n_frames)]
