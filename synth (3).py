"""Synthetic fixed-camera car-park clip with ground-truth occupancy per bay."""
import json
import cv2
import numpy as np

W, H = 720, 420
BAY_W, BAY_H = 100, 150
ROWS_Y = [40, 230]
X0 = 40
N_PER_ROW = 6
PALETTE = [(40, 40, 190), (200, 200, 200), (30, 30, 30), (170, 90, 30), (60, 120, 60), (50, 170, 220)]


def bay_rois():
    """List of bay polygons (4 corners each), slightly inset from the painted lines."""
    rois = []
    for y in ROWS_Y:
        for i in range(N_PER_ROW):
            x = X0 + i * (BAY_W + 8)
            rois.append([[x + 8, y + 8], [x + BAY_W - 8, y + 8], [x + BAY_W - 8, y + BAY_H - 8], [x + 8, y + BAY_H - 8]])
    return rois


def empty_lot(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), (110, 110, 110), np.float32) + rng.normal(0, 3, (H, W, 1))
    img = np.clip(img, 0, 255).astype(np.uint8)
    for y in ROWS_Y:
        for i in range(N_PER_ROW + 1):
            x = X0 + i * (BAY_W + 8) - (4 if i else 0)
            cv2.line(img, (x, y), (x, y + BAY_H), (235, 235, 235), 3)
        cv2.line(img, (X0, y + BAY_H), (X0 + N_PER_ROW * (BAY_W + 8), y + BAY_H), (235, 235, 235), 2)
    return img


def draw_car(img, rect, color):
    x, y, w, h = rect
    cv2.rectangle(img, (x + 12, y + 12), (x + w - 12, y + h - 12), color, -1)
    dark = tuple(int(c * 0.45) for c in color)
    cv2.rectangle(img, (x + 20, y + 40), (x + w - 20, y + 62), dark, -1)           # windscreen
    cv2.rectangle(img, (x + 20, y + 98), (x + w - 20, y + 116), dark, -1)          # rear window
    cv2.rectangle(img, (x + 24, y + 66), (x + w - 24, y + 94), tuple(min(255, int(c * 1.2)) for c in color), -1)
    return img


def make_clip(n_frames=360, seed=0):
    """Returns frames, gt (T x n_bays bool), rois, empty reference frame."""
    rng = np.random.default_rng(seed)
    rois = bay_rois(); nb = len(rois)
    state = rng.random(nb) < 0.4
    colors = [PALETTE[int(rng.integers(len(PALETTE)))] for _ in range(nb)]
    base = empty_lot(seed)
    frames, gt = [], []
    for t in range(n_frames):
        for b in range(nb):
            if rng.random() < 1 / 220:                  # a car arrives or leaves on average every ~220 frames
                state[b] = not state[b]; colors[b] = PALETTE[int(rng.integers(len(PALETTE)))]
        img = base.copy()
        for b in range(nb):
            if state[b]:
                x, y = rois[b][0][0] - 8, rois[b][0][1] - 8
                draw_car(img, (x, y, BAY_W, BAY_H), colors[b])
        # a pedestrian-sized blob walking along the aisle (distractor; should not occupy a bay)
        px = int((t * 3.5) % (W + 40)) - 20
        cv2.circle(img, (px, 205), 9, (20, 20, 120), -1)
        gain = 1.0 + 0.12 * np.sin(2 * np.pi * t / n_frames)         # slow daylight drift
        img = np.clip(img.astype(np.float32) * gain + np.random.default_rng(seed * 7919 + t).normal(0, 3, img.shape), 0, 255)
        frames.append(img.astype(np.uint8)); gt.append(state.copy())
    return frames, np.array(gt), rois, base


if __name__ == "__main__":
    json.dump(bay_rois(), open("parking_occupancy/bays.json", "w"))
