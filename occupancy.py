"""Per-bay occupancy from a fixed camera.

calibrate once on an empty-lot frame + bay polygons (bays.json), then for each frame:
  'diff'  : illumination-normalised background difference inside each bay ROI
  'edges' : Canny edge-density change inside each bay ROI vs the empty reference
followed by temporal smoothing (sliding majority vote)."""
import json
import cv2
import numpy as np
from collections import deque


class ParkingMonitor:
    def __init__(self, empty_frame, rois, method="diff", window=9, thresh=None):
        self.rois = [np.array(r, np.int32) for r in rois]
        self.method, self.window = method, window
        self.ref = cv2.GaussianBlur(cv2.cvtColor(empty_frame, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        self.ref_edges = cv2.Canny(self.ref.astype(np.uint8), 60, 140)
        self.masks = []
        for r in self.rois:
            m = np.zeros(self.ref.shape, np.uint8); cv2.fillPoly(m, [r], 255); self.masks.append(m > 0)
        # pixels outside every bay are used to estimate global lighting change
        self.bg_mask = ~np.any(self.masks, axis=0)
        self.thresh = thresh if thresh is not None else (0.12 if method == "diff" else 0.04)
        # diff scores separate cleanly (free ~0.0, occupied >= ~0.25), so 0.12 sits in the gap
        self.hist = [deque(maxlen=window) for _ in self.rois]

    def scores(self, frame):
        g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        if self.method == "diff":
            gain = np.median(g[self.bg_mask]) / max(np.median(self.ref[self.bg_mask]), 1)
            d = np.abs(g / gain - self.ref) > 22
            return [float(d[m].mean()) for m in self.masks]
        e = cv2.Canny(g.astype(np.uint8), 60, 140) > 0
        return [float(abs(e[m].mean() - (self.ref_edges[m] > 0).mean())) for m in self.masks]

    def update(self, frame):
        """Returns (raw_state, smoothed_state, scores) as bool arrays / list."""
        sc = self.scores(frame)
        raw = np.array([s > self.thresh for s in sc])
        for h, v in zip(self.hist, raw):
            h.append(v)
        smooth = np.array([sum(h) * 2 > len(h) for h in self.hist])
        return raw, smooth, sc

    def draw(self, frame, state):
        out = frame.copy()
        for r, occ in zip(self.rois, state):
            cv2.polylines(out, [r], True, (0, 0, 255) if occ else (0, 200, 0), 3)
        free = int((~state).sum())
        cv2.putText(out, f"free {free}/{len(state)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(out, f"free {free}/{len(state)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        return out
