"""Junction vehicle counter: MOG2 + morphology -> blobs -> centroid tracker -> classifier -> line counter.

The classifier here is the classical size-based baseline (perspective-normalised length/width).
It sits behind `classify_track()` so a transfer-learned CNN on the cropped detections can replace it."""
import cv2
import numpy as np
from collections import defaultdict

W, H, FPS = 640, 480, 25
LINE_Y, PPM0 = 340, 6.0


def scale(y):                      # perspective scale known from camera geometry (see README)
    return 0.55 + 0.9 * y / H


def classify_track(feats):
    """feats: list of (w/s, h/s). Median over the track, then simple thresholds."""
    w, h = np.median(np.array(feats), axis=0)
    if w < 24: return "motorcycle"
    if h < 78: return "car"
    if h < 114: return "truck"
    return "bus"


class Track:
    _id = 0
    def __init__(self, c, box):
        Track._id += 1
        self.id, self.pts, self.feats, self.missed = Track._id, [c], [], 0
        self.add_feat(box); self.counted = False; self.cls = None; self.cross_frame = None

    def add_feat(self, box):
        x, y, w, h = box
        s = scale(y + h / 2)
        self.feats.append((w / s, h / s))


class VehicleCounter:
    def __init__(self, line_y=LINE_Y, min_area=250, learn_frames=40):
        self.mog = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=28, detectShadows=False)
        self.tracks, self.line_y, self.min_area = [], line_y, min_area
        self.counts = defaultdict(int); self.events = []; self.speeds = []
        self.frame_no, self.learn_frames = 0, learn_frames
        self.k_open = np.ones((3, 3), np.uint8); self.k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 21))

    def detect(self, frame):
        fg = self.mog.apply(frame)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k_close)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w * h >= self.min_area * scale(y + h / 2) ** 2 and y + h < H - 1:   # ignore blobs cut by the frame bottom
                dets.append(((x + w / 2, y + h / 2), (x, y, w, h)))
        return dets, fg

    def update(self, frame):
        self.frame_no += 1
        dets, fg = self.detect(frame)
        if self.frame_no <= self.learn_frames:
            return fg
        used = set()
        for tr in self.tracks:
            best, bd = None, 1e9
            for i, (c, box) in enumerate(dets):
                d = np.hypot(c[0] - tr.pts[-1][0], c[1] - tr.pts[-1][1])
                if i not in used and d < bd and d < 60 * scale(c[1]):
                    best, bd = i, d
            if best is None:
                tr.missed += 1
            else:
                used.add(best); c, box = dets[best]
                prev = tr.pts[-1]; tr.pts.append(c); tr.missed = 0; tr.add_feat(box)
                if not tr.counted and prev[1] < self.line_y <= c[1]:
                    tr.counted, tr.cls, tr.cross_frame = True, classify_track(tr.feats), self.frame_no
                    self.counts[tr.cls] += 1
                    self.events.append({"cls": tr.cls, "frame": self.frame_no, "x": c[0], "id": tr.id})
                    self.speeds.append(self._speed(tr))
        for i, (c, box) in enumerate(dets):
            if i not in used and c[1] < self.line_y - 20:          # new vehicles enter from the top
                self.tracks.append(Track(c, box))
        self.tracks = [t for t in self.tracks if t.missed < 8]
        return fg

    def _speed(self, tr, n=10):
        """Estimate km/h from the last n centroid displacements using the known ground-plane scale."""
        pts = tr.pts[-n - 1:]
        if len(pts) < 4:
            return None
        m_per_step = [(b[1] - a[1]) / (scale((a[1] + b[1]) / 2) * PPM0) for a, b in zip(pts[:-1], pts[1:])]
        return float(np.median(m_per_step) * FPS * 3.6)

    def draw(self, frame):
        out = frame.copy()
        cv2.line(out, (0, self.line_y), (W, self.line_y), (0, 0, 255), 2)
        for tr in self.tracks:
            if tr.missed == 0:
                x, y = tr.pts[-1]
                col = (0, 255, 0) if tr.counted else (255, 200, 0)
                cv2.circle(out, (int(x), int(y)), 4, col, -1)
                if tr.cls:
                    cv2.putText(out, tr.cls, (int(x) + 8, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        txt = "  ".join(f"{k[:3]}:{v}" for k, v in sorted(self.counts.items()))
        cv2.putText(out, f"total {sum(self.counts.values())}   {txt}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(out, f"total {sum(self.counts.values())}   {txt}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return out
