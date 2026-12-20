"""Classical lane detector: gray+blur -> Canny -> trapezoid ROI -> HoughLinesP ->
slope-based left/right split -> length-weighted line fit -> EMA temporal smoothing."""
import cv2
import numpy as np


class LaneDetector:
    def __init__(self, width, height, horizon_frac=0.40, alpha=0.25, max_hold=8):
        self.w, self.h = width, height
        self.y_top = int(height * horizon_frac) + 25
        self.alpha, self.max_hold = alpha, max_hold
        self.state = {"L": None, "R": None}      # smoothed (a, b) with x = a*y + b
        self.missed = {"L": 0, "R": 0}
        w, h, yt = width, height, self.y_top
        self.roi = np.array([[(0, h), (int(w * 0.40), yt), (int(w * 0.60), yt), (w, h)]], np.int32)

    def edges(self, frame):
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)          # helps night footage
        med = float(np.median(gray[self.y_top:]))
        lo, hi = int(max(10, 0.66 * med)), int(max(40, 1.33 * med))
        e = cv2.Canny(gray, lo, hi)
        mask = np.zeros_like(e)
        cv2.fillPoly(mask, self.roi, 255)
        return cv2.bitwise_and(e, mask)

    def _fit(self, segs):
        """Length-weighted least squares of x = a*y + b over segment endpoints."""
        ys, xs, ws = [], [], []
        for x1, y1, x2, y2 in segs:
            L = np.hypot(x2 - x1, y2 - y1)
            ys += [y1, y2]; xs += [x1, x2]; ws += [L, L]
        if len(ys) < 4:
            return None
        a, b = np.polyfit(ys, xs, 1, w=np.sqrt(ws))
        return float(a), float(b)

    def detect(self, frame):
        e = self.edges(frame)
        lines = cv2.HoughLinesP(e, 1, np.pi / 180, threshold=18, minLineLength=18, maxLineGap=60)
        side = {"L": [], "R": []}
        if lines is not None:
            for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
                if y2 == y1:
                    continue
                dxdy = (x2 - x1) / (y2 - y1)
                if abs(dxdy) < 0.6 or abs(dxdy) > 3.0:   # reject near-vertical / near-horizontal
                    continue
                mid = (x1 + x2) / 2
                if dxdy < 0 and mid < self.w / 2:
                    side["L"].append((x1, y1, x2, y2))
                elif dxdy > 0 and mid > self.w / 2:
                    side["R"].append((x1, y1, x2, y2))
        found = {}
        for k in "LR":
            fit = self._fit(side[k])
            found[k] = fit is not None
            if fit is not None:
                prev = self.state[k]
                self.state[k] = fit if prev is None else tuple(
                    self.alpha * np.array(fit) + (1 - self.alpha) * np.array(prev))
                self.missed[k] = 0
            else:
                self.missed[k] += 1
                if self.missed[k] > self.max_hold:
                    self.state[k] = None
        return {"L": self.state["L"], "R": self.state["R"], "raw_found": found, "edges": e}

    def x_at(self, params, y):
        return None if params is None else params[0] * y + params[1]

    def departure(self, result, lane_width_m=3.5):
        """Signed lateral offset of the car from lane centre in metres (+ = right of centre)."""
        y = self.h - 1
        xl, xr = self.x_at(result["L"], y), self.x_at(result["R"], y)
        if xl is None or xr is None or xr <= xl:
            return None
        return ((self.w / 2) - (xl + xr) / 2) * lane_width_m / (xr - xl)

    def draw(self, frame, result, warn_m=0.6):
        out = frame.copy()
        y0, y1 = self.y_top, self.h - 1
        pts = []
        for k, colr in (("L", (0, 255, 255)), ("R", (255, 255, 0))):
            p = result[k]
            if p is not None:
                a = (int(self.x_at(p, y1)), y1); b = (int(self.x_at(p, y0)), y0)
                cv2.line(out, a, b, colr, 4)
                pts.append((a, b))
        if len(pts) == 2:
            poly = np.array([pts[0][0], pts[0][1], pts[1][1], pts[1][0]], np.int32)
            ov = out.copy(); cv2.fillPoly(ov, [poly], (0, 200, 0))
            out = cv2.addWeighted(ov, 0.3, out, 0.7, 0)
        off = self.departure(result)
        if off is not None:
            txt = f"offset {off:+.2f} m"
            warn = abs(off) > warn_m
            if warn:
                txt += "  LANE DEPARTURE!"
            cv2.putText(out, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(out, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255) if warn else (255, 255, 255), 2)
        return out
