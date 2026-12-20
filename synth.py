"""Synthetic fixed-camera junction approach: 3 lanes, perspective scaling, 4 vehicle classes.

Ground truth includes class, lane, true speed (km/h) and the frame each vehicle crosses the count line."""
import cv2
import numpy as np

W, H, FPS = 640, 480, 25
LINE_Y = 340
PPM0 = 6.0                                   # px per metre at scale 1.0
SIZES = {"motorcycle": (14, 30), "car": (32, 56), "truck": (44, 96), "bus": (42, 132)}   # (w, h) at scale 1
COLORS = {"motorcycle": [(30, 30, 30), (40, 40, 180)], "car": [(200, 200, 200), (40, 40, 190), (170, 90, 30), (50, 170, 220)],
          "truck": [(70, 120, 160), (90, 90, 90)], "bus": [(40, 150, 60), (30, 160, 200)]}
SPEED_KMH = {"motorcycle": (45, 70), "car": (35, 70), "truck": (30, 55), "bus": (25, 45)}
LANES = [-1.0, 0.0, 1.0]


def scale(y):
    return 0.55 + 0.9 * y / H


def lane_x(lane, y):
    return W / 2 + LANES[lane] * 120 * scale(y) * 1.0


def background():
    img = np.full((H, W, 3), (100, 105, 105), np.uint8)
    img[:110] = (205, 175, 140)
    for lane in (-1.5, -0.5, 0.5, 1.5):
        pts = [(int(W / 2 + lane * 120 * scale(y)), y) for y in range(110, H, 4)]
        cv2.polylines(img, [np.array(pts, np.int32)], False, (225, 225, 225), 2)
    cv2.rectangle(img, (0, 110), (int(W * 0.12), H), (70, 110, 70), -1)
    cv2.rectangle(img, (int(W * 0.88), 110), (W, H), (70, 110, 70), -1)
    return img


def draw_vehicle(img, cls, cx, cy, col, s):
    w, h = SIZES[cls][0] * s, SIZES[cls][1] * s
    x0, y0, x1, y1 = int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)
    cv2.rectangle(img, (x0, y0), (x1, y1), col, -1)
    dark = tuple(int(c * 0.5) for c in col)
    cv2.rectangle(img, (x0 + int(w * .12), y1 - int(h * .25)), (x1 - int(w * .12), y1 - int(h * .08)), dark, -1)
    if cls in ("car", "bus"):
        for k in range(1, 3 if cls == "car" else 6):
            yy = y0 + int(h * (0.12 + 0.14 * k))
            cv2.rectangle(img, (x0 + int(w * .15), yy), (x1 - int(w * .15), yy + max(2, int(h * .07))), dark, -1)
    if cls == "truck":
        cv2.rectangle(img, (x0, y0), (x1, y0 + int(h * .3)), tuple(int(c * .7) for c in col), -1)   # cab
        cv2.line(img, (x0, y0 + int(h * .3)), (x1, y0 + int(h * .3)), (20, 20, 20), 1)
    cv2.rectangle(img, (x0, y0), (x1, y1), (15, 15, 15), 1)


def make_clip(n_frames=1500, seed=0):
    rng = np.random.default_rng(seed)
    vehicles, lane_free = [], [60] * 3
    for t in range(60, n_frames - 220):              # warm-up of 60 empty frames
        lane = int(rng.integers(3))
        if t >= lane_free[lane] and rng.random() < 0.05:
            cls = rng.choice(list(SIZES), p=[0.12, 0.58, 0.17, 0.13])
            kmh = rng.uniform(*SPEED_KMH[cls])
            vehicles.append({"cls": str(cls), "lane": lane, "kmh": float(kmh), "t0": t,
                             "color": COLORS[cls][int(rng.integers(len(COLORS[cls])))], "y": 115.0})
            lane_free[lane] = t + 60
    base = background()
    frames, gt = [], []
    for t in range(n_frames):
        img = base.copy()
        for v in vehicles:
            if t < v["t0"]:
                continue
            # advance: world speed -> pixel speed at current depth
            if t > v["t0"]:
                v["y"] += v["kmh"] / 3.6 / FPS * PPM0 * scale(v["y"])
            if "cross" not in v and v["y"] >= LINE_Y:
                v["cross"] = t
            if v["y"] < H + 80:
                draw_vehicle(img, v["cls"], lane_x(v["lane"], v["y"]), v["y"], v["color"], scale(v["y"]))
        img = np.clip(img.astype(np.float32) + np.random.default_rng(seed * 999 + t).normal(0, 2.5, img.shape), 0, 255)
        frames.append(img.astype(np.uint8))
    gt = [{k: v[k] for k in ("cls", "lane", "kmh", "cross")} for v in vehicles if "cross" in v]
    return frames, gt
