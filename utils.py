"""Shared helpers for the Classical Vision Toolkit."""
import os
import cv2
import numpy as np
from PIL import Image


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def order_points(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def resize_to_height(img, h):
    scale = h / img.shape[0]
    return cv2.resize(img, (int(img.shape[1] * scale), h), interpolation=cv2.INTER_AREA)


def to_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def montage(images, height=360, gap=8):
    """Place images side by side at the same height."""
    tiles = [resize_to_height(to_bgr(i), height) for i in images]
    spacer = np.full((height, gap, 3), 255, np.uint8)
    out = tiles[0]
    for t in tiles[1:]:
        out = np.hstack([out, spacer, t])
    return out


def save_gif(frames_bgr, path, fps=10, width=480, colors=32):
    """Write BGR frames as a small animated GIF (light blur + palette quantisation keep noisy
    synthetic frames from bloating the file)."""
    pil = []
    for f in frames_bgr:
        h = int(f.shape[0] * width / f.shape[1])
        small = cv2.resize(to_bgr(f), (width, h), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (3, 3), 0)
        im = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        pil.append(im.quantize(colors=colors, dither=Image.Dither.NONE))
    pil[0].save(path, save_all=True, append_images=pil[1:], duration=int(1000 / fps),
                loop=0, optimize=True)


def put_label(img, text, org=(10, 28), scale=0.7, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
    return img
