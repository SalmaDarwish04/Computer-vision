"""A small, readable image signal processor (ISP): RAW Bayer -> displayable sRGB.

Stages (matching Lab 9):  0 RAW mosaic -> 1 black-level -> 2 demosaic -> 3 white balance -> 4 gamma
Everything is implemented with NumPy / OpenCV filters so each step can be inspected."""
import cv2
import numpy as np

BLACK, WHITE = 64.0, 1023.0           # 10-bit sensor
STAGE_NAMES = ["0. RAW Bayer mosaic", "1. Black-level + normalise", "2. Demosaic (bilinear)",
               "3. White balance (gray-world)", "4. Gamma (sRGB)"]
SENSOR_GAINS = np.array([0.55, 1.0, 0.70])      # R,G,B sensitivity under a warm illuminant


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def simulate_raw(bgr, seed=0, noise=0.004):
    """Turn a normal image into a RGGB RAW frame (what a sensor would record)."""
    rng = np.random.default_rng(seed)
    h, w = bgr.shape[:2]
    h, w = h - h % 2, w - w % 2
    lin = srgb_to_linear(bgr[:h, :w, ::-1].astype(np.float32) / 255.0) * SENSOR_GAINS * 0.9  # RGB
    mosaic = np.zeros((h, w), np.float32)
    mosaic[0::2, 0::2] = lin[0::2, 0::2, 0]       # R
    mosaic[0::2, 1::2] = lin[0::2, 1::2, 1]       # G
    mosaic[1::2, 0::2] = lin[1::2, 0::2, 1]       # G
    mosaic[1::2, 1::2] = lin[1::2, 1::2, 2]       # B
    mosaic = mosaic + rng.normal(0, noise, mosaic.shape) * np.sqrt(np.maximum(mosaic, 0.02))
    raw = BLACK + np.clip(mosaic, 0, 1) * (WHITE - BLACK)
    return np.clip(np.round(raw), 0, WHITE).astype(np.uint16)


def black_level(raw):
    return np.clip((raw.astype(np.float32) - BLACK) / (WHITE - BLACK), 0, 1)


def demosaic_bilinear(m):
    """Bilinear demosaic of an RGGB mosaic (float 0..1) -> RGB float image."""
    h, w = m.shape
    r = np.zeros_like(m); g = np.zeros_like(m); b = np.zeros_like(m)
    r[0::2, 0::2] = m[0::2, 0::2]
    g[0::2, 1::2] = m[0::2, 1::2]; g[1::2, 0::2] = m[1::2, 0::2]
    b[1::2, 1::2] = m[1::2, 1::2]
    k_rb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4
    k_g = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4
    f = lambda x, k: cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT)
    return np.dstack([f(r, k_rb), f(g, k_g), f(b, k_rb)])


def white_balance_gray_world(rgb):
    means = rgb.reshape(-1, 3).mean(axis=0)
    gains = means[1] / np.maximum(means, 1e-6)
    return np.clip(rgb * gains, 0, 1), gains


def to_display(rgb_float):
    return np.clip(rgb_float[..., ::-1] * 255 + 0.5, 0, 255).astype(np.uint8)     # RGB -> BGR uint8


def run_isp(raw):
    """Return list of (name, BGR uint8 image) for each stage, plus the final float sRGB image."""
    stages = []
    vis_raw = np.clip((raw.astype(np.float32) - BLACK) / (WHITE - BLACK), 0, 1)
    stages.append((STAGE_NAMES[0], to_display(np.dstack([vis_raw] * 3))))
    norm = black_level(raw)
    lin_mosaic_view = np.dstack([norm] * 3)
    stages.append((STAGE_NAMES[1], to_display(lin_mosaic_view)))
    rgb = demosaic_bilinear(norm)
    stages.append((STAGE_NAMES[2], to_display(np.clip(rgb, 0, 1))))   # linear + uncorrected: dark, strong colour cast
    rgb_wb, gains = white_balance_gray_world(rgb)
    stages.append((STAGE_NAMES[3], to_display(rgb_wb)))
    final = linear_to_srgb(rgb_wb)
    stages.append((STAGE_NAMES[4], to_display(final)))
    return stages, final, gains


def psnr_float(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)
