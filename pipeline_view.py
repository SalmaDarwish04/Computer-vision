"""Gradio-independent glue used by the web app (and tested without it)."""
import cv2
import numpy as np
from isp_demo.isp import simulate_raw, run_isp, STAGE_NAMES


def render_stage(img_bgr, stage, max_side=900):
    """img_bgr: any normal photo (simulated into RAW first). Returns (BGR image, caption)."""
    h, w = img_bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        img_bgr = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    raw = simulate_raw(img_bgr)
    stages, final, gains = run_isp(raw)
    stage = int(np.clip(stage, 0, len(stages) - 1))
    cap = STAGE_NAMES[stage]
    if stage >= 3:
        cap += f"   (gains R={gains[0]:.2f} G={gains[1]:.2f} B={gains[2]:.2f})"
    return stages[stage][1], cap
