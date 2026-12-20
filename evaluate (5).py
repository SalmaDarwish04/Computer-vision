import json
import cv2
import numpy as np
from utils import ensure_dir, montage, save_gif
from isp_demo.isp import simulate_raw, run_isp, srgb_to_linear, psnr_float
from isp_demo.sample import sample_image

res = ensure_dir("results/isp_demo")
img = sample_image()
raw = simulate_raw(img)
stages, final, gains = run_isp(raw)
truth = img[: raw.shape[0], : raw.shape[1], ::-1].astype(np.float32) / 255.0   # RGB float sRGB

# reference: OpenCV edge-aware demosaic. NOTE: OpenCV names Bayer patterns from the 2nd row/col, so our RGGB mosaic is COLOR_BayerBG2BGR_EA (verified: highest agreement of the 4 codes).
norm = np.clip((raw.astype(np.float32) - 64) / (1023 - 64), 0, 1)
cv_dem = cv2.cvtColor((norm * 65535).astype(np.uint16), cv2.COLOR_BayerBG2BGR_EA)[..., ::-1] / 65535.0
from isp_demo.isp import demosaic_bilinear, white_balance_gray_world, linear_to_srgb
mine_lin = demosaic_bilinear(norm)
def to_final(lin):
    wb, _ = white_balance_gray_world(lin.astype(np.float32)); return linear_to_srgb(wb)
m = {"psnr_final_vs_original_dB": round(float(psnr_float(final, truth)), 2),
     "psnr_bilinear_vs_opencv_EA_demosaic_dB": round(float(psnr_float(to_final(mine_lin), to_final(cv_dem.astype(np.float32)))), 2),
     "gray_world_gains_RGB": [round(float(g), 3) for g in gains]}
json.dump(m, open(f"{res}/metrics.json", "w"), indent=2); print(m)
cv2.imwrite(f"{res}/stages.png", montage([s[1] for s in stages], 260))
cv2.imwrite(f"{res}/original.png", img)
save_gif([s[1] for s in stages] * 1, f"{res}/isp_stages.gif", fps=1.5, width=640)
