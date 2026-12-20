"""One-time camera calibration from chessboard photos (Zhang's method via OpenCV).

    python -m fruit_sizer.calibrate --images "calib/*.jpg" --cols 9 --rows 6 --square-mm 25
    python -m fruit_sizer.calibrate --demo          # self-test on synthetic chessboard views
"""
import argparse
import glob
import cv2
import numpy as np


def calibrate(images, cols, rows, square_mm):
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    obj, img = [], []
    size = None
    for im in images:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        size = g.shape[::-1]
        ok, c = cv2.findChessboardCorners(g, (cols, rows))
        if ok:
            c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1),
                                 (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4))
            obj.append(objp); img.append(c)
    if len(obj) < 5:
        raise RuntimeError(f"only {len(obj)} usable views; need >= 5")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None)
    return rms, K, dist, len(obj)


def synthetic_views(n=14, cols=9, rows=6, square=25, seed=0):
    """Render chessboard views with known intrinsics (no lens distortion) for the self-test."""
    from fruit_sizer.synth import K, IMG_SIZE
    rng = np.random.default_rng(seed)
    sq = 40
    board = np.full(((rows + 1) * sq + 2 * sq, (cols + 1) * sq + 2 * sq, 3), 255, np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                x, y = sq + c * sq, sq + r * sq
                cv2.rectangle(board, (x, y), (x + sq, y + sq), (0, 0, 0), -1)
    views = []
    for _ in range(n):
        rvec = np.array([np.pi + rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(-0.4, 0.4)])
        R, _ = cv2.Rodrigues(rvec)
        t = np.array([rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(350, 500)])
        # board px -> mm: (px - sq) / sq * square, origin at the first inner corner offset
        S = np.array([[square / sq, 0, -(sq + sq) * square / sq - (cols / 2) * square],
                      [0, square / sq, -(sq + sq) * square / sq - (rows / 2) * square], [0, 0, 1]])
        H = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ S
        views.append(cv2.warpPerspective(board, H, IMG_SIZE, borderValue=(128, 128, 128)))
    return views


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images"); ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6); ap.add_argument("--square-mm", type=float, default=25)
    ap.add_argument("--out", default="calibration.npz"); ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        from fruit_sizer.synth import K as K_true
        rms, K, dist, n = calibrate(synthetic_views(), 9, 6, 25)
        print(f"views used: {n}  RMS reprojection error: {rms:.3f} px")
        print(f"fx estimated {K[0,0]:.1f} (true {K_true[0,0]:.1f}), fy {K[1,1]:.1f}, "
              f"cx {K[0,2]:.1f} (true {K_true[0,2]:.1f}), cy {K[1,2]:.1f} (true {K_true[1,2]:.1f})")
        return
    ims = [cv2.imread(p) for p in sorted(glob.glob(a.images))]
    rms, K, dist, n = calibrate(ims, a.cols, a.rows, a.square_mm)
    np.savez(a.out, K=K, dist=dist, rms=rms)
    print(f"{n} views, RMS reprojection error {rms:.3f} px -> {a.out}")


if __name__ == "__main__":
    main()
