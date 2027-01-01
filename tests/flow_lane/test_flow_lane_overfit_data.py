"""images() of test_flow_lane_overfit.py (shared with tests/global_local)."""
import cv2
import numpy as np
import torch

import fnet_common as C


def images(seed=0):
    rng = np.random.default_rng(seed)
    imgs, samples = [], []
    for b, (vx, vy) in enumerate(((360.0, 30.0), (450.0, 45.0))):
        lanes = []
        for xb in (60.0, 330.0, 620.0):
            ys = np.linspace(325, vy + 15, 25)
            t = (325 - ys) / (325 - vy)
            lanes.append(np.stack([xb + (vx - xb) * t + 30 * (b - 0.5) * t * (1 - t), ys], 1))
        s = np.linspace(0.0, 1.0, 20)[:, None]
        lanes.append(np.array([[799.0, 120.0]]) + s * np.array([[vx + 50 - 799.0, vy + 8 - 120.0]]))   # flat side
        lanes.append(np.stack([np.linspace(vx - 30, vx - 8, 10), np.linspace(vy + 45, vy + 10, 10)], 1))  # far, short
        img = (rng.random((640, 1600, 3)) * 40).astype(np.uint8)
        for p in lanes:
            cv2.polylines(img, [np.round(p * 2 * 16).astype(np.int32)], False, (255, 255, 255), 5, cv2.LINE_AA, 4)
        imgs.append(torch.from_numpy(img).permute(2, 0, 1).float() / 255.0)
        samples.append(C.Sample([p.reshape(-1).tolist() for p in lanes]))
    return torch.stack(imgs), samples
