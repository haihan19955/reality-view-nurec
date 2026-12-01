"""Reality View style overlays drawn on top of a rendered / generated frame (the ego car is in ego_car.py)."""
import cv2
import numpy as np


def path_ribbon(img, E, j, c2rig, f, n_ahead, ground_z, width=1.7, color=(255, 140, 30), alpha=0.45):
    """Planned path as a translucent ribbon on the road: the ego positions of frames j .. j + n_ahead (E: list of
    ego->world 4x4 numpy), drawn in the camera c2rig (rig frame, OpenCV axes, focal f, principal point at the center)
    of frame j. color is BGR (Tesla-like blue)."""
    H, W = img.shape[:2]
    w2c = np.linalg.inv(E[j] @ np.asarray(c2rig))
    left, right = [], []
    for k in range(j, min(j + n_ahead, len(E))):
        for side, lst in ((1, left), (-1, right)):
            p = E[k] @ np.array([1.5, side * width / 2, ground_z, 1.0])      # from just ahead of the rear axle
            lst.append((w2c @ p)[:3])
    if len(left) < 2:
        return img
    ov = img.copy()
    for a in range(len(left) - 1):
        quad = [left[a], left[a + 1], right[a + 1], right[a]]
        if min(q[2] for q in quad) < 0.5:
            continue
        uv = np.array([[q[0] / q[2] * f + W / 2, q[1] / q[2] * f + H / 2] for q in quad], np.int32)
        cv2.fillConvexPoly(ov, uv, color)
    return cv2.addWeighted(ov, alpha, img, 1 - alpha, 0)
