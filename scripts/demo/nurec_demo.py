"""Reality View style demo video on top of the NuRec teacher's chase-camera renders (plan B with NuRec as the base).

Per frame: the NuRec render of the fixed chase camera (meta chase[i]), the planned path as a translucent blue ribbon on
the road (the ego trajectory of the next seconds, like Tesla's path), and the ego car. NuRec renders are licensed
data: the video is for local viewing only, never commit or publish it.

  python scripts/demo/nurec_demo.py --scene e8cf41e8 --chase 1 --out demo.mp4 [--fps 10]
"""
import argparse
import json
import os
import subprocess

import cv2
import numpy as np

from realityview import ego_car, paths
from realityview.overlay import path_ribbon

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="e8cf41e8")
ap.add_argument("--chase", type=int, default=1)
ap.add_argument("--out", required=True)
ap.add_argument("--ahead", type=float, default=4.0, help="seconds of planned path drawn")
ap.add_argument("--width", type=float, default=1.7, help="path width (m)")
args = ap.parse_args()

tdir = [os.path.join(paths.WORK, "teacher", x) for x in os.listdir(os.path.join(paths.WORK, "teacher")) if args.scene in x][0]
meta = json.load(open(os.path.join(tdir, "meta.json")))
frames = meta["frames"]
E = [np.array(f["ego2world"]) for f in frames]
f, W, H = meta["chase_f"], meta["chase_w"], meta["chase_h"]
gz = meta.get("ground_z_rig", 0.0) + 0.03
n_ahead = int(args.ahead * meta["hz"])


def path_overlay(img, j, c2rig):
    return path_ribbon(img, E, j, c2rig, f, n_ahead, gz, args.width)


tmp = f"/tmp/nurec_demo_{args.scene}"
os.makedirs(tmp, exist_ok=True)
for x in os.listdir(tmp):
    os.remove(os.path.join(tmp, x))
for j, fr in enumerate(frames):
    ch = fr["chase"][args.chase]
    c2rig = np.array(ch["c2rig"])
    img = cv2.imread(os.path.join(tdir, ch["file"] + ".jpg"))
    img = path_overlay(img, j, c2rig)
    img = ego_car.draw(np.ascontiguousarray(img), c2rig, f, f)
    cv2.imwrite(f"{tmp}/{j:05d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 93])
import imageio_ffmpeg  # noqa: E402
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(meta["hz"]), "-i", f"{tmp}/%05d.jpg",
                "-vf", "minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:vsbmc=1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "19", args.out], check=True)
print(len(frames), "frames ->", args.out)
