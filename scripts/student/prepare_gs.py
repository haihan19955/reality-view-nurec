"""v0.3 conditioning of the video student, from one ReconDrive pass per frame (our stand-in for Tesla's shared vision
encoder: one network gives the camera features, the depth and the 3D Gaussians):

    python scripts/student/prepare_gs.py [--scenes id,...] [--force] [--preview DIR]

Per scene it writes to student_cache/<scene>/
    rd.npy            [N, 6, 112, 1024] fp16  multi-view ReconDrive tokens of the 6 rig cameras (train.py --feat rd)
    lat/g<i>_<k>.pt   [16, 3, 60, 104] bf16   TAEHV latent of the Gaussian warp of camera i, frames k..k+8
    lat/n<i>_<k>.pt   [4, 3, 60, 104]  bf16   its coverage mask packed as in Wan I2V
    gs_done
The warp is the static scene as ReconDrive Gaussians of the last 4 keyframes (moving objects removed) plus textured
track-box proxies of the vehicles (realityview/tracks.py, with ReconDrive depth instead of DA3). There is no point-cloud
fill: what no Gaussian covers is a hole, which the student paints (the warp only aligns, it is never pasted). It is
encoded with TAEHV, the encoder the live viewer uses, so training and inference see the same latents.
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

from realityview import paths
from realityview.condition import GsCondition
from realityview.warp import pack_mask

ap = argparse.ArgumentParser()
ap.add_argument("--teacher", default=os.path.join(paths.WORK, "teacher"))
ap.add_argument("--cache", default=os.path.join(paths.WORK, "student_cache"))
ap.add_argument("--scenes", default="")
ap.add_argument("--force", action="store_true")
ap.add_argument("--preview", default="", help="write a contact sheet of a few warps per scene into this folder")
args = ap.parse_args()
dev = "cuda"


def main():
    sys.path.insert(0, paths.model("taehv"))
    from taehv import TAEHV
    tae = TAEHV(paths.model("taehv", "taew2_1.pth")).to(dev).half().eval()
    for d in sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.teacher, "*", "meta.json"))):
        if args.scenes and not any(s in d for s in args.scenes.split(",")):
            continue
        meta = json.load(open(os.path.join(d, "meta.json")))
        cdir = os.path.join(args.cache, meta["scene"])
        if not os.path.exists(os.path.join(cdir, "index.json")):
            print("no cache yet (run prepare.py first):", meta["scene"]); continue
        if os.path.exists(os.path.join(cdir, "gs_done")) and not args.force:
            print("skip", meta["scene"]); continue
        idx = json.load(open(os.path.join(cdir, "index.json")))
        t0 = time.time()
        frames = meta["frames"]
        N = len(frames)

        # 1. one ReconDrive pass per frame: camera tokens, depth (for the vehicle proxies), Gaussians on keyframes
        cond = GsCondition(d, meta, dev, log=lambda s: None)
        tracks = cond.tracks
        t1 = time.time()

        # 2. render every camera of every frame (frame-major: the proxies of frame j are built once, for all cameras)
        C = len(meta["chase"])
        H, W = meta["chase_h"], meta["chase_w"]
        img = np.zeros((C, N, H, W, 3), np.uint8)
        msk = np.zeros((C, N, H, W), bool)
        cover = []
        for j in range(N):
            for ci in range(C):
                g, m, _ = cond.warp(j, frames[j]["chase"][ci]["c2rig"])
                img[ci, j] = g.cpu().numpy(); msk[ci, j] = m.cpu().numpy()
                cover.append(float(m.float().mean()))
        t2 = time.time()
        feats = cond.tokens
        cond = None
        torch.cuda.empty_cache()

        # 3. latents of every training chunk
        n = 0
        with torch.no_grad():
            for ci, s in idx["chunks"]:
                x = torch.from_numpy(img[ci, s:s + idx["chunk"]]).to(dev).permute(0, 3, 1, 2)[None].half() / 255
                z = tae.encode_video(x, show_progress_bar=False).transpose(1, 2)[0]        # 16, 3, 60, 104
                torch.save(z.bfloat16().cpu().clone(), os.path.join(cdir, "lat", f"g{ci}_{s:04d}.pt"))
                torch.save(pack_mask(msk[ci, s:s + idx["chunk"]]).bfloat16(), os.path.join(cdir, "lat", f"n{ci}_{s:04d}.pt"))
                n += 1
        np.save(os.path.join(cdir, "rd.npy"), feats)
        open(os.path.join(cdir, "gs_done"), "w").write("ok")
        if args.preview:
            os.makedirs(args.preview, exist_ok=True)
            rows = [np.hstack([cv2.resize(img[ci, j], (W // 2, H // 2)) for j in (20, 100, 180) if j < N]) for ci in (0, 1, 2, 5)]
            cv2.imwrite(os.path.join(args.preview, meta["scene"][7:15] + ".jpg"), np.vstack(rows)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"done {meta['scene']} recondrive {t1 - t0:.0f}s render {t2 - t1:.0f}s latents {n} {time.time() - t2:.0f}s  "
              f"coverage {np.mean(cover):.3f}  tracks {'yes' if tracks else 'no'}", flush=True)


if __name__ == "__main__":
    main()
