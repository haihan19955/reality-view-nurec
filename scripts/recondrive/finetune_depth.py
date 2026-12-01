"""Fine-tune ReconDrive's depth head on the NuRec lidar, cameras-only at inference (like a production stack: lidar
supervises training, the car runs on cameras).

Why: on the held-out scenes the stock head is off by 1.35-1.87x on the road 5 m ahead (flat-ground geometry and the
lidar agree within 3%) and pulls 20-80 m structure 30-40% too close, so the Gaussian condition of the student is
misaligned. Only the depth head (32.7M) is trained: the aggregator tokens (the student's camera features) and the
Gaussian appearance stay exactly as they were; the Gaussians move to the corrected depth.

    python scripts/recondrive/finetune_depth.py --out $RV_WORK/checkpoints/recondrive_depth [--steps 4000]
    export RV_RD_DEPTH=$RV_WORK/checkpoints/recondrive_depth/last.pt     # then ReconDrive.load() uses it everywhere

Data: teacher/<scene>/inputs/<k>_<cam>.jpg + <k>_<cam>_d.png (lidar depth, metres * depth_scale) of every scene except
the validation ones. Lidar points seen through foreground objects (the lidar sits above the cameras) are dropped with
a local-minimum test. Loss: L1 on log depth over lidar pixels in 1.5-80 m.
"""
import argparse
import glob
import json
import os
import random
import time

import cv2
import numpy as np
import torch

from realityview import paths
from realityview.ffgs import H_IN, W_IN, ReconDrive, prep
from realityview.warp import CAMS, read_inputs

VAL_SCENES = ("e8cf41e8", "ff28f961")
BANDS = [(1.5, 10), (10, 20), (20, 40), (40, 80)]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(paths.CHECKPOINTS, "recondrive_depth"))
ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--val_every", type=int, default=500)
ap.add_argument("--val_frames", type=int, default=24, help="frames per validation scene")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()


def occlusion_filter(z, win=9, tol=1.15):
    """drop lidar points much farther than the nearest lidar point around them (seen through foreground objects)."""
    zz = np.where(z > 0, z, 1e4).astype(np.float32)
    return np.where((z > 0) & (z <= cv2.erode(zz, np.ones((win, win), np.uint8)) * tol), z, 0)


def lidar_target(tdir, k, scale, h, w):
    """6 lidar depth maps at ReconDrive's input size (nearest point per target pixel), 0 = no lidar."""
    out = np.zeros((6, H_IN, W_IN), np.float32)
    for c, cam in enumerate(CAMS):
        z = occlusion_filter(cv2.imread(f"{tdir}/inputs/{k:04d}_{cam}_d.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / scale)
        v, u = np.nonzero(z)
        tv, tu = (v * H_IN // h).clip(0, H_IN - 1), (u * W_IN // w).clip(0, W_IN - 1)
        t = np.full((H_IN, W_IN), np.inf, np.float32)
        np.minimum.at(t, (tv, tu), z[v, u])
        out[c] = np.where(np.isfinite(t), t, 0)
    return out


class Frames(torch.utils.data.Dataset):
    def __init__(self, scenes, per_scene=0):
        self.items = []
        for tdir, meta in scenes:
            ks = [f["k"] for f in meta["frames"]]
            if per_scene:
                ks = ks[::max(1, len(ks) // per_scene)][:per_scene]
            self.items += [(tdir, meta, k) for k in ks]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        tdir, meta, k = self.items[i]
        rgb = read_inputs(tdir, k)
        x = prep(rgb, "cpu")[0]
        gt = lidar_target(tdir, k, meta.get("depth_scale", 256), meta["in_h"], meta["in_w"])
        return x, torch.from_numpy(gt)


def scenes():
    tr, va = [], []
    for mp in sorted(glob.glob(os.path.join(paths.WORK, "teacher", "*", "meta.json"))):
        tdir = os.path.dirname(mp)
        if not glob.glob(os.path.join(tdir, "inputs", "*_F_d.png")):
            continue
        meta = json.load(open(mp))
        (va if any(v in tdir for v in VAL_SCENES) else tr).append((tdir, meta))
    return tr, va


def forward_depth(net, x):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        tok, ps = net.aggregator(x.to(torch.bfloat16))
    return net.depth(tok, x, ps)                                     # [B,6,H,W]


def loss_fn(pred, gt):
    m = (gt > 1.5) & (gt < 80)
    return (torch.log(pred[m]) - torch.log(gt[m])).abs().mean()


@torch.no_grad()
def validate(net, loader):
    net.depth_head.eval()
    st = {b: [0, 0.0, 0, []] for b in BANDS}                           # n, sum |r-1|, n(d<1.25), ratio samples
    for x, gt in loader:
        pred = forward_depth(net, x.cuda()).float().cpu()
        for lo, hi in BANDS:
            m = (gt >= lo) & (gt < hi)
            r = (pred[m] / gt[m]).numpy()
            s = st[(lo, hi)]
            s[0] += len(r); s[1] += np.abs(r - 1).sum(); s[2] += (np.maximum(r, 1 / r) < 1.25).sum()
            s[3].append(r[:: max(1, len(r) // 2000)])
    net.depth_head.train()
    return " ".join(f"{lo:g}-{hi:g}m: med {np.median(np.concatenate(s[3])):.3f} absrel {s[1] / s[0]:.3f} d1.25 {s[2] / s[0]:.3f}"
                    for (lo, hi), s in st.items())


def main():
    torch.manual_seed(0); random.seed(0)
    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, "log.txt"), "a")

    def say(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()

    tr, va = scenes()
    train = Frames(tr)
    val = Frames(va, per_scene=args.val_frames if not args.smoke else 2)
    say(f"train {len(train)} frames / {len(tr)} scenes, val {len(val)} frames / {len(va)} scenes")
    tl = torch.utils.data.DataLoader(train, batch_size=1, shuffle=True, num_workers=args.workers, drop_last=True,
                                     persistent_workers=True)
    vl = torch.utils.data.DataLoader(val, batch_size=1, num_workers=args.workers)

    net = ReconDrive.load(depth="")                                     # always start from the stock head
    for p in net.parameters():
        p.requires_grad_(False)
    for p in net.depth_head.parameters():
        p.requires_grad_(True)
    net.depth_head.train()
    opt = torch.optim.AdamW(net.depth_head.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = 3 if args.smoke else args.steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * s / steps))))
    say("VAL step 0 " + validate(net, vl))

    step, t0, run = 0, time.time(), []
    while step < steps:
        for x, gt in tl:
            pred = forward_depth(net, x.cuda())
            loss = loss_fn(pred, gt.cuda())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.depth_head.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            run.append(loss.item())
            if step % 50 == 0 or args.smoke:
                say(f"step {step} loss {np.mean(run):.4f} gn {gn:.2f} lr {sched.get_last_lr()[0]:.2e} "
                    f"{(time.time() - t0) / step:.2f}s/it mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
                run = []
            if step % args.val_every == 0 or step == steps:
                say(f"VAL step {step} " + validate(net, vl))
                torch.save(net.depth_head.state_dict(), os.path.join(args.out, "last.pt"))
            if step >= steps:
                break
    torch.save(net.depth_head.state_dict(), os.path.join(args.out, "last.pt"))
    say("done")


if __name__ == "__main__":
    main()
