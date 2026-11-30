"""Offline per-scene 3D Gaussian reconstruction from the 6 rig cameras, for a demo video (plan B: not real time).

Like the "vogel" Reality View rebuild: optimize one Gaussian scene per drive from all rig frames (the whole trajectory,
so the road behind / beside the car is seen too), with moving objects masked out of the photometric loss; moving
vehicles are added back at render time as the textured track-box proxies (realityview.tracks), the ego car is drawn.

  python scripts/demo/scene_gs.py fit    --scene e8cf41e8 [--iters 15000]
  python scripts/demo/scene_gs.py render --scene e8cf41e8 --out demo.mp4 [--chase 1]

fit:    init = ReconDrive feed-forward Gaussians of every KEY_EVERY-th frame (realityview.ffgs, already metric and
        roughly right), then Adam on L1 + D-SSIM against every rig image, per-image affine exposure, no densification.
render: the fixed chase camera of the teacher (meta chase[i]: back / height), static scene + moving vehicles + ego car,
        side by side with the NuRec teacher render of the same camera.
"""
import argparse
import json
import math
import os
import subprocess
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from realityview import ego_car, paths
from realityview.ffgs import ReconDrive, predict, rasterize, proxy_gaussians, MIN_OPACITY
from realityview.tracks import PROXY_RANGE, PROXY_STEP, Tracks
from realityview.warp import Splatter, read_inputs, frame_depth

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["fit", "render"])
ap.add_argument("--scene", default="e8cf41e8")
ap.add_argument("--iters", type=int, default=15000)
ap.add_argument("--key_every", type=int, default=6)
ap.add_argument("--max_gs", type=float, default=6e6)
ap.add_argument("--chase", type=int, default=1, help="teacher chase camera index (meta chase list)")
ap.add_argument("--out", default="")
ap.add_argument("--init", default="rd", choices=["rd", "da3"])
ap.add_argument("--depth_w", type=float, default=0.0, help="weight of the sparse-lidar inverse-depth loss")
ap.add_argument("--tag", default="")
args = ap.parse_args()
dev = "cuda"
OUT = os.path.join(paths.WORK, "scene_gs")
os.makedirs(OUT, exist_ok=True)

tdir = [os.path.join(paths.WORK, "teacher", x) for x in os.listdir(os.path.join(paths.WORK, "teacher")) if args.scene in x][0]
meta = json.load(open(os.path.join(tdir, "meta.json")))
frames = meta["frames"]
N = len(frames)
sp = Splatter(meta, dev)
E = [torch.tensor(f["ego2world"], device=dev, dtype=torch.float32) for f in frames]
times = [f["t_us"] for f in frames]
tp = os.path.join(tdir, "nurec", "sequence_tracks.json")
tracks = Tracks(tp, dev) if os.path.exists(tp) else None
CK = os.path.join(OUT, meta["scene"] + args.tag + ".pt")


def box_mask(fi, c, H, W, dil=6):
    """pixels of camera c at frame fi covered by a moving object's cuboid (+margin): excluded from the loss."""
    m = np.zeros((H, W), np.uint8)
    if tracks is None:
        return m
    w2c = torch.linalg.inv(E[fi] @ sp.c2rig[c]).cpu().numpy()
    f, cx, cy = sp.K[c]
    for i, T in enumerate(tracks.poses(times[fi])):
        if T is None or not tracks.tr[i]["moving"]:
            continue
        h = tracks.tr[i]["dims"] / 2 + 0.3
        corners = np.array([[sx * h[0], sy * h[1], sz * h[2], 1] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        p = (w2c @ T @ corners.T)[:3].T
        p = p[p[:, 2] > 0.2]
        if len(p) < 3:
            continue
        uv = np.stack([p[:, 0] / p[:, 2] * f + cx, p[:, 1] / p[:, 2] * f + cy], 1)
        uv = np.clip(uv, -4 * W, 5 * W).astype(np.int32)
        cv2.fillConvexPoly(m, cv2.convexHull(uv), 1)
    return cv2.dilate(m, np.ones((dil, dil), np.uint8))


def ssim(a, b, w=11):
    g = torch.exp(-((torch.arange(w, device=a.device) - w // 2) ** 2) / (2 * 1.5 ** 2)); g = g / g.sum()
    k = (g[:, None] * g[None, :]).expand(3, 1, w, w).contiguous()
    blur = lambda x: F.conv2d(x, k, padding=w // 2, groups=3)                             # noqa: E731
    mu_a, mu_b = blur(a), blur(b)
    va, vb, cab = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2, blur(a * b) - mu_a * mu_b
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_a * mu_b + C1) * (2 * cab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (va + vb + C2))


def render_train(G, c2w, f, W, H):
    """differentiable render (RGB in 0..1, [3,H,W]) of the parameter dict G."""
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    from realityview.ffgs import _proj
    view = torch.linalg.inv(c2w).T.contiguous()
    full = (view @ _proj(f, W, H).to(dev).T).contiguous()
    rs = GaussianRasterizationSettings(image_height=H, image_width=W, tanfovx=W / 2 / f, tanfovy=H / 2 / f,
                                       bg=torch.zeros(3, device=dev), scale_modifier=1.0, viewmatrix=view, projmatrix=full,
                                       sh_degree=1, campos=c2w[:3, 3].contiguous(), prefiltered=False, debug=False, antialiasing=False)
    sh = torch.cat([G["dc"], G["rest"]], 1)
    img, _, invd = GaussianRasterizer(rs)(means3D=G["xyz"], means2D=torch.zeros_like(G["xyz"], requires_grad=True),
                                          opacities=torch.sigmoid(G["op"]), shs=sh, scales=torch.exp(G["ls"]),
                                          rotations=F.normalize(G["q"], dim=-1))
    return img, invd[0]


def lidar(fi, c):
    from realityview.warp import CAMS
    z = cv2.imread(f"{tdir}/inputs/{frames[fi]['k']:04d}_{CAMS[c]}_d.png", cv2.IMREAD_UNCHANGED)
    return torch.from_numpy(z.astype(np.float32) / meta["depth_scale"]).to(dev)


def da3_init(rgb):
    """init alternative: lidar-scaled DA3 depth points of every key frame (per-pixel footprint, isotropic)."""
    from realityview.depth import MetricDepth
    da3 = MetricDepth(paths.model("DA3METRIC-LARGE"))
    P, C, S = [], [], []
    for k in range(0, N, args.key_every):
        dep = torch.from_numpy(frame_depth(da3, rgb[k].cpu().numpy(), tdir, frames[k]["k"], meta)).to(dev)
        Pk, Ck, Sk = [], [], []
        for c in range(6):
            z = dep[c].reshape(-1); m = z > 0
            sub = torch.nonzero(m)[:, 0][::2]
            T = E[k] @ sp.c2rig[c]
            Pk.append((sp.rays[c][sub] * z[sub, None]) @ T[:3, :3].T + T[:3, 3])
            Ck.append(rgb[k][c].reshape(-1, 3)[sub].float() / 255)
            Sk.append((1.5 * z[sub] / sp.K[c][0])[:, None].expand(-1, 3))
        Pk, Ck, Sk = torch.cat(Pk), torch.cat(Ck), torch.cat(Sk)
        if tracks is not None:      # moving objects at this frame's time: their loss is masked, so they must not exist
            act = [(i, T) for i, T in enumerate(tracks.poses(times[k])) if T is not None and tracks.tr[i]["moving"]]
            if act:
                keep = tracks._inside(Pk, act) < 0
                Pk, Ck, Sk = Pk[keep], Ck[keep], Sk[keep]
        P.append(Pk); C.append(Ck); S.append(Sk)
    del da3
    P, C, S = torch.cat(P), torch.cat(C), torch.cat(S)
    n = len(P)
    Q = torch.zeros(n, 4, device=dev); Q[:, 0] = 1
    SH = torch.zeros(n, 4, 3, device=dev); SH[:, 0] = (C - 0.5) / 0.28209479177387814
    return P, Q, S, torch.full((n,), 0.5, device=dev), SH


def fit():
    t0 = time.time()
    rgb = [torch.from_numpy(read_inputs(tdir, fr["k"])).to(dev) for fr in frames]
    keys = list(range(0, N, args.key_every))
    if args.init == "rd":
        net = ReconDrive.load(dev=dev)
        parts = []
        for k in keys:
            G = predict(net, sp, rgb[k], E[k])
            keep = G[3] > MIN_OPACITY
            if tracks is not None:
                act = [(i, T) for i, T in enumerate(tracks.poses(times[k])) if T is not None and tracks.tr[i]["moving"]]
                if act:
                    keep &= tracks._inside(G[0], act) < 0
            parts.append([g[keep] for g in G])
        del net; torch.cuda.empty_cache()
        P, Q, S, O, SH = [torch.cat([p[a] for p in parts]) for a in range(5)]
    else:
        P, Q, S, O, SH = da3_init(rgb)
    if len(P) > args.max_gs:
        sel = torch.randperm(len(P), device=dev)[:int(args.max_gs)]
        P, Q, S, O, SH = P[sel], Q[sel], S[sel], O[sel], SH[sel]
    print(f"init {len(P) / 1e6:.1f}M Gaussians from {len(keys)} keyframes ({time.time() - t0:.0f}s)", flush=True)
    G = {"xyz": P.clone(), "q": Q.clone(), "ls": torch.log(S.clamp(min=1e-4)),
         "op": torch.logit(O.clamp(0.02, 0.98))[:, None],"dc": SH[:, :1].clone(), "rest": SH[:, 1:].clone()}
    for v in G.values():
        v.requires_grad_(True)
    lr = {"xyz": 2e-4, "q": 1e-3, "ls": 5e-3, "op": 2.5e-2, "dc": 2.5e-3, "rest": 1.25e-4}
    opt = torch.optim.Adam([{"params": [G[k]], "lr": lr[k], "name": k} for k in G], eps=1e-15)
    # per-image affine exposure (3x3 + bias): rig cameras differ in exposure / white balance (the seams in the warp)
    expo = torch.zeros(N, 6, 3, 4, device=dev); expo[..., :3, :3] = torch.eye(3, device=dev)
    expo.requires_grad_(True)
    opt_e = torch.optim.Adam([expo], lr=1e-3)
    H, W = sp.in_h, sp.in_w
    masks = {}
    t1 = time.time()
    for it in range(args.iters):
        fi, c = np.random.randint(N), np.random.randint(6)
        if (fi, c) not in masks:
            masks[(fi, c)] = torch.from_numpy(box_mask(fi, c, H, W)).to(dev).bool()
        f = sp.K[c][0]
        img, invd = render_train(G, E[fi] @ sp.c2rig[c], f, W, H)
        A = expo[fi, c]
        img = (A[:, :3] @ img.reshape(3, -1) + A[:, 3:]).reshape(3, H, W)
        gt = rgb[fi][c].permute(2, 0, 1).float() / 255
        keep = (~masks[(fi, c)]).float()[None]
        l1 = ((img - gt).abs() * keep).sum() / (3 * keep.sum() + 1)
        ls = ((1 - ssim(img[None], gt[None])[0]) * keep).sum() / (3 * keep.sum() + 1)
        loss = 0.8 * l1 + 0.2 * ls
        if args.depth_w > 0:            # sparse lidar: inverse-depth L1 pulls the surfaces onto the measured geometry
            zl = lidar(fi, c)
            ok = (zl > 1) & (zl < 80) & ~masks[(fi, c)]
            if ok.sum() > 50:
                loss = loss + args.depth_w * (invd[ok] - 1 / zl[ok]).abs().mean() * 10
        opt.zero_grad(set_to_none=True); opt_e.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); opt_e.step()
        a = it / args.iters                                                  # xyz lr: exponential decay to 1/100
        opt.param_groups[0]["lr"] = lr["xyz"] * math.exp(math.log(0.01) * a)
        if it % 500 == 0:
            with torch.no_grad():
                psnr = -10 * math.log10(max((((img.clamp(0, 1) - gt) ** 2) * keep).sum().item() / (3 * keep.sum().item() + 1), 1e-10))
            print(f"it {it} loss {loss.item():.4f} psnr {psnr:.2f} ({time.time() - t1:.0f}s)", flush=True)
    with torch.no_grad():
        keep = torch.sigmoid(G["op"][:, 0]) > 0.01
        out = {k: v.detach()[keep].half().cpu() for k, v in G.items()}
    torch.save(out, CK)
    print(f"saved {CK}: {int(keep.sum()) / 1e6:.1f}M Gaussians, {time.time() - t0:.0f}s total", flush=True)


@torch.no_grad()
def render():
    import imageio_ffmpeg
    from realityview.depth import MetricDepth
    D = {k: v.to(dev).float() for k, v in torch.load(CK).items()}
    static = [D["xyz"], F.normalize(D["q"], dim=-1), torch.exp(D["ls"]), torch.sigmoid(D["op"][:, 0]),torch.cat([D["dc"], D["rest"]], 1)]
    da3 = MetricDepth(paths.model("DA3METRIC-LARGE"))
    fW, fH, ff = meta["chase_w"], meta["chase_h"], meta["chase_f"]
    tmp = f"/tmp/scene_gs_{args.scene}"
    os.makedirs(tmp, exist_ok=True)
    for x in os.listdir(tmp):
        os.remove(os.path.join(tmp, x))
    for j, fr in enumerate(frames):
        ch = fr["chase"][args.chase]
        c2rig = torch.tensor(ch["c2rig"], device=dev, dtype=torch.float32)
        c2w = E[j] @ c2rig
        G = static
        if tracks is not None:                       # moving vehicles: textured proxies of this frame
            ego = E[j][:3, 3].cpu().numpy()
            veh = [(i, T) for i, T in enumerate(tracks.poses(times[j])) if T is not None and tracks.tr[i]["moving"]
                   and tracks.tr[i]["vehicle"] and np.linalg.norm(T[:3, 3] - ego) < PROXY_RANGE]
            if veh:
                rgbs = read_inputs(tdir, fr["k"])
                dep = torch.from_numpy(frame_depth(da3, rgbs, tdir, fr["k"], meta)).to(dev)
                prox = tracks._proxies(sp, dep, torch.from_numpy(rgbs).to(dev), E[j], veh)
                if prox is not None:
                    G = [torch.cat([a, b]) for a, b in zip(static, proxy_gaussians(prox[0], prox[1], PROXY_STEP))]
        img, m, _ = rasterize([g.contiguous() for g in G], c2w, ff, fW, fH)
        img = img.cpu().numpy()[..., ::-1].copy()
        img = ego_car.draw(np.ascontiguousarray(img), c2rig.cpu().numpy(), ff, ff)
        teacher = cv2.imread(os.path.join(tdir, ch["file"] + ".jpg"))
        teacher = ego_car.draw(np.ascontiguousarray(teacher), c2rig.cpu().numpy(), ff, ff)
        row = np.hstack([img, teacher])
        for k, t in enumerate(("ours: per-scene Gaussians from 6 rig cams", "NuRec teacher (reference)")):
            cv2.putText(row, t, (k * fW + 12, 30), 0, 0.8, (0, 0, 0), 4); cv2.putText(row, t, (k * fW + 12, 30), 0, 0.8, (255, 255, 255), 2)
        cv2.imwrite(f"{tmp}/{j:05d}.jpg", row, [cv2.IMWRITE_JPEG_QUALITY, 92])
    out = args.out or os.path.join(OUT, meta["scene"] + f"_chase{args.chase}.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(meta["hz"]), "-i",
                    f"{tmp}/%05d.jpg", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out], check=True)
    print(N, "frames ->", out, flush=True)


fit() if args.cmd == "fit" else render()
