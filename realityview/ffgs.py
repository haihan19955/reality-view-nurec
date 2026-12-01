"""Feed-forward 3D Gaussian background: ReconDrive (TuojingAI, Apache-2.0; VGGT aggregator + LoRA, DPT depth and
Gaussian heads, trained on nuScenes 6-camera rigs, which match ours) predicts one Gaussian per input pixel of the 6
cameras in ~0.4 s. Compared with the per-camera point warp it is one consistent surface for all cameras: no exposure
seams between cameras, the road and sky are filled, far structure is not a sparse dot pattern.

Hybrid geometry (GaussianBackground.render):
  - static scene: Gaussians of the last KEYS keyframes (every KEY_EVERY frames, predicted once at start-up); Gaussians
    inside a moving object's cuboid at the keyframe's time are dropped (no ghosts of moving cars)
  - vehicles within PROXY_RANGE: our textured track-box proxies (realityview.tracks), the Gaussians in their boxes dropped
  - holes: the caller fills them from the point warp.

Only the parts of the ReconDrive model needed for inference are built here (no SAM2 / lightning / gsplat); the code
(github.com/TuojingAI/ReconDrive) is imported from RV_RECONDRIVE and the checkpoint is recondrive_stage2.ckpt.
Notes: its Gaussians are ~4 mm, far below a pixel, and were trained with a non-antialiased rasterizer, so we render
without antialiasing and floor their size at MINPX source pixels so they cover the surface from other viewpoints.
"""
import os
import sys

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

from realityview import paths

CODE = os.environ.get("RV_RECONDRIVE", paths.model("recondrive", "code"))
CKPT = paths.model("recondrive", "recondrive_stage2.ckpt")
H_IN, W_IN = 280, 518                  # ReconDrive input size (nuScenes 1600x900 resized)
MINPX = 1.5                            # floor of the Gaussian scale, in source pixels
KEY_EVERY = 6                          # keyframe spacing (0.5 s at 12 Hz, ReconDrive's context spacing)
KEYS = 4                               # keyframes in the background: the current-or-last one and 3 before
SH_KEEP = 4                            # SH coefficients kept (degree <= 1; higher bands are scaled down 100x+ anyway)
MIN_OPACITY = 0.03
TOK_GRID = (8, 14)                     # pooled token grid per camera (112 tokens, like the DINOv2 features)
C0 = 0.28209479177387814


def record_depth(out_dir):
    """write the depth head in use ($RV_RD_DEPTH, "" = stock) next to a student checkpoint (rd_depth.txt)."""
    open(os.path.join(out_dir, "rd_depth.txt"), "w").write(os.environ.get("RV_RD_DEPTH", ""))


def use_depth_of(ckpt_dir):
    """make ReconDrive.load() use the depth head a student was trained with (its rd_depth.txt), unless overridden."""
    p = os.path.join(ckpt_dir, "rd_depth.txt")
    if os.path.exists(p) and "RV_RD_DEPTH" not in os.environ:
        os.environ["RV_RD_DEPTH"] = open(p).read().strip()


class _LoRALinear(nn.Module):
    def __init__(self, lin, rank=8, alpha=32):
        super().__init__()
        self.linear = lin
        self.lora_down = nn.Linear(lin.in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, lin.out_features, bias=False)
        self.scaling = alpha / rank

    def forward(self, x):
        return self.linear(x) + self.lora_up(self.lora_down(x)) * self.scaling


def _apply_lora(m, names):
    for n, c in m.named_children():
        if any(k in n for k in names) and isinstance(c, nn.Linear):
            setattr(m, n, _LoRALinear(c))
        elif len(list(c.children())):
            _apply_lora(c, names)


def _import_recondrive():
    for p in (CODE, os.path.join(CODE, "models")):
        if p not in sys.path:
            sys.path.append(p)


class ReconDrive(nn.Module):
    """aggregator / depth head / GS head of ReconDriveModel (models/recondrive_model.py), same forward."""

    def __init__(self, sh_degree=4, min_depth=1.5, max_depth=110.0):
        super().__init__()
        _import_recondrive()
        from models.vggt.models.vggt import VGGT
        from models.vggt.heads.gs_dpt_head import VGGT_DPT_GS_Head
        v = VGGT()
        _apply_lora(v.aggregator, ["qkv", "proj", "fc1", "fc2"])
        self.aggregator, self.depth_head = v.aggregator, v.depth_head
        self.d_sh = (sh_degree + 1) ** 2
        mask = torch.ones(self.d_sh)
        for d in range(1, sh_degree + 1):
            mask[d ** 2:(d + 1) ** 2] = 0.1 * 0.25 ** d
        self.register_buffer("sh_mask", mask, persistent=False)
        self.gs_head = VGGT_DPT_GS_Head(dim_in=2048, img_dim_in=3, output_dim=8 + 3 * self.d_sh,
                                        activation="linear", conf_activation="expp1")
        self.min_depth, self.max_depth = min_depth, max_depth

    @classmethod
    def load(cls, ckpt=CKPT, dev="cuda", depth=None):
        """depth: lidar-fine-tuned depth head (scripts/recondrive/finetune_depth.py); default $RV_RD_DEPTH if set."""
        net = cls()
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        sd = sd.get("state_dict", sd)
        r = net.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith("model.")}, strict=False)
        assert not r.missing_keys, r.missing_keys[:5]
        depth = depth if depth is not None else os.environ.get("RV_RD_DEPTH", "")
        if depth:
            net.depth_head.load_state_dict(torch.load(depth, map_location="cpu", weights_only=True))
            print("ReconDrive depth head:", depth, flush=True)
        return net.to(dev).eval()

    def depth(self, tok, images, ps):
        """depth head -> metric depth [B,S,H,W] (float32, ReconDrive's sigmoid range)."""
        with torch.autocast("cuda", enabled=False):
            dep, _ = self.depth_head(tok, images=images, patch_start_idx=ps)
        return (self.min_depth + (self.max_depth - self.min_depth) * torch.sigmoid(torch.log(dep)))[..., 0]

    @torch.no_grad()
    def forward(self, images, gaussians=True):
        """images [1,S,3,H,W] in 0..1 -> dict: depth [S,H,W]; tokens [S,TOK_GRID,1024] = the multi-view (global
        attention) half of the last aggregator layer, average-pooled to TOK_GRID (the student's camera features);
        with gaussians: quat (wxyz) [S,H,W,4], scale [S,H,W,3], opacity [S,H,W], SH [S,H,W,3,d_sh]"""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tok, ps = self.aggregator(images.to(torch.bfloat16))
        S = images.shape[1]
        t = tok[-1][0, :, ps:, 1024:].float().reshape(S, H_IN // 14, W_IN // 14, 1024).permute(0, 3, 1, 2)
        out = dict(tokens=F.adaptive_avg_pool2d(t, TOK_GRID).flatten(2).transpose(1, 2))
        out["depth"] = self.depth(tok, images, ps)[0]
        with torch.autocast("cuda", enabled=False):
            if gaussians:
                raw = self.gs_head(tok, images=images, patch_start_idx=ps)
                rot, sc, op, sh = raw.split((4, 3, 1, 3 * self.d_sh), -1)
                out["quat"] = (rot / (rot.norm(dim=-1, keepdim=True) + 1e-8))[0]
                out["scale"] = F.softplus(sc[0]) * 0.01
                out["opacity"] = torch.sigmoid(op[0, ..., 0])
                out["sh"] = (sh.unflatten(-1, (3, self.d_sh)) * self.sh_mask)[0]     # "(i c)" with i = 3 colors outer
        return out


def _qmul(a, b):
    aw, ax, ay, az = a.unbind(-1); bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _mat2q(R):
    w = torch.sqrt(torch.clamp(1 + R[0, 0] + R[1, 1] + R[2, 2], min=1e-8)) / 2
    return torch.stack([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])


def prep(rgbs, dev="cuda"):
    """6 rig images [6,H,W,3] uint8 (numpy or tensor) -> ReconDrive input [1,6,3,H_IN,W_IN] in 0..1."""
    rgbs = rgbs.cpu().numpy() if torch.is_tensor(rgbs) else rgbs
    imgs = [torch.from_numpy(cv2.resize(rgbs[c], (W_IN, H_IN), interpolation=cv2.INTER_AREA)).permute(2, 0, 1) for c in range(len(rgbs))]
    return (torch.stack(imgs).float() / 255)[None].to(dev)


def input_depth(sp, dep, max_depth=80.0):
    """ReconDrive depth [6,H_IN,W_IN] -> [6, in_h, in_w] at the rig image size, depth edges and far depth set to 0
    (same clean-up as warp.frame_depth). Replaces DA3 for the vehicle proxies: one network for features, depth and
    Gaussians."""
    z = F.interpolate(dep[:, None].float(), size=(sp.in_h, sp.in_w), mode="bilinear", align_corners=False)
    mx = F.max_pool2d(z, 3, 1, 1); mn = -F.max_pool2d(-z, 3, 1, 1)
    z = torch.where(((mx - mn) > 0.06 * z) | (z > max_depth), torch.zeros_like(z), z)
    return z[:, 0]


def predict(net, sp, rgbs, E, out=None):
    """One frame's 6 cameras (rgbs [6,H,W,3] uint8, E ego->world) -> world Gaussians (means, quats, scales, opacity,
    SH [N,SH_KEEP,3]), following ReconDrive's get_recontrast_data (depth -> camera rays -> world, SH rotated by c2w;
    the quaternions are not rotated per camera there, we only carry them with the ego->world rotation).
    out: the network output for these images, if already computed."""
    _import_recondrive()
    from models.gaussian_util import rotate_sh
    dev = E.device
    if out is None:
        out = net(prep(rgbs, dev))
    dep, rot, sc, op, sh = out["depth"], out["quat"], out["scale"], out["opacity"], out["sh"]
    v, u = torch.meshgrid(torch.arange(H_IN, device=dev) + 0.5, torch.arange(W_IN, device=dev) + 0.5, indexing="ij")
    qE = _mat2q(E[:3, :3])
    out = [[] for _ in range(5)]
    for c in range(6):
        f, cx, cy = (float(a) for a in sp.K[c])
        fx, fy = f * W_IN / sp.in_w, f * H_IN / sp.in_h
        cx, cy = cx * W_IN / sp.in_w, cy * H_IN / sp.in_h
        T = E @ sp.c2rig[c]
        z = dep[c]
        Xc = torch.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], -1).reshape(-1, 3)
        out[0].append(Xc @ T[:3, :3].T + T[:3, 3])
        out[1].append(_qmul(qE[None].expand(H_IN * W_IN, 4), rot[c].reshape(-1, 4)))
        out[2].append(torch.maximum(sc[c], (MINPX * z / fx)[..., None]).reshape(-1, 3))
        out[3].append(op[c].reshape(-1))
        s = rotate_sh(sh[c, ..., :SH_KEEP].float().cpu(), T[:3, :3].reshape(1, 1, 1, 3, 3).cpu()).to(dev)
        out[4].append(s.reshape(-1, 3, SH_KEEP).transpose(1, 2))
    return [torch.cat(o) for o in out]


def proxy_gaussians(P, C, step):
    """track-box proxy surface samples (points + uint8 colors) as small isotropic opaque Gaussians."""
    n = len(P)
    SH = torch.zeros(n, SH_KEEP, 3, device=P.device); SH[:, 0] = (C.float() / 255 - 0.5) / C0
    Q = torch.zeros(n, 4, device=P.device); Q[:, 0] = 1
    return [P, Q, torch.full((n, 3), step * 0.8, device=P.device), torch.full((n,), 0.99, device=P.device), SH]


def _proj(f, W, H, zn=0.1, zf=500.0):
    P = torch.zeros(4, 4)
    P[0, 0] = 2 * f / W; P[1, 1] = 2 * f / H
    P[3, 2] = 1.0; P[2, 2] = zf / (zf - zn); P[2, 3] = -zf * zn / (zf - zn)
    return P


def rasterize(G, c2w, f, W, H):
    """Gaussians -> (HxWx3 uint8 RGB, HxW coverage mask, HxW depth) in the pinhole camera c2w (OpenCV axes)."""
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    P, Q, Sc, O, SH = G
    dev = P.device
    view = torch.linalg.inv(c2w).T.contiguous()
    full = (view @ _proj(f, W, H).to(dev).T).contiguous()
    deg = int(round(SH.shape[1] ** 0.5)) - 1

    def run(sh_deg, **col):
        rs = GaussianRasterizationSettings(image_height=H, image_width=W, tanfovx=W / 2 / f, tanfovy=H / 2 / f,
                                           bg=torch.zeros(3, device=dev), scale_modifier=1.0, viewmatrix=view, projmatrix=full,
                                           sh_degree=sh_deg, campos=c2w[:3, 3].contiguous(), prefiltered=False, debug=False,
                                           antialiasing=False)
        return GaussianRasterizer(rs)(means3D=P, means2D=torch.zeros_like(P), opacities=O[:, None], scales=Sc, rotations=Q, **col)
    img, _, invd = run(deg, shs=SH)
    a = run(0, colors_precomp=torch.ones_like(P))[0][0]
    m = a > 0.5
    depth = torch.where(m, a / invd[0].clamp(min=1e-6), torch.zeros_like(a))
    rgb = (img / a.clamp(min=1e-3)).clamp(0, 1).permute(1, 2, 0) * 255
    return rgb.round().byte(), m, depth


class GaussianBackground:
    """Keyframe Gaussians of a whole scene, predicted once, rendered together with the vehicle proxies."""

    def __init__(self, sp, rgb, E, times, tracks=None, dev="cuda", ckpt=CKPT, log=print, G=None):
        """rgb: per frame [6,H,W,3] uint8. G: {keyframe: keyframe(...)} already computed (e.g. while extracting the
        camera features of every frame); else ReconDrive is loaded and run here."""
        self.sp, self.E, self.times, self.tracks = sp, E, times, tracks
        self.keys = list(range(0, len(rgb), KEY_EVERY))
        self.G = G
        if G is None:
            net = ReconDrive.load(ckpt, dev)
            self.G = {k: self.keyframe(sp, rgb[k], E[k], times[k], tracks, net) for k in self.keys}
            del net
            torch.cuda.empty_cache()
        n = sum(len(g[0]) for g in self.G.values())
        log(f"ReconDrive background: {len(self.keys)} keyframes, {n / 1e6:.1f}M Gaussians")
        self._bg = (None, None)
        self._lay = (None, None)

    @staticmethod
    def keyframe(sp, rgb_k, E_k, t_k, tracks, net, out=None):
        """static-scene Gaussians of one keyframe (fp16): low-opacity ones and those inside moving objects dropped."""
        G = predict(net, sp, rgb_k, E_k, out)
        keep = G[3] > MIN_OPACITY
        if tracks is not None:
            act = [(i, T) for i, T in enumerate(tracks.poses(t_k)) if T is not None and tracks.tr[i]["moving"]]
            if act:
                keep &= tracks._inside(G[0], act) < 0
        return [g[keep].half().contiguous() for g in G]

    def background(self, j):
        ks = [k for k in self.keys if k <= j][-KEYS:]
        if self._bg[0] != tuple(ks):
            self._bg = (tuple(ks), [torch.cat([self.G[k][a] for k in ks]).float() for a in range(5)])
        return self._bg[1]

    def layers(self, j):
        """(Gaussians of the latest keyframe <= j, Gaussians of the KEYS-1 keyframes before it or None)."""
        ks = [k for k in self.keys if k <= j][-KEYS:]
        if self._lay[0] != tuple(ks):
            cat = lambda kk: [torch.cat([self.G[k][a] for k in kk]).float() for a in range(5)] if kk else None  # noqa: E731
            self._lay = (tuple(ks), (cat(ks[-1:]), cat(ks[:-1])))
        return self._lay[1]

    @torch.no_grad()
    def render(self, j, c2w, f, W, H):
        """frame j into camera c2w: static Gaussians + vehicle proxies of frame j (Tracks.frame_points must have run
        for frame j, as the point warp does) -> RGB uint8, mask, depth.

        Layered like the point warp: the latest keyframe (+ proxies) is rendered alone and the older keyframes only
        fill the pixels it leaves empty. Rendered together, older keyframes' Gaussians sat in front of far structure
        (vs lidar on held-out scenes, 20-80 m: within 25% for 25% of pixels together, 57% for the latest alone)."""
        cur, old = self.layers(j)
        prox = self.tracks.prox.get(self.times[j]) if self.tracks is not None else None
        vact = None
        if prox is not None:
            from realityview.tracks import PROXY_STEP
            P, C, vact = prox
            keep = self.tracks._inside(cur[0], vact) < 0
            cur = [torch.cat([g[keep], p]) for g, p in zip(cur, proxy_gaussians(P, C, PROXY_STEP))]
        rgb, m, d = rasterize([g.contiguous() for g in cur], c2w, f, W, H)
        if old is None:
            return rgb, m, d
        if vact is not None:
            keep = self.tracks._inside(old[0], vact) < 0
            old = [g[keep] for g in old]
        rgb2, m2, d2 = rasterize([g.contiguous() for g in old], c2w, f, W, H)
        fill = m2 & ~m
        return torch.where(fill[..., None], rgb2, rgb), m | m2, torch.where(fill, d2, d)
