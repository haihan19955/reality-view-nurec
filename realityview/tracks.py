"""Motion compensation of the accumulated point cloud with the NuRec object tracks (sequence_tracks.json).

The point-cloud warp (realityview/warp.py) fills what the current frame does not see with points of the past 2 s. A
car that moved in that time would be drawn where it was (a smeared trail); here every past point inside a tracked
object's cuboid is carried along with the object to the current time, and dropped if the object is gone by then.
Track poses are in the same world frame as the teacher's ego2world (checked against the lidar).
"""
import json

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

MARGIN = (0.25, 0.25, 0.15)     # m added to the cuboid half-sizes (x, y, top): DA3 points of an object spill a little
GROUND = 0.12                   # m above the cuboid bottom: road points under the object stay put
MIN_MOTION = 0.05               # m: objects that moved less than this (parked cars) are left alone
PEOPLE = ("person", "rider", "stroller", "animal", "bicycle", "cyclist")
PROXY_RANGE = 40.0              # m: vehicles closer than this get a textured proxy surface
PROXY_STEP = 0.03               # m between proxy surface samples
PROXY_P = 6.0                   # superellipsoid exponent: 2 = ellipsoid, large = box; 6 = box with rounded edges
BEHIND = (2.5, 0.1)             # m + fraction of distance: depth this far behind a proxy is background, not the vehicle
CABIN = (0.5, 0.35, 0.15)       # above this fraction of the height the length / width shrink by up to these fractions


def proxy_shape(dims, dev):
    """Surface samples + outward normals of a rounded box (superellipsoid) filling a cuboid of size dims (object
    frame, centered; no bottom face): a car-sized 3D shape to map the camera images on. Also returns the index of
    each sample's left-right mirror image (y -> -y): cars are symmetric, so a side no camera sees borrows the other."""
    a, b, c = [float(x) / 2 for x in dims]
    s = PROXY_STEP
    g = lambda h: np.arange(-h + s / 2, h, s)                                       # noqa: E731
    faces = []
    for sign in (-1, 1):
        y, z = np.meshgrid(g(b), g(c), indexing="ij"); faces.append(np.stack([np.full(y.size, sign * a), y.ravel(), z.ravel()], 1))
        x, z = np.meshgrid(g(a), g(c), indexing="ij"); faces.append(np.stack([x.ravel(), np.full(x.size, sign * b), z.ravel()], 1))
    x, y = np.meshgrid(g(a), g(b), indexing="ij"); faces.append(np.stack([x.ravel(), y.ravel(), np.full(x.size, c)], 1))
    q = np.concatenate(faces)
    key = {tuple(r): n for n, r in enumerate(np.round(q * 1e4).astype(np.int64).tolist())}
    mirror = np.array([key.get(tuple(r), n) for n, r in enumerate(np.round(q * [1, -1, 1] * 1e4).astype(np.int64).tolist())])
    q = q / np.array([a, b, c])                                                      # on the unit cube
    k =(np.abs(q) ** PROXY_P).sum(1) ** (-1 / PROXY_P)                              # radially onto |x|^p+... = 1
    q = q * k[:, None]
    n = np.sign(q) * np.abs(q) ** (PROXY_P - 1) / np.array([a, b, c])                 # gradient of the implicit
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    q = q * np.array([a, b, c])
    # car silhouette: above the belt line the cabin narrows (hood/trunk slope, side windows lean in), so the
    # upper corners of the cuboid do not pick up the background behind the car
    s = np.clip((q[:, 2] / c + 1) / 2 - CABIN[0], 0, None) / (1 - CABIN[0])
    q[:, 0] *= 1 - CABIN[1] * s
    q[:, 1] *= 1 - CABIN[2] * s
    n[:, 2] += s * (np.abs(n[:, 0]) * CABIN[1] * a / c + np.abs(n[:, 1]) * CABIN[2] * b / c)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return (torch.tensor(q, device=dev, dtype=torch.float32), torch.tensor(n, device=dev, dtype=torch.float32),
            torch.tensor(mirror, device=dev))


class Tracks:
    def __init__(self, path, dev="cuda"):
        J = next(iter(json.load(open(path)).values()))
        td, dims = J["tracks_data"], J["cuboidtracks_data"]["cuboids_dims"]
        self.dev = dev
        self._cache, self._lab = {}, {}
        self.prox = {}                  # t -> (proxy points, colors, vehicle tracks) of the last frame_points at time t
        self.tr = []
        for ts, ps, dm, cls in zip(td["tracks_timestamps_us"], td["tracks_poses"], dims, td["tracks_label_class"]):
            ts, ps = np.asarray(ts, np.int64), np.asarray(ps, np.float64)
            if len(ts) < 2:
                continue
            o = np.argsort(ts); ts, ps = ts[o], ps[o]
            keep = np.r_[True, np.diff(ts) > 0]
            ts, ps = ts[keep], ps[keep]
            moving = np.linalg.norm(ps[:, :3] - ps[0, :3], axis=1).max() > MIN_MOTION * 4   # parked cars stay put
            dm = np.asarray(dm)
            vehicle = cls not in PEOPLE and dm[0] >= 2.5
            self.tr.append(dict(ts=ts, pos=ps[:, :3], slerp=Slerp(ts, Rotation.from_quat(ps[:, 3:])),
                                dims=dm, cls=cls, moving=moving, vehicle=vehicle))

    def pose(self, i, t):
        """4x4 object-to-world at time t (us), or None outside the track (with 0.1 s slack at the ends)."""
        tr = self.tr[i]
        if t < tr["ts"][0] - 100_000 or t > tr["ts"][-1] + 100_000:
            return None
        tc = int(np.clip(t, tr["ts"][0], tr["ts"][-1]))
        T = np.eye(4)
        T[:3, :3] = tr["slerp"](tc).as_matrix()
        T[:3, 3] = [np.interp(tc, tr["ts"], tr["pos"][:, a]) for a in range(3)]
        return T

    def poses(self, t):
        """[pose(i, t) for every track], cached per timestamp (the warp asks for the same frame times many times)."""
        if t not in self._cache:
            self._cache[t] = [self.pose(i, t) for i in range(len(self.tr))]
            while len(self._cache) > 64:
                del self._cache[next(iter(self._cache))]
        return self._cache[t]

    def labels(self, P, t):
        """(indices of the points of P inside a moving object's cuboid at time t, their track ids), cached per t:
        the points of a frame are labelled once and then moved to any other time with a gather."""
        if t in self._lab:
            return self._lab[t]
        act = [(i, T) for i, T in enumerate(self.poses(t)) if T is not None and self.tr[i]["moving"]]
        lab = None
        if act:
            which = self._inside(P, act)
            sel = torch.nonzero(which >= 0)[:, 0]
            lab = (sel, which[sel]) if len(sel) else None
        self._lab[t] = lab
        while len(self._lab) > 64:
            del self._lab[next(iter(self._lab))]
        return lab

    def frame_points(self, sp, depth_k, rgb_k, E, t):
        """World points + colors of one frame like Splatter.points, but every tracked vehicle within PROXY_RANGE is
        a textured proxy: its depth points (single-view depth on a nearby car is poor and stretches into a smear from
        another viewpoint) are replaced by a rounded-box surface of the cuboid's size, colored from the rig camera
        that sees each surface point best (camera video on a 3D shape). Also labels the points of moving objects for
        move(). depth_k [6,H,W], rgb_k [6,H,W,3] uint8, E ego->world (tensors)."""
        act = [(i, T) for i, T in enumerate(self.poses(t)) if T is not None]
        ego = E[:3, 3].cpu().numpy()
        if not act:
            self._lab[t] = None
            return sp.points(depth_k, rgb_k, E)
        veh = torch.tensor([bool(self.tr[i]["vehicle"] and np.linalg.norm(T[:3, 3] - ego) < PROXY_RANGE) for i, T in act],
                           device=self.dev)
        vact = [(i, T) for k, (i, T) in enumerate(act) if bool(veh[k])]
        prox = self._proxies(sp, depth_k, rgb_k, E, vact)
        self.prox[t] = (prox[0], prox[1], vact) if prox is not None else None
        while len(self.prox) > 64:
            del self.prox[next(iter(self.prox))]
        if prox is not None:
            depth_k = prox[3]                                           # pixels showing a vehicle: depth removed
        P, C = sp.points(depth_k, rgb_k, E)
        which = self._inside(P, act)                                    # track id per point, -1 = none
        slot = torch.full((len(self.tr) + 1,), -1, device=self.dev, dtype=torch.long)
        slot[torch.tensor([i for i, _ in act], device=self.dev)] = torch.arange(len(act), device=self.dev)
        in_veh = (which >= 0) & veh[slot[which].clamp(min=0)]
        keep = ~in_veh
        P, C, which = P[keep], C[keep], which[keep]
        if prox is not None:
            P, C, which = torch.cat([P, prox[0]]), torch.cat([C, prox[1]]), torch.cat([which, prox[2]])
        mov = torch.tensor([bool(tr["moving"]) for tr in self.tr] + [False], device=self.dev)
        sel = torch.nonzero((which >= 0) & mov[which])[:, 0]
        self._lab[t] = (sel, which[sel]) if len(sel) else None
        while len(self._lab) > 64:
            del self._lab[next(iter(self._lab))]
        return P, C

    def _inside(self, P, act):
        """index of the first of the cuboids act = [(track, pose)] that contains each point (with MARGIN), else -1."""
        ids = torch.tensor([i for i, _ in act], device=self.dev)
        Ti = torch.tensor(np.stack([np.linalg.inv(T) for _, T in act]), device=self.dev, dtype=torch.float32)
        h = torch.tensor(np.stack([self.tr[i]["dims"] / 2 for i, _ in act]), device=self.dev, dtype=torch.float32)
        c = torch.tensor(np.stack([T[:2, 3] for _, T in act]), device=self.dev, dtype=torch.float32)
        r2 = ((h[:, :2] + torch.tensor(MARGIN[:2], device=self.dev)) ** 2).sum(1)
        cand = []
        for b0 in range(0, len(act), 32):          # cheap circle test first (in slices: crowded scenes have 100+ tracks)
            d2 = ((P[None, :, :2] - c[b0:b0 + 32, None]) ** 2).sum(-1)
            cand.append((d2 < r2[b0:b0 + 32, None]).any(0))
        cand = torch.nonzero(torch.stack(cand).any(0))[:, 0]
        which = torch.full((len(P),), -1, device=self.dev, dtype=torch.long)
        for n0 in range(0, len(cand), 200_000):
            cs = cand[n0:n0 + 200_000]
            q = torch.einsum("bij,nj->bni", Ti[:, :3, :3], P[cs]) + Ti[:, None, :3, 3]
            m = torch.tensor(MARGIN, device=self.dev)
            ins = ((q[..., 0].abs() < h[:, None, 0] + m[0]) & (q[..., 1].abs() < h[:, None, 1] + m[1])
                   & (q[..., 2] < h[:, None, 2] + m[2]) & (q[..., 2] > -h[:, None, 2] + GROUND))
            hit = ins.any(0)
            which[cs[hit]] = ids[ins.float().argmax(0)[hit]]
        return which

    def _proxies(self, sp, depth_k, rgb_k, E, vehicles):
        """Textured proxy surfaces of the vehicles [(track, pose)]. Returns (P [n,3], C [n,3] uint8, track id [n],
        depth_k with the pixels that show a vehicle cleared) or None. A pixel inside a proxy's silhouette whose depth is
        not clearly in front of the proxy belongs to the vehicle: its depth point would be a stretched copy of the car
        (single-view depth on cars is poor), so it is removed and the proxy carries the color instead."""
        if not vehicles:
            return None
        PW, NW, ID, MI = [], [], [], []
        off = 0
        for i, T in vehicles:
            tr = self.tr[i]
            if "proxy" not in tr:
                tr["proxy"] = proxy_shape(tr["dims"], self.dev)
            q, nrm, mir = tr["proxy"]
            Tt = torch.tensor(T, device=self.dev, dtype=torch.float32)
            PW.append(q @ Tt[:3, :3].T + Tt[:3, 3]); NW.append(nrm @ Tt[:3, :3].T)
            ID.append(torch.full((len(q),), i, device=self.dev, dtype=torch.long)); MI.append(mir + off)
            off += len(q)
        Pw, Nw, ids, mirror = torch.cat(PW), torch.cat(NW), torch.cat(ID), torch.cat(MI)
        best = torch.full((len(Pw),), 0.15, device=self.dev)           # min cos(normal, view): no grazing texture
        col = torch.zeros(len(Pw), 3, device=self.dev, dtype=torch.uint8)
        got = torch.zeros(len(Pw), dtype=torch.bool, device=self.dev)
        H, W = sp.in_h, sp.in_w
        S = 4                                                           # silhouette z-buffer at 1/S resolution
        hs, ws = (H + S - 1) // S, (W + S - 1) // S
        depth_out = depth_k.clone()
        for c in range(len(sp.K)):
            c2w = E @ sp.c2rig[c]
            w2c = torch.linalg.inv(c2w)
            pc = Pw @ w2c[:3, :3].T + w2c[:3, 3]
            z = pc[:, 2]
            f, cx, cy = sp.K[c]
            uf = pc[:, 0] / z.clamp(min=1e-3) * f + cx
            vf = pc[:, 1] / z.clamp(min=1e-3) * f + cy
            ok = (z > 0.5) & (uf >= 0) & (uf < W - 0.5) & (vf >= 0) & (vf < H - 0.5)
            if not ok.any():
                continue
            u, v = uf.round().long().clamp(0, W - 1), vf.round().long().clamp(0, H - 1)
            # nearest proxy surface per coarse pixel, closed by one coarse pixel (the samples are sparse up close)
            cell = (v // S) * ws + u // S
            zq = torch.full((hs * ws,), float("inf"), device=self.dev)
            zq.scatter_reduce_(0, cell[ok], z[ok], "amin")
            zq = -torch.nn.functional.max_pool2d(-zq.view(1, 1, hs, ws), 3, 1, 1).view(-1)
            zfull = zq.view(hs, ws).repeat_interleave(S, 0).repeat_interleave(S, 1)[:H, :W]
            d = depth_k[c].float()
            car = torch.isfinite(zfull) & (d > zfull - 0.5) & (d < zfull + BEHIND[0] + BEHIND[1] * zfull)
            depth_out[c][car] = 0
            d = d[v, u]
            # visible: the front-most proxy surface at this pixel, facing the camera, not behind a depth point that is
            # clearly closer (a pole, a pedestrian), and not where the depth is far behind it (the background seen
            # past the real car's outline); the depth on the car itself is too poor for a tighter test
            ok &= z <= zq[cell] + 0.15 + 0.03 * z
            ok &= (d <= 0) | ((z < d + 0.8 + 0.08 * z) & (d < z + BEHIND[0] + BEHIND[1] * z))
            cos = -(Nw * (Pw - c2w[:3, 3])).sum(1) / (Pw - c2w[:3, 3]).norm(dim=1).clamp(min=1e-3)
            better = ok & (cos > best)
            best = torch.where(better, cos, best)
            col[better] = rgb_k[c][v[better], u[better]]
            got |= better
        fill = ~got & got[mirror]                                       # unseen side: mirror image of the seen one
        col[fill] = col[mirror[fill]]
        got |= fill
        if not got.any():
            return None
        off = 0
        for q in PW:                                                    # still unseen (roof, far end): nearest seen color
            sl = slice(off, off + len(q)); off += len(q)
            g, Pv = got[sl], Pw[sl]
            seen = torch.nonzero(g)[:, 0]
            miss = torch.nonzero(~g)[:, 0]
            if len(seen) < 0.03 * len(q) or len(miss) == 0:            # barely seen: leave it to the generator
                continue
            seen = seen[torch.randperm(len(seen), device=self.dev)[:2000]]
            for m0 in range(0, len(miss), 8192):
                mm = miss[m0:m0 + 8192]
                nn = torch.cdist(Pv[mm], Pv[seen]).argmin(1)
                col[sl][mm] = col[sl][seen[nn]]
            got[sl] = True
        return Pw[got], col[got], ids[got], depth_out

    def move(self, P, C, t_src, t_dst):
        """points P [N,3] / colors C seen at t_src -> where they are at t_dst. Returns (P, C)."""
        if t_src == t_dst:
            return P, C
        lab = self.labels(P, t_src)
        if lab is None:
            return P, C
        idx, ids = lab
        tab = np.tile(np.eye(4), (len(self.tr), 1, 1))
        for i, (Ts, Td) in enumerate(zip(self.poses(t_src), self.poses(t_dst))):
            if Ts is not None and self.tr[i]["moving"]:
                tab[i] = np.full((4, 4), np.nan) if Td is None else Td @ np.linalg.inv(Ts)
        M = torch.tensor(tab, device=self.dev, dtype=torch.float32)[ids]
        P = P.clone()
        P[idx] = torch.einsum("nij,nj->ni", M[:, :3, :3], P[idx]) + M[:, :3, 3]
        ok = torch.isfinite(P).all(1)                                                 # object gone by t_dst
        return P[ok], C[ok]


def compensated_layers(points, j, times, past, tracks=None):
    """[(P, C)] of frame j followed by frames j - p (p in past), the past ones moved to frame j's time with tracks.
    points(j) -> (P, C) world points of frame j; times[j] = timestamp (us)."""
    out = [points(j)]
    for p in past:
        if j - p < 0:
            continue
        P, C = points(j - p)
        if tracks is not None:
            P, C = tracks.move(P, C, times[j - p], times[j])
        out.append((P, C))
    return out
