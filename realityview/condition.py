"""v0.3 condition of the video student for any virtual camera, from one ReconDrive pass per frame (the same recipe as
scripts/student/prepare_gs.py, used live by viewer/live.py --geo gs and by scripts/demo/freeview_demo.py):

    cond = GsCondition(tdir, meta)          # ReconDrive on every frame (~0.25 s each), keyframe Gaussians
    rgb, mask, depth = cond.warp(j, c2rig)  # ReconDrive Gaussians + vehicle proxies in camera c2rig at frame j
    cond.tokens                             # [N, 6, 112, 1024] camera features (same as student_cache rd.npy)
"""
import os
import threading

import numpy as np
import torch

from realityview.ffgs import KEY_EVERY, GaussianBackground, ReconDrive, input_depth, prep
from realityview.tracks import Tracks
from realityview.warp import Splatter, read_inputs


class GsCondition:
    def __init__(self, tdir, meta, dev="cuda", log=print, tracks=True):
        frames = meta["frames"]
        self.N, self.dev = len(frames), dev
        self.sp = Splatter(meta, dev)
        self.E = [torch.tensor(f["ego2world"], device=dev, dtype=torch.float32) for f in frames]
        self.times = [f["t_us"] for f in frames]
        tp = os.path.join(tdir, "nurec", "sequence_tracks.json")
        self.tracks = Tracks(tp, dev) if tracks and os.path.exists(tp) else None
        self.rgb = [read_inputs(tdir, f["k"]) for f in frames]
        net = ReconDrive.load(dev=dev)
        self.tokens = np.zeros((self.N, 6, 112, 1024), np.float16)
        self.depth, G = [], {}
        for j in range(self.N):
            o = net(prep(self.rgb[j], dev), gaussians=j % KEY_EVERY == 0)
            self.tokens[j] = o["tokens"].half().cpu().numpy()
            self.depth.append(input_depth(self.sp, o["depth"]).half())
            if j % KEY_EVERY == 0:
                G[j] = GaussianBackground.keyframe(self.sp, self.rgb[j], self.E[j], self.times[j], self.tracks, net, o)
            del o
        self.bg = GaussianBackground(self.sp, self.rgb, self.E, self.times, self.tracks, dev, log=log, G=G)
        del net
        torch.cuda.empty_cache()
        self.lock = threading.RLock()
        self.prox = {}                     # frame -> vehicle proxies (Tracks.prox entry); all of them with precompute()

    def precompute(self):
        """vehicle proxies of every frame up front (~60 ms each), so warp() is only the Gaussian render (live viewer)."""
        with self.lock:
            for j in range(self.N):
                self._proxies(j)

    @torch.no_grad()
    def _proxies(self, j):
        if j not in self.prox:
            t = self.times[j]
            if t not in self.tracks.prox:
                self.tracks.frame_points(self.sp, self.depth[j].float(), torch.from_numpy(self.rgb[j]).to(self.dev),
                                         self.E[j], t)
            self.prox[j] = self.tracks.prox[t]
        return self.prox[j]

    @torch.no_grad()
    def warp(self, j, c2rig):
        """HxWx3 uint8 RGB, HxW bool coverage, HxW depth (tensors) of frame j in camera c2rig (4x4, rig frame).
        Thread-safe (the viewer's generator thread and its drag-preview handlers both call it)."""
        with self.lock:
            if self.tracks is not None:                                                 # vehicle proxies of frame j
                self.tracks.prox[self.times[j]] = self._proxies(j)
            c2w = self.E[j] @ torch.as_tensor(c2rig, device=self.dev, dtype=torch.float32)
            return self.bg.render(j, c2w, self.sp.tf, self.sp.tw, self.sp.th)
