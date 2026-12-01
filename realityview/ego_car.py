"""Ego car drawn over generated frames, like the in-car Reality View: a smooth procedural fastback (no third-party asset).

Rig frame: x fwd, y left, z up, origin = rear axle on the ground. Camera OpenCV pinhole (c2rig 4x4), principal point at
the image centre. The body is lofted from cross-sections (side profile, plan width, tumblehome); wheels have tyres and
rims. Shading is per face: Lambert + Blinn specular + Fresnel reflection of an environment taken from the frame itself
(sky colour from the top band, road colour from the bottom band), so the car picks up the scene's light. Faces are
painter-sorted and filled at 2x resolution, then area-downsampled for anti-aliased edges. A soft contact shadow and an
ambient-occlusion pad sit under the car. No scene depth is needed: the ego is always in front of what is in its footprint.
"""
import cv2
import numpy as np

# Dimensions (m), roughly a mid-size electric fastback.
L0, L1 = -1.00, 3.72            # rear / front bumper x
WB, WR, TW = 2.875, 0.335, 0.80  # wheelbase, wheel radius, half track (wheel centre y)
SS = 2                           # supersampling factor

# Side profile: (x, z_bottom, z_belt, z_top) along the car. Top = roof / bonnet / boot line.
_PROFILE = np.array([
    # x      bottom  belt   top
    [L0,      0.42,  0.70,  0.72],
    [L0 + .05, 0.30,  0.84,  0.92],
    [L0 + .20, 0.26,  0.92,  1.00],
    [-0.55,   0.24,  0.95,  1.03],   # boot lid
    [-0.25,   0.22,  0.97,  1.12],
    [0.10,    0.20,  0.98,  1.30],   # rear glass
    [0.55,    0.18,  0.99,  1.42],
    [1.10,    0.17,  0.99,  1.44],   # roof
    [1.55,    0.17,  0.99,  1.42],
    [2.05,    0.17,  0.97,  1.20],   # windscreen
    [2.40,    0.18,  0.93,  0.99],
    [2.80,    0.20,  0.88,  0.90],   # bonnet
    [3.25,    0.22,  0.80,  0.83],
    [3.55,    0.26,  0.68,  0.71],
    [L1 - .04, 0.32, 0.55,  0.57],
    [L1,      0.40,  0.46,  0.48],
])
# Plan half-width at the belt line, and roof half-width (tumblehome) where the greenhouse is.
_HW = np.array([[L0, 0.80], [L0 + .25, 0.91], [0.0, 0.93], [2.9, 0.92], [3.45, 0.86], [L1, 0.70]])
GLASS_X = (-0.20, 2.42)          # greenhouse extent (rear glass foot .. windscreen foot)

PAINT = np.array([0.93, 0.93, 0.95])   # pearl white (RGB, linear-ish 0..1)
TRIM = np.array([0.07, 0.07, 0.08])
GLASS = np.array([0.03, 0.035, 0.045])
TYRE = np.array([0.045, 0.045, 0.05])
RIM = np.array([0.55, 0.56, 0.58])
TAIL = np.array([0.75, 0.04, 0.04])
HEAD = np.array([0.55, 0.58, 0.62])
LIGHT = np.array([0.35, 0.25, 0.90], np.float32); LIGHT /= np.linalg.norm(LIGHT)


def _interp(tab, x):
    return np.interp(x, tab[:, 0], tab[:, 1])


def _body(nx=44, nt=28):
    """Loft: for each station x, a closed cross-section from the bottom centre up the side to the roof centre and back."""
    xs = np.concatenate([np.linspace(L0, L0 + .25, 5), np.linspace(L0 + .25, L1 - .2, nx - 9)[1:], np.linspace(L1 - .2, L1, 5)])
    V = []
    for x in xs:
        zb, zm, zt = (np.interp(x, _PROFILE[:, 0], _PROFILE[:, i]) for i in (1, 2, 3))
        hw = _interp(_HW, x)
        roof_hw = hw * 0.74
        ring = []
        # half section (left side, y >= 0) from bottom centre to top centre, then mirrored
        for s in np.linspace(0, 1, nt // 2 + 1):
            if s < 0.12:                      # floor to sill, rounded
                a = s / 0.12
                y, z = hw * (0.82 + 0.18 * np.sin(a * np.pi / 2)), zb + (zm - zb) * 0.12 * a
                if a < 1e-6: y = 0.0
            elif s < 0.62:                    # door side, slight outward bulge
                a = (s - 0.12) / 0.50
                z = zb + (zm - zb) * (0.12 + 0.88 * a)
                y = hw * (1.0 + 0.025 * np.sin(a * np.pi)) * (0.97 + 0.03 * a)
            else:                             # greenhouse / bonnet / boot: belt -> top, tumblehome
                a = (s - 0.62) / 0.38
                z = zm + (zt - zm) * np.sin(a * np.pi / 2)
                y = hw + (roof_hw * (1 - a) - hw) * a if zt - zm > 0.08 else hw * (1 - a ** 3)
                y = max(y, 0.0) if a < 1 else 0.0
            ring.append((x, y, z))
        ring = ring + [(x, -y, z) for x, y, z in ring[-2:0:-1]]
        V.append(ring)
    V = np.array(V, np.float32)                      # nx, nt, 3
    n_x, n_t = V.shape[:2]
    faces, kinds = [], []
    idx = np.arange(n_x * n_t).reshape(n_x, n_t)
    P = V.reshape(-1, 3)
    for i in range(n_x - 1):
        for j in range(n_t):
            q = [idx[i, j], idx[i + 1, j], idx[i + 1, (j + 1) % n_t], idx[i, (j + 1) % n_t]]
            c = P[q].mean(0)
            faces.append(q); kinds.append(_material(c))
    # end caps (rear and front fascia): a fan around the section centroid
    caps = []
    for i, kind in ((0, "capR"), (n_x - 1, "capF")):
        ring = list(idx[i])
        ci = len(P) + len(caps)
        caps.append(P[ring].mean(0))
        for j in range(n_t):
            faces.append([ci, ring[j], ring[(j + 1) % n_t]]); kinds.append(kind)
    return np.vstack([P, np.array(caps, np.float32)]), faces, kinds


def _material(c):
    x, y, z = c
    zb, zm, zt = (np.interp(x, _PROFILE[:, 0], _PROFILE[:, i]) for i in (1, 2, 3))
    if z < zb + 0.07:
        return "trim"
    if GLASS_X[0] < x < GLASS_X[1] and z > zm + 0.04 and zt - zm > 0.15:
        return "glass"
    if x < L0 + 0.10 and 0.80 < z < 0.92 and abs(y) > 0.25:
        return "tail"
    if x > L1 - 0.22 and 0.58 < z < 0.66 and 0.42 < abs(y) < 0.80:
        return "head"
    if z < zb + 0.16 and (abs(x - 0) < 0.48 or abs(x - WB) < 0.48):
        return "trim"                     # wheel-arch shadow / cladding
    return "paint"


def _wheels(n=20):
    P, faces, kinds = [], [], []
    for cx in (0.0, WB):
        for side in (1, -1):
            yo, yi = side * (TW + 0.13), side * (TW - 0.10)
            a = np.linspace(0, 2 * np.pi, n + 1)[:-1]
            ring = lambda yy, r: [(cx + r * np.cos(t), yy, WR + r * np.sin(t)) for t in a]
            base = len(P)
            P += ring(yo, WR) + ring(yi, WR) + ring(yo + side * 0.005, WR * 0.68) + [(cx, yo + side * 0.012, WR)]
            for k in range(n):                                      # tread
                faces.append([base + k, base + (k + 1) % n, base + n + (k + 1) % n, base + n + k]); kinds.append("tyre")
            faces.append([base + k for k in range(n)]); kinds.append("tyre")                       # sidewall
            for k in range(n):                                      # rim: 5 spokes over the dark sidewall
                faces.append([base + 3 * n, base + 2 * n + k, base + 2 * n + (k + 1) % n])
                kinds.append("rim" if k % 4 < 2 else "rimdark")
    return np.array(P, np.float32), faces, kinds


def _build():
    P, F, K = _body()
    W, FW, KW = _wheels()
    F = F + [[i + len(P) for i in f] for f in FW]
    P = np.vstack([P, W])
    return P, F, K + KW


VERTS, FACES, KINDS = _build()
_C = np.array([VERTS[f].mean(0) for f in FACES])                            # face centroids
_MAXF = max(len(f) for f in FACES)
_FIDX = np.array([f + [f[-1]] * (_MAXF - len(f)) for f in FACES])          # padded face index table
_FN = np.array([len(f) for f in FACES])
_ALB = {"paint": PAINT, "trim": TRIM, "glass": GLASS, "tyre": TYRE, "rim": RIM, "rimdark": TRIM, "tail": TAIL,
        "head": HEAD, "capR": PAINT, "capF": PAINT}
ALBEDO = np.array([_ALB[k] for k in KINDS])
SPEC = np.array([{"paint": .55, "glass": .9, "tail": .6, "head": .6, "rim": .5, "capR": .4, "capF": .4}.get(k, .08) for k in KINDS])
REFL = np.array([{"paint": .28, "glass": .55, "tail": .25, "head": .25, "rim": .35, "capR": .2, "capF": .2}.get(k, .03)
                 for k in KINDS])
EMIT = np.array([{"tail": .18, "head": .10}.get(k, 0.0) for k in KINDS])
ALBEDO32, SPEC32, REFL32, EMIT32 = (a.astype(np.float32) for a in (ALBEDO, SPEC, REFL, EMIT))
_N = []
for f, c in zip(FACES, _C):
    p = VERTS[f]
    n = np.zeros(3)
    for i in range(len(f)):                                                 # Newell normal (robust for quads / fans)
        a, b = p[i], p[(i + 1) % len(f)]
        n += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])])
    _N.append(n / (np.linalg.norm(n) + 1e-9))
_N = np.array(_N)
# orient normals outwards: body faces away from its spine, wheel faces away from the wheel centre
_ref = np.stack([np.clip(_C[:, 0], L0 + 0.6, L1 - 0.6), np.zeros(len(_C)), np.full(len(_C), 0.6)], 1)
_wh = np.array([k in ("tyre", "rim", "rimdark") for k in KINDS])
_ref[_wh] = np.stack([np.where(_C[_wh, 0] > WB / 2, WB, 0.0), np.sign(_C[_wh, 1]) * TW, np.full(_wh.sum(), WR)], 1)
_N[((_C - _ref) * _N).sum(1) < 0] *= -1


def _env(img):
    """Sky / horizon / ground colours (RGB 0..1) from the frame: the car reflects the scene it sits in."""
    h = img.shape[0]
    sky = img[: max(2, h // 8)].reshape(-1, 3).mean(0)[::-1] / 255.0
    mid = img[h // 3: h // 2].reshape(-1, 3).mean(0)[::-1] / 255.0
    gnd = img[-max(2, h // 6):].reshape(-1, 3).mean(0)[::-1] / 255.0
    return np.clip(sky * 1.15, 0, 1), mid, gnd * 0.8


def _shade(n, v, fid, img):
    """Per-pixel shading. n, v: (P, 3) unit normal / direction to the camera (rig frame); fid: (P,) face index."""
    sky, mid, gnd = (c.astype(np.float32) for c in _env(img))
    n, v = n.astype(np.float32), v.astype(np.float32)
    alb, spw, rfl, emi = ALBEDO32[fid], SPEC32[fid], REFL32[fid], EMIT32[fid]
    nv = np.clip((n * v).sum(1), 0, 1)
    ndl = np.clip(n @ LIGHT, 0, 1)
    hvec = v + LIGHT; hvec /= np.linalg.norm(hvec, axis=1, keepdims=True)
    spec = np.clip((n * hvec).sum(1), 0, 1) ** 80
    r = 2 * nv[:, None] * n - v                                 # reflection direction
    t = r[:, 2:3]
    up = np.clip(t * 1.6, 0, 1) ** 0.6
    s = np.clip(0.5 + t / 0.06, 0, 1)                           # crisp horizon line in the reflection
    env = s * (mid + (sky - mid) * up) + (1 - s) * (gnd * 0.7 + mid * 0.3 * np.clip(1 + t * 3, 0, 1))
    fres = 0.04 + 0.96 * (1 - nv) ** 5
    amb = 0.55 * (sky * np.clip(n[:, 2:3], 0, 1) + mid * (1 - np.abs(n[:, 2:3])) + gnd * np.clip(-n[:, 2:3], 0, 1)) + 0.25
    base = alb * (amb + 0.5 * ndl[:, None]) + emi[:, None]
    k = np.clip(rfl + 0.7 * fres * (rfl > 0.1), 0, 0.92)[:, None]
    col = base * (1 - k) + env * k + (spw * spec)[:, None]
    return np.clip(col, 0, 1)


SMOOTH = np.array([0 if k in ("tyre", "rim", "rimdark") else 1 for k in KINDS])    # normal-smoothing groups


def _shadow(out, w2c, fx, fy, cx, cy):
    """Soft contact shadow + darker ambient-occlusion pad under the car."""
    H, W = out.shape[:2]
    a = np.linspace(0, 2 * np.pi, 48)
    sh = np.zeros((H, W), np.float32)
    for sx, sy, val, blur in ((1.10, 1.30, 0.50, 40.0), (0.98, 1.06, 0.55, 120.0)):
        g = np.stack([(L0 + L1) / 2 + (L1 - L0) / 2 * sx * np.cos(a), 0.93 * sy * np.sin(a), np.full_like(a, 0.01), np.ones_like(a)])
        q = (w2c @ g)[:3]
        if (q[2] <= 0.1).any():
            continue
        pts = np.stack([cx + fx * q[0] / q[2], cy + fy * q[1] / q[2]], 1)
        s = max(1.5, W / blur)
        x0, y0 = np.floor(pts.min(0) - 3 * s).astype(int)                 # blur only around the footprint
        x1, y1 = np.ceil(pts.max(0) + 3 * s).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        layer = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.fillPoly(layer, [np.round((pts - [x0, y0]) * 4).astype(np.int32)], val, lineType=cv2.LINE_AA, shift=2)
        sh[y0:y1, x0:x1] = np.maximum(sh[y0:y1, x0:x1], cv2.GaussianBlur(layer, (0, 0), s))
    return (out * (1 - sh[..., None])).astype(np.uint8)


def draw(img, c2rig, fx, fy):
    """img HxWx3 uint8 BGR; returns a new image with the ego car drawn in. fx, fy in pixels of img.
    ~7-15 ms at 416x240 and ~20-30 ms at 832x480 on one CPU core."""
    H, W = img.shape[:2]
    SS = 2 if W <= 640 else 1.5
    w2c = np.linalg.inv(c2rig)
    out = _shadow(img.copy(), w2c, fx, fy, W / 2, H / 2)
    q = VERTS @ w2c[:3, :3].T + w2c[:3, 3]
    if (q[:, 2] < 0.05).any():
        return out                                               # camera inside / behind the car: skip
    uv = np.stack([W / 2 + fx * q[:, 0] / q[:, 2], H / 2 + fy * q[:, 1] / q[:, 2]], 1) * SS
    cam = c2rig[:3, 3]
    vis = ((cam[None] - _C) * _N).sum(1) > 0.0                   # back-face cull
    zc = (_C @ w2c[:3, :3].T + w2c[:3, 3])[:, 2]
    bias = np.array([0.25 if k in ("rim", "rimdark") else 0.0 for k in KINDS])   # rims after their tyre
    order = [i for i in np.argsort(-(zc - bias)) if vis[i]]
    # G-buffer at SS x resolution: face id (+1) per pixel, painter-sorted
    Hs, Ws = int(round(H * SS)), int(round(W * SS))
    ids = np.zeros((Hs, Ws), np.int32)
    pix = np.round(uv * 4).astype(np.int32)
    for i in order:
        cv2.fillPoly(ids, [pix[_FIDX[i, :_FN[i]]]], int(i) + 1, shift=2)
    m = ids > 0
    if not m.any():
        return out
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    idc = ids[y0:y1, x0:x1] - 1
    mc = idc >= 0
    fidc = np.maximum(idc, 0)
    # smooth normals inside each group (normalised convolution) -> Gouraud-like shading without a rasteriser
    nrm = np.zeros(idc.shape + (3,), np.float32)
    sig = max(1.0, 0.9 * SS * W / 416)
    for g in (0, 1):
        sel = (mc & (SMOOTH[fidc] == g)).astype(np.float32)
        if not sel.any():
            continue
        acc = cv2.GaussianBlur(_N[fidc].astype(np.float32) * sel[..., None], (0, 0), sig if g else sig * 0.4)
        wgt = cv2.GaussianBlur(sel, (0, 0), sig if g else sig * 0.4)[..., None]
        nrm = np.where(sel[..., None] > 0, acc / np.maximum(wgt, 1e-6), nrm)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    # per-pixel view direction from the camera ray (rig frame)
    yy, xx = np.nonzero(mc)
    rays = np.stack([((xx + x0 + 0.5) / SS - W / 2) / fx, ((yy + y0 + 0.5) / SS - H / 2) / fy, np.ones(len(xx))], 1)
    rays = rays @ c2rig[:3, :3].T
    v = -rays / np.linalg.norm(rays, axis=1, keepdims=True)
    col = _shade(nrm[yy, xx], v, fidc[yy, xx], img)[:, ::-1] * 255.0          # BGR
    layer = np.zeros((Hs, Ws, 3), np.float32)
    layer[yy + y0, xx + x0] = col
    layer = cv2.resize(layer, (W, H), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)[..., None]
    return np.clip(out * (1 - alpha) + layer, 0, 255).astype(np.uint8)
