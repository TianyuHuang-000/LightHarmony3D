#!/usr/bin/env python
"""Calibration of a generated environment map against the captured photographs: scene data, photograph sampling, visibility and transport
through the scene mesh, and the scale-only calibration (one gain on the predicted excess) that the lobe fit of optimize.py builds on.

What is calibrated.  A generated env map H (B1 scale = photo display-linear) is what the photographs measured up to display white plus what
the log-luminance LoRA predicted above white (the clipped light sources).  Only the second part has an unknown scale, so per channel
    A = min(H, 1)   (measured / completed, kept)        B = max(H - 1, 0)   (predicted excess, gain k unknown)
and the output is A + k B: the measured part never changes and no light can end up dimmer than display white.

How k is found.  Photograph pixels within R of the probe (position / normal by ray-casting the reconstructed mesh the insertion uses)
must satisfy
    Y_obs(x) = sum_c w_c rho_c(x) (E_A(x) + k E_B(x))_c / pi
E_A, E_B = irradiance of the two parts at x, every env pixel lifted to the mesh point it sees from the probe (parallax + inverse square;
escaping rays stay directional), visibility ray-cast from x.  rho = multi-view MVInverse albedo used only RELATIVELY: one free scale per
chromaticity cluster ("chroma_mvi"), because its absolute level runs ~2x bright (used as is it biases k by about -1 stop, i.e. it would dim
the lights further).  k is then fixed by lit vs shadowed contrast and the absolute level by A (photo units).  log2 k is searched on a grid
(L1 log residual); the near-optimal interval (loss <= 1.02 x min) decides: narrow (<= 2 stops, not at the grid edge) -> its argmin; wide
but entirely above / below k = 1 -> its end nearest 1 (the smallest change the photos demand); otherwise k = 1.  mvi_global / mvi_abs
are solved as well, for the record.  Lengths (radius, offsets, view distances) are in metres x the scene's units per metre.

Sets (--set):
  lb_all     LightBench, every insertion point; photographs paths.capture_dir (sRGB) with the cameras paths.calibration_cameras, mesh = the
             2DGS mesh the insertion renders with (paths.scene_mesh); variant 'calibrated'; ground-truth env maps -> report
  syncom     SynCom, one probe per object panorama (alpha_render.json position); photographs = official train PNGs, linearised with the
             AgX tone LUT (the insertion renders the env map as scene-linear light and applies AgX); mesh = paths.syncom_mesh;
             output paths.syncom_envmap_dir(<scene>, <variant>)/<obj>.exr
Sub-commands (CPU, open3d ray casting):
  views   training views that see the probes (<= --max-views per scene, ordered by azimuth so MVInverse chunks are spatially coherent)
          -> <albedo dir>/{images.txt, views.json}  (MVInverse is then run on these views; its albedo / roughness / metallic maps are
          read from the same directory)
  solve   per probe -> <calib_dir(tag)>/<id>.json + .npz  (k per mode, interval, residuals, pixel / view counts, excess share)
  pass2   LightBench only: one albedo scale per scene, re-decide the unidentified probes with the albedo's absolute level
  apply   generated map -> <variant>
  report  vs ground truth (LightBench): light ratio / main direction / concentration before and after, the oracle k
Usage: python -m lightharmony3d.calibration.core {views|solve|pass2|apply|report} [--set lb_all|syncom] [--scenes ...]
"""
import argparse, json, os, time, zlib

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from lightharmony3d import paths  # noqa: E402

SCENES = ["s1_bedroom", "s2_billiards", "s3_livingroom", "s4_courtyard", "s5_park", "s6_street"]
SET_SCENES = {"lb_all": SCENES, "syncom": ["room", "artwall", "attic", "forest"]}
LUM = np.array([0.2126, 0.7152, 0.0722])
LOG2K = np.arange(-6.0, 6.0001, 0.05)
MODES = ["chroma_mvi", "mvi_global", "mvi_abs"]
VARIANT = {"2dgs": "calibrated"}


def read_exr(p):
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is None: raise FileNotFoundError(p)
    im = im.astype(np.float32)
    return im if im.ndim == 2 else im[..., [2, 1, 0]]


def write_exr(p, im):
    cv2.imwrite(str(p), np.ascontiguousarray(im[..., ::-1].astype(np.float32)))


def srgb_eotf(v):
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))


def env_dirs(h, w):
    """the evaluation's env-map layout (= Cycles equirect): u = 0.5 looks along +X, azimuth = pi - 2 pi u (Z up); unit dirs (h, w, 3) and solid angles (h, w)"""
    v = (np.arange(h) + 0.5) / h; u = (np.arange(w) + 0.5) / w
    th = np.pi - 2 * np.pi * u; el = np.pi / 2 - np.pi * v
    d = np.stack([np.cos(el)[:, None] * np.cos(th)[None], np.cos(el)[:, None] * np.sin(th)[None], np.repeat(np.sin(el)[:, None], w, 1)], -1)
    return d, (np.cos(el)[:, None] * (np.pi / h) * (2 * np.pi / w)).repeat(w, 1)


def area_down(img, sa, f):
    h, w = sa.shape; hh, ww = h // f, w // f
    s = sa.reshape(hh, f, ww, f).sum((1, 3))
    x = (img * sa[..., None]).reshape(hh, f, ww, f, -1).sum((1, 3)) / np.maximum(s[..., None], 1e-20)
    return x, s


# ----------------------------------------------------------------------------- data
class LBScene:
    """LightBench: captured photographs (Standard view transform -> sRGB decode = display-linear = B1 units)"""
    unit = 1.0

    def __init__(self, scene, mesh="2dgs"):
        self.scene = scene; self.data = paths.capture_dir(scene)
        self.cams = {c["img_name"]: c for c in json.load(open(paths.calibration_cameras(scene)))}
        self.mesh_path = {"2dgs": paths.scene_mesh(scene)}[mesh]
        self.mvi = paths.albedo_dir(scene)
        self.probes = {p["name"]: np.array(p["probe"], float) for p in json.load(open(paths.testpoints_json(scene)))["points"]}

    def photo(self, name): return f"{self.data}/{name}"
    def linear(self, im01): return srgb_eotf(im01)
    def clipped(self, png8): return png8.max(-1) >= 254


class SCScene(LBScene):
    """SynCom: official train PNGs (AgX), cameras (OpenCV c2w, pixel-centre cx / cy) and MILo mesh; one probe per object panorama"""
    unit = 1.0

    def __init__(self, scene):
        self.scene = scene
        cams = json.load(open(paths.syncom_cameras(scene)))
        self.cams = {str(c["img_name"]): {k: (float(v) if k in ("width", "height", "fx", "fy", "cx", "cy") else v) for k, v in c.items()} for c in cams}
        for c in self.cams.values(): c["width"], c["height"] = int(c["width"]), int(c["height"])
        self.mesh_path = paths.syncom_mesh(scene)
        self.mvi = paths.syncom_albedo_dir(scene)
        self.probes = {o: np.array(json.load(open(f"{paths.syncom_probe_dir(scene, o)}/alpha_render.json"))["position"], float) for o in ("toy", "horse", "kettle")}
        self.lut = json.load(open(paths.syncom_tone_lut()))

    def photo(self, name): return paths.syncom_train_image(self.scene, name)

    def linear(self, im01):
        """the camera response of the SynCom PNGs (AgX) inverted with the shared LUT -> scene-linear (what the insertion renders in)"""
        hdr = np.array(self.lut["hdr"]); out = np.empty_like(im01, dtype=np.float32)
        for c in range(3):
            p = np.array(self.lut["png"][c]) + np.arange(len(hdr)) * 1e-9
            out[..., c] = np.interp(im01[..., c], p, hdr, left=hdr[0], right=hdr[-1])
        return out

    def clipped(self, png8): return png8.max(-1) / 255.0 > self.lut["png_max_reliable"]


def scene_obj(a, scene):
    if a.set == "lb_all": return LBScene(scene, a.mesh)
    return SCScene(scene)


def items(a, scenes=None):
    """generated env maps listed in <gen_dir>/items.json, with src / name per item (the output dir per variant: out_dir)"""
    scenes = scenes or a.scenes
    its = [it for it in json.load(open(f"{paths.gen_dir()}/items.json")) if it["scene"] in scenes]
    for it in its:
        it["name"] = it.get("hdr_name", it["id"])
        it["src"] = f"{it['out']}/{it['name']}.exr" if "out" in it else f"{paths.envmap_dir(it['scene'], it['point'], 'generated')}/{it['id']}.exr"
    return its


def out_dir(it, var):
    return paths.syncom_envmap_dir(it["scene"], var) if it["dataset"] == "syncom" else paths.envmap_dir(it["scene"], it["point"], var)


def default_tag(a): return a.tag or (f"lb_all_{a.mesh}" if a.set == "lb_all" else a.set)
def default_variant(a): return a.variant or (VARIANT[a.mesh] if a.set == "lb_all" else "calibrated")


class Mesh:
    def __init__(self, path):
        import open3d as o3d
        self.o3d = o3d; m = o3d.io.read_triangle_mesh(path); m.compute_vertex_normals()
        self.vn = np.asarray(m.vertex_normals); self.tri = np.asarray(m.triangles)
        self.rc = o3d.t.geometry.RaycastingScene(); self.rc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))

    def cast(self, o, d, full=False):
        r = self.rc.cast_rays(self.o3d.core.Tensor(np.concatenate([o, d], -1).astype(np.float32)))
        return (r["t_hit"].numpy(), r["primitive_ids"].numpy(), r["primitive_uvs"].numpy()) if full else r["t_hit"].numpy()

    def normals(self, pid, uv):
        """smooth normals: vertex normals interpolated with the hit's barycentrics (Embree / Open3D: p = (1-u-v) v0 + u v1 + v v2)"""
        f = self.tri[pid]; u, v = uv[:, :1].astype(np.float64), uv[:, 1:2].astype(np.float64)
        n = (1 - u - v) * self.vn[f[:, 0]] + u * self.vn[f[:, 1]] + v * self.vn[f[:, 2]]
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def load_scene(a, scene):
    S = scene_obj(a, scene); M = Mesh(S.mesh_path)
    return S, M


def unmeasured_mask(it, shape, dilate=2):
    """measured ceiling at the HDR level: pixels the B1 panorama MEASURED below white (observed, not clipped) cannot be a light brighter
    than white, whatever the re-exposed control / log LoRA made of them (e.g. a pendant-lit table that clipped only after the x1.25
    re-exposure would otherwise become an 'excess' light).  Returns 1 where the panorama is clipped (max channel >= 250) or unobserved
    (alpha < 0.5), dilated by `dilate` px, at the env-map resolution."""
    p = cv2.imread(it["pano"], cv2.IMREAD_COLOR); al = cv2.imread(it["alpha"], cv2.IMREAD_GRAYSCALE)
    m = ((p.max(-1) >= 250) | (al < 128)).astype(np.uint8)
    if dilate: m = cv2.dilate(m, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    if m.shape != tuple(shape[:2]): m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m.astype(np.float64)


# ----------------------------------------------------------------------------- views
def cmd_views(a):
    for scene in a.scenes:
        t0 = time.time(); S, M = load_scene(a, scene); u_ = S.unit
        names = sorted(S.probes); P = np.stack([S.probes[k] for k in names]); centre = P.mean(0)
        pairs = []                                                           # (point index, camera name, camera position, dist) passing the frustum test
        for nm, c in S.cams.items():
            Rm, t = np.array(c["rotation"], float), np.array(c["position"], float)
            v = P - t; dist = np.linalg.norm(v, axis=1); xc = v @ Rm
            z = np.maximum(xc[:, 2], 1e-6); u, w = c["fx"] * xc[:, 0] / z + c["cx"], c["fy"] * xc[:, 1] / z + c["cy"]
            ok = (xc[:, 2] > 0.3 * u_) & (dist > 0.6 * u_) & (dist < a.max_dist * u_) & (u > 0.05 * c["width"]) & (u < 0.95 * c["width"]) & (w > 0.05 * c["height"]) & (w < 0.95 * c["height"])
            pairs += [(j, nm, t, float(dist[j])) for j in np.flatnonzero(ok)]
        T = np.array([p[2] for p in pairs]); Dd = np.array([p[3] for p in pairs]); Pj = P[[p[0] for p in pairs]]
        vis = M.cast(T, (Pj - T) / Dd[:, None]) >= Dd - 0.3 * u_             # the probe region is not hidden behind geometry (one batched cast)
        chosen = {k: [] for k in names}
        for j, pn in enumerate(names):
            best = {}
            for (jj, nm, t, dist), ok in zip(pairs, vis):
                if jj != j or not ok: continue
                o = t - P[j]; az = np.degrees(np.arctan2(o[1], o[0])) % 360; el = np.degrees(np.arcsin(o[2] / dist))
                b = (int(az // 30), int(el >= 35)); sc = abs(dist - 2.2 * u_)
                if b not in best or sc < best[b][0]: best[b] = (sc, nm)
            chosen[pn] = sorted(n for _, n in best.values())
        cover = {}
        for pn in names:
            for nm in chosen[pn]: cover[nm] = cover.get(nm, 0) + 1
        keep = sorted(cover, key=lambda n: (-cover[n], n))[:a.max_views]
        def key(nm):
            o = np.array(S.cams[nm]["position"], float) - centre
            return (round(np.degrees(np.arctan2(o[1], o[0])) % 360, 1), o[2])
        keep.sort(key=key)
        os.makedirs(S.mvi, exist_ok=True)
        open(f"{S.mvi}/images.txt", "w").write("".join(f"{S.photo(n)}\n" for n in keep))
        json.dump(dict(scene=scene, set=a.set, mesh=S.mesh_path, unit=u_, n=len(keep), names=keep, per_point={pn: sum(n in keep for n in chosen[pn]) for pn in names}),
                  open(f"{S.mvi}/views.json", "w"), indent=1)
        print(f"{scene}: {len(keep)} views (union {len(cover)}), per point {[sum(n in keep for n in chosen[pn]) for pn in names]}, units/m {u_:.3f}  ({time.time() - t0:.0f} s)", flush=True)


# ----------------------------------------------------------------------------- solve
def gather(S, M, rmax, stride=2):
    """candidate pixels of the MVInverse views within rmax of any probe of the scene: position, normal, photo luminance, MVInverse albedo"""
    names = json.load(open(f"{S.mvi}/views.json"))["names"]; P = np.stack(list(S.probes.values()))
    cols = {k: [] for k in ("pos", "n", "y", "rgb", "alb", "view")}; nv = 0
    for vi, nm in enumerate(names):
        st = os.path.splitext(nm)[0]; mv = f"{S.mvi}/{st}"
        if not os.path.exists(f"{mv}_albedo.exr"): continue
        alb = read_exr(f"{mv}_albedo.exr"); rough = read_exr(f"{mv}_roughness.exr"); metal = read_exr(f"{mv}_metallic.exr")
        rough = rough if rough.ndim == 2 else rough[..., 0]; metal = metal if metal.ndim == 2 else metal[..., 0]
        c = S.cams[nm]; h, w = alb.shape[:2]; sx, sy = w / c["width"], h / c["height"]      # MVInverse resizes (no crop) to multiples of 14
        png = cv2.imread(S.photo(nm), cv2.IMREAD_COLOR)[..., ::-1]
        clip = cv2.resize(S.clipped(png).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0
        lin = cv2.resize(S.linear(png.astype(np.float32) / 255.0).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        fx, fy = c["fx"] * sx, c["fy"] * sy; cx, cy = (c["cx"] + 0.5) * sx - 0.5, (c["cy"] + 0.5) * sy - 0.5
        vv, uu = np.mgrid[0:h:stride, 0:w:stride]
        d = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones(uu.shape)], -1) @ np.array(c["rotation"], float).T
        d /= np.linalg.norm(d, axis=-1, keepdims=True); t = np.array(c["position"], float)
        th, pid, uv = M.cast(np.broadcast_to(t, d.shape).reshape(-1, 3), d.reshape(-1, 3), full=True)
        th = th.reshape(uu.shape); ok = np.isfinite(th)
        tt = np.where(ok, th, 0).astype(np.float32); k3 = np.ones((3, 3), np.uint8)
        ok &= (cv2.dilate(tt, k3) - cv2.erode(tt, k3)) < 0.03 * np.where(ok, th, 1.0)    # depth edges
        pos = t + d * np.where(ok, th, 0)[..., None]
        n = np.zeros(pos.shape); fl = ok.ravel(); n.reshape(-1, 3)[fl] = M.normals(pid[fl], uv[fl])
        n[(n * d).sum(-1) > 0] *= -1; facing = -(n * d).sum(-1)                              # face the camera
        near = np.min(np.linalg.norm(pos[:, :, None, :] - P[None, None], axis=-1), axis=-1) < rmax
        sub = lambda im: im[::stride, ::stride]                                              # noqa: E731
        y = sub(lin) @ LUM
        keep = ok & near & (facing > 0.15) & ~sub(clip) & (y > 0.003) & (sub(rough) >= 0.2) & (sub(metal) <= 0.5)
        for k_, v_ in (("pos", pos), ("n", n), ("y", y), ("rgb", sub(lin)), ("alb", sub(alb))): cols[k_].append(v_[keep])
        cols["view"].append(np.full(int(keep.sum()), vi)); nv += 1
    px = {k: np.concatenate(v) for k, v in cols.items()}
    print(f"[{S.scene}] {nv} MVInverse views, {len(px['y'])} candidate pixels within {rmax:.3f} units of the probes", flush=True)
    return px


def sources(B, D, SA, nmax=600, seed=0):
    """env-part pixels -> directions (n, 3) and RGB weights radiance x solid angle (n, 3); importance-resampled if too many"""
    m = B.max(-1) > 0
    if m.sum() > nmax:
        B, SA2 = area_down(B, SA, 4); D2, _ = env_dirs(*SA2.shape); D, SA = D2, SA2; m = B.max(-1) > 0
    dirs, W = D[m], B[m] * SA[m][:, None]
    if len(dirs) > nmax:
        p = W @ LUM; p = p / p.sum(); c = np.cumsum(p)
        u = (np.random.default_rng(seed).random() + np.arange(nmax)) / nmax
        idx = np.minimum(np.searchsorted(c, u), len(c) - 1)
        W = W[idx] / (p[idx][:, None] * nmax); dirs = dirs[idx]
    return dirs, W


def irradiance_lift(M, p0, dirs, W, x, n, unit=1.0, chunk=3_000_000):
    """irradiance of an env-map part at points x (m, 3) with normals n: every source pixel lifted to its mesh hit seen from the probe p0
    (rays that escape stay directional), inverse-square from the probe distance, visibility ray-cast from x towards the lifted point"""
    t0 = M.cast(np.repeat(p0[None], len(dirs), 0), dirs)
    fin = np.isfinite(t0); P = p0[None] + dirs * np.where(fin, t0, 0)[:, None]
    E = np.zeros((len(x), 3)); step = max(1, chunk // len(dirs))
    for i in range(0, len(x), step):
        xs, ns = x[i:i + step], n[i:i + step]
        v = P[None] - xs[:, None]; r = np.linalg.norm(v, axis=-1)
        wdir = np.where(fin[None, :, None], v / np.maximum(r[..., None], 1e-6), dirs[None])
        att = np.where(fin[None], np.minimum((t0[None] / np.maximum(r, 1e-6)) ** 2, 100.0), 1.0)
        cosn = np.einsum("mjc,mc->mj", wdir, ns)
        sel = cosn > 0; vis = np.zeros_like(cosn, bool)
        if sel.any():
            oo = np.broadcast_to(xs[:, None] + 0.01 * unit * ns[:, None], wdir.shape)[sel]; th = M.cast(oo, wdir[sel])
            vis[sel] = th >= np.where(np.broadcast_to(fin[None], sel.shape)[sel], r[sel] * 0.97 - 0.02 * unit, np.inf)
        E[i:i + step] = np.einsum("mj,jc->mc", np.where(vis, cosn * att, 0.0), W)
    return E, float(fin.mean())


def kmeans_groups(feat, k):
    _, lab, _ = cv2.kmeans(feat.astype(np.float32), k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4), 3, cv2.KMEANS_PP_CENTERS)
    return [g for g in (np.where(lab.ravel() == u)[0] for u in range(k)) if len(g) >= 50]


ALB_MODE = "mvi"   # how the calibration treats albedo (set by calibrate --alb-mode for the albedo ablations); "mvi" = the default rule


def alb_groups(alb, rgb, k):
    """(albedo used in the photo model, material groups; None = no free scale).
    mvi = MVInverse chromaticity k-means + one free scale per group (the default rule); global = no MVInverse, grey albedo, one
    group; photo_chroma = no MVInverse, grey albedo, k-means on the photo's own chromaticity; absolute = MVInverse albedo as is, no free scale"""
    chrom = lambda z: (z / z.sum(-1, keepdims=True))[:, :2]  # noqa: E731
    if ALB_MODE == "mvi": return alb, kmeans_groups(chrom(alb), k)
    if ALB_MODE == "global": return np.full_like(alb, 0.5), [np.arange(len(alb))]
    if ALB_MODE == "photo_chroma": return np.full_like(alb, 0.5), kmeans_groups(chrom(np.maximum(rgb, 1e-4)), k)
    if ALB_MODE == "absolute": return alb, None
    raise ValueError(ALB_MODE)


def grouped_l1(r, groups):
    """torch: (..., N) log residual -> (...): mean |r - group median|; groups None (absolute albedo) -> mean |r|"""
    if groups is None: return r.abs().mean(-1)
    return sum((r[..., g] - r[..., g].median(dim=-1, keepdim=True).values).abs().sum(-1) for g in groups) / sum(len(g) for g in groups)


def solve(y, PA, PB, groups=None):
    """1-D search of log2 k for y ~ c_g (PA + k PB) (L1 in log); groups None = absolute albedo (no free scale)"""
    ly = np.log(y)
    def loss(k):
        r = ly - np.log(np.maximum(PA + k * PB, 1e-12))
        return np.abs(r).mean() if groups is None else sum(np.abs(r[g] - np.median(r[g])).sum() for g in groups) / sum(len(g) for g in groups)
    L = np.array([loss(k) for k in 2.0 ** LOG2K]); j = int(np.argmin(L)); ok = LOG2K[L <= L[j] * 1.02 + 1e-9]
    return dict(log2k=float(LOG2K[j]), lo=float(ok.min()), hi=float(ok.max()), loss=float(L[j]), loss_k1=float(loss(1.0)), loss_k0=float(loss(0.0)),
                edge=bool(j in (0, len(LOG2K) - 1)))


def decide(r, width=2.0):
    if r["hi"] - r["lo"] <= width and not r["edge"]: return 2.0 ** r["log2k"], "ok"
    if r["lo"] > 0: return 2.0 ** r["lo"], "at_least"           # every near-optimal k is brighter than now: the smallest such change
    if r["hi"] < 0: return 2.0 ** r["hi"], "at_most"
    return 1.0, "unidentified"


def solve_point(px, p0, env, M, a, rng, bmask=None, unit=1.0):
    h, w = env.shape[:2]; D, SA = env_dirs(h, w)
    A, B = np.minimum(env, 1.0), np.maximum(env - 1.0, 0.0)
    if bmask is not None: B = B * bmask[..., None]                     # measured ceiling: excess only where the panorama could not measure
    eA, eB = float((A * SA[..., None]).sum((0, 1)) @ LUM), float((B * SA[..., None]).sum((0, 1)) @ LUM)
    out = dict(probe=p0.tolist(), excess_px_pct=round(100 * float((B.max(-1) > 0).mean()), 3), excess_share_at_probe=eB / max(eA + eB, 1e-12), k=1.0)
    if eB <= 0: out["status"] = "no_excess"; return out
    d = np.linalg.norm(px["pos"] - p0, axis=1)
    for rad in (a.radius * unit, 1.5 * a.radius * unit):
        sel = np.where(d < rad)[0]
        if len(sel) >= a.min_px: break
    out.update(radius=rad, n_px_all=int(len(sel)))
    if len(sel) < a.min_px: out["status"] = "few_px"; return out
    if len(sel) > a.max_px: sel = np.sort(rng.choice(sel, a.max_px, replace=False))
    x, n, y, alb = px["pos"][sel], px["n"][sel], px["y"][sel], np.maximum(px["alb"][sel], 1e-4)
    out.update(n_px=int(len(sel)), n_views=int(len(np.unique(px["view"][sel]))))
    dB, WB = sources(B, D, SA); dA, WA = sources(A, D, SA, nmax=512, seed=1)
    EA, finA = irradiance_lift(M, p0, dA, WA, x, n, unit); EB, finB = irradiance_lift(M, p0, dB, WB, x, n, unit)
    share = (EB @ LUM) / np.maximum((EA + EB) @ LUM, 1e-12)
    out.update(n_src=int(len(dB)), src_lifted=finB, fill_lifted=finA, excess_share_px=dict(median=float(np.median(share)), p10=float(np.percentile(share, 10)), p90=float(np.percentile(share, 90))))
    kc = min(8, max(2, len(sel) // 400)); groups = kmeans_groups((alb / alb.sum(-1, keepdims=True))[:, :2], kc)
    PA, PB = (alb * EA) @ LUM / np.pi, (alb * EB) @ LUM / np.pi
    out["n_groups"] = len(groups); res = {}
    for mode in MODES:
        res[mode] = solve(y, PA, PB, groups if mode == "chroma_mvi" else ([np.arange(len(y))] if mode == "mvi_global" else None))
    out["results"] = res; out["k"], out["status"] = decide(res["chroma_mvi"])
    lab = np.full(len(y), -1, np.int16)
    for gi, g in enumerate(groups): lab[g] = gi
    out["_cache"] = dict(y=y.astype(np.float32), PA=PA.astype(np.float32), PB=PB.astype(np.float32), group=lab)
    return out


def cmd_solve(a):
    tag = default_tag(a); od = paths.calib_dir(tag); os.makedirs(od, exist_ok=True)
    its = items(a)
    for scene in a.scenes:
        mine = [it for it in its if it["scene"] == scene]
        if not mine: continue
        t0 = time.time(); S, M = load_scene(a, scene); px = gather(S, M, 1.5 * a.radius * S.unit)
        for it in mine:
            t1 = time.time(); rng = np.random.default_rng(zlib.crc32(it["id"].encode()))
            env = read_exr(it["src"])[..., :3].astype(np.float64); bm = unmeasured_mask(it, env.shape) if a.ceiling else None
            o = dict(id=it["id"], set=a.set, scene=scene, point=it["point"], src=it["src"], mesh=S.mesh_path if a.set != "lb_all" else a.mesh, unit=S.unit,
                     ceiling=bool(a.ceiling), **solve_point(px, S.probes[it["point"]], env, M, a, rng, bm, S.unit))
            if bm is not None: o["unmeasured_pct"] = round(100 * float(bm.mean()), 3)
            cache = o.pop("_cache", None)
            if cache is not None: np.savez_compressed(f"{od}/{it['id']}.npz", **cache)      # per-pixel y / PA / PB / group, read by pass2
            o["seconds"] = round(time.time() - t1, 1); json.dump(o, open(f"{od}/{it['id']}.json", "w"), indent=1)
            r = o.get("results", {})
            line = " ".join(f"{m} {r[m]['log2k']:+.2f}[{r[m]['lo']:+.1f},{r[m]['hi']:+.1f}]" for m in MODES) if r else ""
            print(f"{it['id']:22s} {o['status']:12s} k {o['k']:7.3f}  px {o.get('n_px', 0):5d} views {o.get('n_views', 0):3d} excess {o['excess_px_pct']:5.1f}% "
                  f"share@probe {o['excess_share_at_probe']:.2f} px-share {o.get('excess_share_px', {}).get('median', float('nan')):.2f} | {line} | {o['seconds']} s", flush=True)
        print(f"[{scene}] done in {time.time() - t0:.0f} s", flush=True)
    print("SOLVE_DONE")


def cmd_pass2(a):
    """Second pass: material brightness is a property of the scene, shared by every probe, so the MVInverse albedo gets ONE
    scale per scene, s = median over the probes the contrast decided (ok / at_least / at_most) of their median log residual at the decided
    k.  The probes the contrast cannot decide (unidentified: A and B light the neighbourhood with the same shape, e.g. an overcast sky
    whose clipped part is just more sky) are re-solved with the albedo's ABSOLUTE level, MVInverse x s, and the same decision rule."""
    src, dst = paths.calib_dir(default_tag(a)), paths.calib_dir(a.out_tag); os.makedirs(dst, exist_ok=True)
    for scene in a.scenes:
        its = [it for it in items(a, [scene]) if os.path.exists(f"{src}/{it['id']}.json")]
        if not its: continue
        J = {it["id"]: json.load(open(f"{src}/{it['id']}.json")) for it in its}
        C = {i: dict(np.load(f"{src}/{i}.npz")) for i in J if os.path.exists(f"{src}/{i}.npz")}
        ls = {i: float(np.median(np.log(C[i]["y"]) - np.log(np.maximum(C[i]["PA"] + J[i]["k"] * C[i]["PB"], 1e-12))))
              for i in C if J[i]["status"] in ("ok", "at_least", "at_most")}
        s = float(np.median(list(ls.values()))) if len(ls) >= a.min_decided else None
        spread = float(np.median(np.abs(np.array(list(ls.values())) - s))) if s is not None else None
        why = None if s is not None else f"only {len(ls)} decided probes"
        if s is not None and not (a.scale_range[0] <= s <= a.scale_range[1]):
            why = f"implausible albedo scale x{np.exp(s):.2f} (the env map probably misses a light the photos show)"
        elif s is not None and spread > a.max_spread:
            why = f"probes disagree on the albedo scale (MAD {spread:.2f} > {a.max_spread})"
        print(f"[{scene}] albedo log-scale from {len(ls)} decided probes: " + (f"{s:+.3f} (x{np.exp(s):.2f}, MAD {spread:.2f}; per probe {[round(v, 2) for v in ls.values()]})" if s is not None else "none")
              + (f" -> pass2 skipped: {why}" if why else ""), flush=True)
        for i, o in J.items():
            o = dict(o); o["pass2"] = dict(scene_log_scale=s, scale_mad=spread, n_decided=len(ls), point_log_scale=ls.get(i), skipped=why)
            if why: json.dump(o, open(f"{dst}/{i}.json", "w"), indent=1); continue
            if s is not None and o["status"] == "unidentified" and i in C:
                c = C[i]; r = solve(c["y"].astype(np.float64), np.exp(s) * c["PA"].astype(np.float64), np.exp(s) * c["PB"].astype(np.float64), None)
                k, st = decide(r); o["pass2"].update(result=r, k=k, status=st)
                if st != "unidentified": o["k"], o["status"] = k, f"scene_{st}"
                print(f"  {i:22s} {r['log2k']:+.2f}[{r['lo']:+.1f},{r['hi']:+.1f}] -> {o['status']:16s} k {o['k']:.3f}", flush=True)
            json.dump(o, open(f"{dst}/{i}.json", "w"), indent=1)
    print("PASS2_DONE")


# ----------------------------------------------------------------------------- apply / report
def calibrated(env, k, bmask=None):
    B = np.maximum(env - 1.0, 0.0)
    return np.minimum(env, 1.0) + k * (B if bmask is None else B * bmask[..., None])


def cmd_apply(a):
    tag = default_tag(a); var = default_variant(a); n = 0
    for it in items(a):
        cj = f"{paths.calib_dir(tag)}/{it['id']}.json"
        if not os.path.exists(cj): print(f"{it['id']}: no calibration, skipped"); continue
        c = json.load(open(cj)); env = read_exr(it["src"])[..., :3]
        od = out_dir(it, var); os.makedirs(od, exist_ok=True)
        write_exr(f"{od}/{it['name']}.exr", calibrated(env, c["k"], unmeasured_mask(it, env.shape) if c.get("ceiling") else None).astype(np.float32))
        if it["name"] == it["id"]:                                   # LightBench: the insertion reads <variant>/scene.exr
            lnk = f"{od}/scene.exr"
            if os.path.islink(lnk) or os.path.exists(lnk): os.remove(lnk)
            os.symlink(f"{it['name']}.exr", lnk)
        json.dump(c, open(f"{od}/{it['name']}_calib.json", "w"), indent=1); n += 1
    print(f"APPLY_DONE {n} -> {var}")


def cmd_report(a):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from lightharmony3d.evaluation.envmap_eval import load_env, main_light_dir, render_balls
    tag = default_tag(a); var = default_variant(a); SW = np.sin((np.arange(512) + 0.5) / 512 * np.pi)[:, None]
    def conc(e):
        l = e @ LUM; wl = l * SW; return float(wl[l >= np.percentile(l, 99.0)].sum() / max(wl.sum(), 1e-9))
    def dir_err(be, bg):
        v, u = main_light_dir(be), main_light_dir(bg); return float(np.degrees(np.arccos(np.clip(v @ u, -1, 1))))
    rows = []
    for it in items(a):
        cj = f"{paths.calib_dir(tag)}/{it['id']}.json"
        if not (os.path.exists(cj) and it.get("gt")): continue
        c = json.load(open(cj)); g, e0 = load_env(it["gt"]), load_env(it["src"]); k = c["k"]
        bm = unmeasured_mask(it, e0.shape) if c.get("ceiling") else None; e1 = calibrated(e0, k, bm)
        bg = render_balls(g)["diffuse"]; dA = render_balls(np.minimum(e0, 1.0))["diffuse"].mean(); dB = render_balls(calibrated(e0, 1.0, bm) - np.minimum(e0, 1.0))["diffuse"].mean()
        G = float(bg.mean()); k_or = (G - dA) / dB if dB > 1e-12 else float("nan")
        dBf = render_balls(np.maximum(e0 - 1.0, 0.0))["diffuse"].mean()                 # the generated map's full excess (no ceiling)
        r = dict(id=it["id"], scene=it["scene"], status=c["status"], k=k, k_oracle=k_or, ratio_A=dA / G,
                 ratio_v4=float((dA + dBf) / G), ratio_cal=float((dA + k * dB) / G),
                 dir_v4=dir_err(render_balls(e0)["diffuse"], bg), dir_cal=dir_err(render_balls(e1)["diffuse"], bg),
                 conc_gt=conc(g), conc_v4=conc(e0), conc_cal=conc(e1))
        r["lr_stops_v4"], r["lr_stops_cal"] = abs(float(np.log2(r["ratio_v4"]))), abs(float(np.log2(r["ratio_cal"])))   # total light off by (stops)
        r["err_stops"] = float(np.log2(k / k_or)) if k_or > 0 else float("nan")
        r["err_stops_v4"] = float(np.log2(1.0 / k_or)) if k_or > 0 else float("nan")
        for m in MODES:
            if "results" in c: r[f"k_{m}"] = 2.0 ** c["results"][m]["log2k"]
        rows.append(r)
    if not rows: print(f"no ground-truth env maps in set {a.set}"); return
    json.dump(rows, open(f"{paths.calib_dir(tag)}/report.json", "w"), indent=1)
    med = lambda rs, key: float(np.nanmedian([q[key] for q in rs])) if rs else float("nan")   # noqa: E731
    aerr = lambda rs, key: float(np.nanmedian([abs(q[key]) for q in rs])) if rs else float("nan")   # noqa: E731
    print(f"{'scene':14s} {'n':>3s} {'ok':>3s} | {'light ratio v4':>14s} {'-> cal':>7s} | {'|log2 ratio| v4':>15s} {'-> cal':>7s} | {'|k err| v4':>10s} {'-> cal':>7s} | {'dir v4':>6s} {'-> cal':>6s} | {'conc gt':>7s} {'v4':>5s} {'cal':>5s} | {'k med':>6s} {'k_oracle med':>12s}")
    for sc in a.scenes + ["ALL"]:
        rs = rows if sc == "ALL" else [q for q in rows if q["scene"] == sc]
        if not rs: continue
        print(f"{sc:14s} {len(rs):3d} {sum(q['status'] == 'ok' for q in rs):3d} | {med(rs, 'ratio_v4'):14.2f} {med(rs, 'ratio_cal'):7.2f} | {med(rs, 'lr_stops_v4'):15.2f} {med(rs, 'lr_stops_cal'):7.2f} | {aerr(rs, 'err_stops_v4'):10.2f} {aerr(rs, 'err_stops'):7.2f} | "
              f"{med(rs, 'dir_v4'):6.1f} {med(rs, 'dir_cal'):6.1f} | {med(rs, 'conc_gt'):7.2f} {med(rs, 'conc_v4'):5.2f} {med(rs, 'conc_cal'):5.2f} | {med(rs, 'k'):6.2f} {med(rs, 'k_oracle'):12.2f}")
    st = {}
    for q in rows: st[q["status"]] = st.get(q["status"], 0) + 1
    print("status:", st, f"-> {paths.calib_dir(tag)}/report.json  (variant {var})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["views", "solve", "pass2", "apply", "report"])
    ap.add_argument("--set", choices=list(SET_SCENES), default="lb_all"); ap.add_argument("--scenes", nargs="+", default=None)
    ap.add_argument("--mesh", choices=["2dgs"], default="2dgs", help="lb_all only"); ap.add_argument("--radius", type=float, default=1.0, help="metres")
    ap.add_argument("--min-px", type=int, default=300); ap.add_argument("--max-px", type=int, default=20000)
    ap.add_argument("--max-views", type=int, default=120); ap.add_argument("--max-dist", type=float, default=6.0, help="metres")
    ap.add_argument("--tag", default=None, help="subdir of the calibration records (paths.calib_dir) for solve / apply / report (default lb_all_<mesh> or the set name); pass2 reads it")
    ap.add_argument("--out-tag", default=None, help="pass2: subdir to write"); ap.add_argument("--min-decided", type=int, default=2)
    ap.add_argument("--scale-range", type=float, nargs=2, default=[-1.6, 0.4], help="pass2: plausible log albedo scale (MVInverse runs x1.5-2.3 bright)")
    ap.add_argument("--max-spread", type=float, default=0.35, help="pass2: max MAD of the per-probe log scales")
    ap.add_argument("--variant", default=None, help="apply / report: variant name (default calibrated)")
    ap.add_argument("--ceiling", action="store_true", help="solve: measured ceiling, excess only where the B1 panorama is clipped / unobserved")
    a = ap.parse_args(); a.scenes = a.scenes or SET_SCENES[a.set]
    {"views": cmd_views, "solve": cmd_solve, "pass2": cmd_pass2, "apply": cmd_apply, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
