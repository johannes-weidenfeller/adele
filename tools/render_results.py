#!/usr/bin/env python3
"""Render the result-slider images for the project page (GPU, nvdiffrast).

For every scene of NeRF-Synthetic (8), DTU (15) and BlendedMVS (18) and a few input
cameras per scene, every available mesh is rendered pixel-aligned in three modes:
  normal   camera-space normals (same encoding as the paper figures)
  shaded   grey clay, fixed camera-space lights
  colored  the mesh's own vertex colors (only if the PLY has them)
Cameras are rolled about their optical axis so that the scene's up direction points
up in every image (the input image is warped with the same roll). Each view is cropped
to ADELE's silhouette united with the input-image mask and written as webp to
static/results/<scene>/<view>/<method>_<mode>.webp (+ gt.webp, thumb.webp).
Per scene, static/results/<scene>/scene.json lists views, methods, triangle counts and
which methods have vertex colors. `--merge` assembles static/results/data.js.

Adding a baseline: add an entry to METHODS (mesh path per scene, frame transform),
optionally its per-scene scores in tools/scores.json, then run
    python tools/render_results.py --scenes <...> && python tools/render_results.py --merge
Run with the instantnsr env so the shared nvdiffrast build cache is reused:
    E=/home/weidenfj/miniconda3/envs/instantnsr
    env -u CUDA_HOME PATH=$E/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=<gpu> $E/bin/python tools/render_results.py ...
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from PIL import Image

SITE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get('ADELE_RESULTS_OUT', os.path.join(SITE, 'static', 'results'))
REPO = '/local/home/weidenfj/reconstruction/instant-nsr-pl'
REC = '/local/home/weidenfj/reconstruction'
EXP = os.path.join(REPO, 'exp2')
MS_DIR = os.path.join(REPO, 'poster_fig', 'baseline_meshes', 'meshsplatting')   # copied from vlg-atlas
POSTER_MANIFEST = os.path.join(REPO, 'poster_fig', 'assets', 'manifest.json')

DATASETS = [
    ('nerf', 'NeRF-Synthetic', ['chair', 'drums', 'ficus', 'hotdog', 'lego', 'materials', 'mic', 'ship']),
    ('dtu', 'DTU', ['24', '37', '40', '55', '63', '65', '69', '83', '97', '105', '106', '110', '114', '118', '122']),
    ('bmvs', 'BlendedMVS', ['basketball', 'bear', 'bread', 'camera', 'clock', 'cow', 'dog', 'doll', 'dragon',
                            'durian', 'fountain', 'gundam', 'house', 'jade', 'man', 'monster', 'sculpture', 'stone']),
]
POSTER_KEY = {('nerf', 'ship'): 'ship', ('nerf', 'lego'): 'lego', ('dtu', '106'): 'dove', ('dtu', '122'): 'owl',
              ('dtu', '24'): 'house', ('bmvs', 'gundam'): 'gundam', ('bmvs', 'dragon'): 'dragon', ('bmvs', 'cow'): 'cow'}


# scenes whose automatic up direction points down (filled in after a visual check)
UP_FLIP = set()
# scenes with a manual up vector in the world frame of the cameras (visual check)
UP_MANUAL = {
    # chosen by rendering candidate axes and checking which one stands the object upright
    'bmvs-dragon': [0.0212, -0.9969, 0.0764],
    'bmvs-fountain': [0.0012, 0.999, -0.0437],
    'bmvs-monster': [-0.7606, -0.3661, -0.5362],
}


def scene_key(ds, scene):
    return f'{ds}-{scene}'


def ours_paths(ds, scene):
    if ds == 'dtu':
        d = os.path.join(EXP, f'radtets-scan{scene}', 'final_method', 'save')
        return os.path.join(d, 'final_mesh_filtered_ss2.ply'), os.path.join(d, 'final_mesh_baked_diffuse32.ply')
    sub = 'final_method_blender' if ds == 'nerf' else 'final_method_bmvs'
    d = os.path.join(EXP, f'radtets-{scene}', sub, 'save')
    return os.path.join(d, 'final_mesh.ply'), os.path.join(d, 'final_mesh_baked_diffuse32.ply')


# method -> (display name, fn(ds, scene) -> (mesh path, frame, color path or None))
# frame: 'world' = mesh already in the camera frame, 'dtu_norm' = DTU normalized frame
# (needs the scale_mat), as verified by silhouette IoU against the input masks.
def _ours(ds, scene):
    p, c = ours_paths(ds, scene)
    return p, 'dtu_norm' if ds == 'dtu' else 'world', c        # colors: baked diffuse albedo (paper Table 3 protocol)


def _pgsr(ds, scene):
    if ds == 'dtu':
        return os.path.join(REC, 'PGSR_results', 'dtu', f'dtu_scan{scene}', 'culled_mesh.ply'), 'world', None
    sub = 'bmvs' if ds == 'bmvs' else 'nerf_synthetic'
    return os.path.join(REC, 'PGSR_results', sub, scene, 'tsdf_fusion_post.ply'), 'world', None


def _milo(ds, scene):
    if ds == 'dtu':
        return os.path.join(REC, 'MILO_results', 'dtu', f'scan{scene}', 'recon_tsdf.ply'), 'dtu_norm', None
    sub = 'bmvs' if ds == 'bmvs' else 'nerf_synthetic'
    return os.path.join(REC, 'MILO_results', sub, scene, 'mesh_integration_sdf.ply'), 'world', None


def _meshsplatting(ds, scene):
    if ds != 'dtu':
        return None
    return os.path.join(MS_DIR, f'scan{scene}', 'culled_mesh.ply'), 'world', None


METHODS = {
    'ours': ('ADELE', _ours),
    'pgsr': ('PGSR', _pgsr),
    'milo': ('MILo', _milo),
    'meshsplatting': ('MeshSplatting', _meshsplatting),
}

# Methods rendered but left out of the site (MeshSplatting: our own run is far worse than its paper numbers; hidden until rerun).
HIDDEN = {'meshsplatting'}


def ply_header(path):
    with open(path, 'rb') as f:
        h = b''
        while b'end_header' not in h:
            line = f.readline()
            if not line:
                break
            h += line
    return h.decode('latin1')


def ply_faces(path):
    for line in ply_header(path).splitlines():
        if line.startswith('element face'):
            return int(line.split()[-1])
    return None


def ply_has_colors(path):
    return any(l.startswith('property') and l.split()[-1] == 'red' for l in ply_header(path).splitlines())


# ---------------------------------------------------------------------------- cameras

def setup_imports():
    sys.path.insert(0, os.path.join(REPO, 'scripts'))
    sys.path.insert(0, os.path.join(REPO, 'scripts', 'eval_dtu'))
    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.join(REPO, 'poster_fig'))
    cwd = os.getcwd()
    import render_candidates as rc      # chdirs into the repo (relative dataset roots)
    os.chdir(REPO)
    return rc, cwd


def scene_up(ds, cams):
    if ds == 'nerf':
        return np.array([0.0, 0.0, 1.0])
    # A camera held level has a horizontal image x axis, so world up is the direction most
    # orthogonal to all camera x axes (smallest eigenvector). Cameras held in portrait have
    # a horizontal y axis instead; they are detected and use y in the next iteration.
    X = np.array([c['c2w'][:3, 0] for c in cams])
    Y = np.array([c['c2w'][:3, 1] for c in cams])           # OpenGL camera +y = image up
    A = X
    for _ in range(4):
        w, V = np.linalg.eigh(A.T @ A)
        u = V[:, 0]
        if np.sum(np.sign(Y @ u) * (np.abs(Y @ u) > np.abs(X @ u))) < 0:
            u = -u
        A = np.where((np.abs(X @ u) <= np.abs(Y @ u))[:, None], X, Y)
    return u / np.linalg.norm(u)


def ground_up(verts, cams_up, iters=400, seed=0):
    """Normal of the dominant plane of a mesh (the surface the object stands on),
    pointing to the side that holds most of the remaining geometry.
    Returns (up, inlier fraction)."""
    rng = np.random.default_rng(seed)
    v = verts[rng.choice(len(verts), min(len(verts), 200000), replace=False)]
    ext = np.linalg.norm(v.max(0) - v.min(0))
    tol = 0.004 * ext
    best, best_n = None, 0
    for _ in range(iters):
        p = v[rng.choice(len(v), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        cnt = int((np.abs((v - p[0]) @ n) < tol).sum())
        if cnt > best_n:
            best, best_n = (n, p[0]), cnt
    n, p0 = best
    inl = np.abs((v - p0) @ n) < tol
    _, _, vt = np.linalg.svd(v[inl] - v[inl].mean(0), full_matrices=False)     # refit on inliers
    n, p0 = vt[2], v[inl].mean(0)
    side = (v[~inl] - p0) @ n
    if (side > tol).sum() < (side < -tol).sum():
        n = -n
    return n, best_n / len(v)


def pick_views(ds, cams, up, n, seed):
    C = np.array([c['c2w'][:3, 3] for c in cams])
    d = C - C.mean(0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    elev = d @ up
    fwd = np.array([-c['c2w'][:3, 2] for c in cams])
    down = fwd @ -up                                     # 1 = looking straight down
    roll = np.degrees([np.arctan2(up @ c['c2w'][:3, 0], up @ c['c2w'][:3, 1]) for c in cams])
    # prefer input views that are already upright, not from below and not top-down
    cand = []
    for max_roll, max_down in ((20, 0.75), (35, 0.85), (60, 0.95), (180, 1.01)):
        cand = [i for i in range(len(cams)) if elev[i] > -0.05 and abs(roll[i]) < max_roll and down[i] < max_down]
        if len(cand) >= n:
            break
    cand = cand or list(range(len(cams)))
    if seed is None or seed not in cand:
        seed = min(cand, key=lambda i: np.linalg.norm(d[i] - d[cand].mean(0)))
    sel, dist = [seed], np.full(len(cams), np.inf)
    while len(sel) < min(n, len(cand)):
        dist = np.minimum(dist, np.linalg.norm(d - d[sel[-1]], axis=1))
        sel.append(max(cand, key=lambda i: dist[i] if i not in sel else -1))
    return sel


def rolled_camera(c0, up, k):
    """Roll the camera about its optical axis so `up` projects to image-up.
    Returns (cam, W', H', affine) where affine maps new-canvas pixels to
    original-image pixels at scale k (for warping the input image)."""
    c2w = c0['c2w']
    x, y = c2w[:3, 0], c2w[:3, 1]
    th = float(np.arctan2(up @ x, up @ y))
    cs, sn = np.cos(th), np.sin(th)
    R = c2w.copy()
    R[:3, 0] = cs * x - sn * y
    R[:3, 1] = sn * x + cs * y
    W, H = c0['W'] * k, c0['H'] * k
    fx, fy, cx, cy = c0['fx'] * k, c0['fy'] * k, c0['cx'] * k, c0['cy'] * k
    f = 0.5 * (fx + fy)
    sx, sy = fx / f, fy / f
    Wn = int(np.ceil(abs(cs) * W + abs(sn) * H))
    Hn = int(np.ceil(abs(sn) * W + abs(cs) * H))
    ox, oy = W / 2 - cx, H / 2 - cy                      # image centre relative to pp
    a_c, b_c = (cs * ox + sn * oy) / sx, (-sn * ox + cs * oy) / sy
    cxn, cyn = Wn / 2 - a_c, Hn / 2 - b_c
    # u_old = cx + sx (cs a - sn b), v_old = cy + sy (sn a + cs b), a = u'-cxn, b = v'-cyn
    aff = (sx * cs, -sx * sn, cx - sx * cs * cxn + sx * sn * cyn,
           sy * sn, sy * cs, cy - sy * sn * cxn - sy * cs * cyn)
    return dict(fx=f, fy=f, cx=cxn, cy=cyn, c2w=R), Wn, Hn, aff, np.degrees(th)


# ---------------------------------------------------------------------------- rendering

def load_mesh(path, frame, color_path, to_world, torch):
    import trimesh
    m = trimesh.load(path, process=False)
    v = np.asarray(m.vertices, dtype=np.float64)
    if frame == 'dtu_norm':
        v = to_world(v)
    m.vertices = v
    col = None
    if color_path:
        cm = trimesh.load(color_path, process=False)
        cc = np.asarray(cm.visual.vertex_colors)[:, :3]
        cv =np.asarray(cm.vertices, dtype=np.float64)
        if frame == 'dtu_norm':
            cv = to_world(cv)
        if len(cv) == len(v) and np.abs(cv - v).max() < 1e-6:
            col = cc
        else:                                             # filtered mesh: copy from the nearest baked vertex
            from scipy.spatial import cKDTree
            dist, idx = cKDTree(cv).query(v, k=1)
            col = cc[idx]
    elif ply_has_colors(path):
        col = np.asarray(m.visual.vertex_colors)[:, :3]
    dev = 'cuda'
    vt = torch.tensor(v, dtype=torch.float32, device=dev)
    ft = torch.tensor(np.asarray(m.faces), dtype=torch.int32, device=dev)
    vn = torch.nn.functional.normalize(torch.tensor(np.asarray(m.vertex_normals), dtype=torch.float32, device=dev), dim=-1)
    ct = None if col is None else torch.tensor(col, dtype=torch.float32, device=dev) / 255.0
    return vt, ft, vn, ct, int(len(m.faces))


def render(glctx, mesh, cam, W, H, ss, near, far, rpf, torch):
    v, f, vn, col = mesh[:4]
    mvp = torch.tensor(rpf.make_mvp(cam, W, H, near, far), dtype=torch.float32, device=v.device)
    vh = torch.cat([v, torch.ones_like(v[..., :1])], -1)
    v_clip = (vh @ mvp.T).contiguous()[None]
    R_w2c = torch.tensor(np.linalg.inv(cam['c2w'])[:3, :3], dtype=torch.float32, device=v.device)
    attr = vn @ R_w2c.T
    if col is not None:
        attr = torch.cat([attr, col], -1).contiguous()
    img, mask = rpf._raster_interp_tiled(glctx, v_clip, f, attr, H * ss, W * ss)
    img, mask = torch.flip(img, dims=[0]), torch.flip(mask, dims=[0])
    n = torch.nn.functional.normalize(img[..., :3], dim=-1, eps=1e-8)
    n = torch.where(n[..., 2:3] < 0, -n, n)
    bg = torch.ones(3, device=v.device)

    def down(x):
        return x if ss == 1 else torch.nn.functional.avg_pool2d(x.permute(2, 0, 1)[None], ss, ss)[0].permute(1, 2, 0)
    out = {'normal': down(rpf.encode_normals(n) * mask + bg * (1 - mask)),
           'shaded': down(rpf.shade_clay(n) * mask + bg * (1 - mask))}
    if col is not None:
        out['colored'] = down(img[..., 3:6].clamp(0, 1) * mask + bg * (1 - mask))
    out['_mask'] = down(mask)[..., 0]
    return out


def to_pil(x):
    return Image.fromarray((x.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8))


# ---------------------------------------------------------------------------- main

def render_scene(ds, ds_name, scene, args, rc, rpf, glctx, torch):
    key = scene_key(ds, scene)
    split = 'test' if ds == 'nerf' else None
    cams, _ = rc.cams_for(ds, scene, split)
    up = scene_up(ds, cams)
    seed = None
    pk = POSTER_KEY.get((ds, scene))
    if pk and os.path.exists(POSTER_MANIFEST):
        first = json.load(open(POSTER_MANIFEST))['scenes'][pk]['order']
        first = [v for v in first if v.split(':')[0] in ('test', 'img')]
        seed = int(first[0].split(':')[1]) if first else None
    cd = np.linalg.norm(np.array([c['c2w'][:3, 3] for c in cams]), axis=1)
    near, far = max(1e-3, 0.01 * float(cd.min())), 10.0 * float(cd.max())
    to_world = None
    if ds == 'dtu':
        sm = np.load(os.path.join(rc.ROOTS['dtu'], f'scan{scene}', 'cameras.npz'))['scale_mat_0'].astype(np.float64)
        s, t = float(sm[0, 0]), sm[:3, 3]
        to_world = lambda x: x * s + t[None, :]          # noqa: E731

    want = [m for m in METHODS if m in args.methods]
    meshes, info = {}, {}
    for m in want:
        spec = METHODS[m][1](ds, scene)
        if spec is None or not os.path.exists(spec[0]):
            continue
        t0 = time.time()
        meshes[m] = load_mesh(spec[0], spec[1], spec[2], to_world, torch)
        info[m] = dict(mesh=spec[0], triangles=meshes[m][4], colored=meshes[m][3] is not None)
        print(f'  [{key}] {m}: {meshes[m][4]} faces, colors {meshes[m][3] is not None} ({time.time() - t0:.0f}s)', flush=True)

    up_src = 'cameras'
    cam_up_share = float(np.mean([abs(np.degrees(np.arctan2(up @ c['c2w'][:3, 0], up @ c['c2w'][:3, 1]))) < 10 for c in cams]))
    if ds == 'bmvs' and 'ours' in meshes and cam_up_share < 0.8:
        # BlendedMVS photos are taken at any roll, so camera axes do not give the up
        # direction. Use the ground the object stands on (dominant plane of our mesh).
        n, frac = ground_up(meshes['ours'][0].cpu().numpy().astype(np.float64), up)
        print(f'  [{key}] ground plane inliers {frac:.2f}', flush=True)
        if frac > 0.08:
            up, up_src = n, f'ground plane ({frac:.2f} of vertices)'
    if up_src == 'cameras':
        up_src = f'cameras ({cam_up_share:.2f} level)'
    if key in UP_MANUAL:
        up, up_src = np.asarray(UP_MANUAL[key], float), 'manual'
    up = up * (1.0 if key not in UP_FLIP else -1.0)
    views = pick_views(ds, cams, up, args.views, seed)
    sdir = os.path.join(OUT, key)
    entry = dict(id=key, dataset=ds, scene=scene, methods=info, up=up.tolist(), up_source=up_src, views=[])
    for vi in views:
        c0 = dict(cams[vi])
        g = rc.gt_rgba(ds, scene, split or 'img', vi)
        if ds == 'dtu':
            gh, gw = g.shape[:2]
            c0['cx'] -= c0['W'] - gw
            c0['cy'] -= c0['H'] - gh
            c0['W'], c0['H'] = gw, gh
        k = args.res / max(c0['W'], c0['H'])
        cam, Wn, Hn, aff, roll = rolled_camera(c0, up, k)
        gimg = Image.fromarray(g).resize((round(c0['W'] * k), round(c0['H'] * k)), Image.LANCZOS)
        gw_ = gimg.transform((Wn, Hn), Image.AFFINE, aff, resample=Image.BICUBIC, fillcolor=(0, 0, 0, 0))
        ga = np.asarray(gw_)[..., 3] > 127
        rend = {m: render(glctx, meshes[m], cam, Wn, Hn, args.ss, near, far, rpf, torch) for m in meshes}
        om = (rend['ours']['_mask'] > 0.5).cpu().numpy()
        iou = float((om & ga).sum()) / max(1, float((om | ga).sum()))
        ys, xs = np.nonzero(om | ga)
        p = round(args.pad * max(Wn, Hn))
        box = (max(0, xs.min() - p), max(0, ys.min() - p), min(Wn, xs.max() + 1 + p), min(Hn, ys.max() + 1 + p))
        cw, ch = box[2] - box[0], box[3] - box[1]
        sc = min(1.0, args.max_side / max(cw, ch))
        ow, oh = round(cw * sc), round(ch * sc)
        vid = f'v{vi}'
        vdir = os.path.join(sdir, vid)
        os.makedirs(vdir, exist_ok=True)

        def save(im, name, q=args.quality):
            im.crop(box).resize((ow, oh), Image.LANCZOS).save(os.path.join(vdir, name), 'WEBP', quality=q, method=6)
        for m, r in rend.items():
            for mode in ('normal', 'shaded', 'colored'):
                if mode in r:
                    save(to_pil(r[mode]), f'{m}_{mode}.webp')
        white = Image.new('RGBA', gw_.size, (255, 255, 255, 255))
        save(Image.alpha_composite(white, gw_).convert('RGB'), 'gt.webp')
        th = to_pil(rend['ours']['shaded']).crop(box)
        th.thumbnail((args.thumb, args.thumb), Image.LANCZOS)
        th.save(os.path.join(vdir, 'thumb.webp'), 'WEBP', quality=70, method=6)
        entry['views'].append(dict(id=vid, camera=int(vi), w=ow, h=oh, roll_deg=round(roll, 1), gt_iou=round(iou, 3),
                                   methods=[m for m in rend if m != 'ours']))
        print(f'  [{key}] view {vi}: roll {roll:+.0f} deg, {ow}x{oh}, ours-vs-input mask IoU {iou:.3f}', flush=True)
        del rend
        torch.cuda.empty_cache()
    del meshes
    torch.cuda.empty_cache()
    json.dump(entry, open(os.path.join(sdir, 'scene.json'), 'w'), indent=1)


def merge():
    scores = json.load(open(os.path.join(SITE, 'tools', 'scores.json')))
    data = {'methods': {m: METHODS[m][0] for m in METHODS if m not in HIDDEN}, 'metrics': scores['metrics'], 'datasets': []}
    for ds, ds_name, scenes in DATASETS:
        d = {'id': ds, 'name': ds_name, 'scenes': []}
        for scene in scenes:
            p = os.path.join(OUT, scene_key(ds, scene), 'scene.json')
            if not os.path.exists(p):
                print('missing', p)
                continue
            e = json.load(open(p))
            e['methods'] = {m: v for m, v in e['methods'].items() if m not in HIDDEN}
            for v in e['views']:
                v['methods'] = [m for m in v['methods'] if m not in HIDDEN]
            name = f'Scan {scene}' if ds == 'dtu' else scene.capitalize()
            sc = scores['scores'].get(ds, {})
            d['scenes'].append(dict(
                id=e['id'], name=name,
                triangles={m: v['triangles'] for m, v in e['methods'].items()},
                colored=[m for m, v in e['methods'].items() if v['colored']],
                scores={m: sc.get(m, {}).get(scene) for m in e['methods']},
                notes={m: n for m, n in scores.get('notes', {}).get(ds, {}).items() if m in e['methods']},
                views=[dict(id=v['id'], w=v['w'], h=v['h'], methods=v['methods']) for v in e['views']]))
        data['datasets'].append(d)
    with open(os.path.join(OUT, 'data.js'), 'w') as f:
        f.write('// Generated by tools/render_results.py --merge (scene.json files + tools/scores.json).\n')
        f.write('window.ADELE_RESULTS = ' + json.dumps(data, separators=(',', ':')) + ';\n')
    print('wrote data.js with', sum(len(d['scenes']) for d in data['datasets']), 'scenes')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', nargs='*', default=None, help='ds-scene keys, e.g. dtu-24 bmvs-cow (default all)')
    ap.add_argument('--methods', nargs='*', default=list(METHODS))
    ap.add_argument('--views', type=int, default=3)
    ap.add_argument('--res', type=int, default=1600, help='long side of the original frame at render scale')
    ap.add_argument('--ss', type=int, default=2)
    ap.add_argument('--max_side', type=int, default=1000)
    ap.add_argument('--quality', type=int, default=78)
    ap.add_argument('--thumb', type=int, default=112)
    ap.add_argument('--pad', type=float, default=0.03)
    ap.add_argument('--merge', action='store_true')
    args = ap.parse_args()
    if args.merge:
        return merge()
    if 'ours' not in args.methods:
        args.methods = ['ours'] + args.methods          # ours defines the crop
    rc, _ = setup_imports()
    import torch
    import nvdiffrast.torch as dr
    import render_paper_figures as rpf
    glctx = dr.RasterizeCudaContext()
    todo = [(ds, name, s) for ds, name, ss in DATASETS for s in ss
            if args.scenes is None or scene_key(ds, s) in args.scenes]
    for ds, name, s in todo:
        t0 = time.time()
        try:
            render_scene(ds, name, s, args, rc, rpf, glctx, torch)
        except Exception as e:                            # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f'!! {scene_key(ds, s)} failed: {e}', flush=True)
        print(f'[{scene_key(ds, s)}] done in {time.time() - t0:.0f}s', flush=True)
    print('done.', flush=True)


if __name__ == '__main__':
    main()
