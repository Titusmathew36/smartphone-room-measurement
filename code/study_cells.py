### CELL 1
# 1. SETUP: tools, the model's code, the dataset's download script (GPU: Kaggle T4)
import subprocess, sys, os, time, glob, json, gc, shutil
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True); print((r.stdout + r.stderr)[-800:])
W, DATA = "/kaggle/working", "/tmp/ARK"            # results in /kaggle/working (kept), raw data in /tmp (large, deleted per room)
OUT = f"{W}/out"; os.makedirs(OUT, exist_ok=True)
sh("pip -q install plyfile 2>&1 | tail -2")
if not os.path.exists("/tmp/ARKitScenes"): sh("git clone -q https://github.com/apple/ARKitScenes.git /tmp/ARKitScenes")
if not os.path.exists("/tmp/map-anything"): sh("git clone -q https://github.com/facebookresearch/map-anything.git /tmp/map-anything && cd /tmp/map-anything && pip install -q -e . 2>&1 | tail -3")
sys.path.insert(0, "/tmp/map-anything")
import numpy as np, pandas as pd, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
print("torch", torch.__version__, "| GPU:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
sh("cd /tmp/map-anything && git rev-parse HEAD; cd /tmp/ARKitScenes && git rev-parse HEAD")

### CELL 2
# 2. DATA: ARKitScenes metadata and the rooms in this study (12 from the pilot + 18 new, random seed 1, one video per visit)
import urllib.request, io
meta = pd.read_csv(io.BytesIO(urllib.request.urlopen("https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw/metadata.csv", timeout=60).read()))
mi = meta.set_index("video_id")
train = meta[(meta.fold == "Training") & meta.visit_id.notna()]
laser = train[train.has_laser_scanner_point_clouds.astype(bool) & train.sky_direction.notna()]
PILOT = ["41418135", "41418140", "41418155", "47333462", "42898447", "47115361", "47332177", "42897631", "47332691", "47430293", "47895864", "47895661"]
used = mi.loc[[int(r) for r in PILOT], "visit_id"].tolist()
new = laser[~laser.visit_id.isin(used)].drop_duplicates("visit_id").sample(18, random_state=1)
ROOMS = PILOT + new.video_id.astype(int).astype(str).tolist()
pd.DataFrame({"video_id": ROOMS, "visit_id": [int(mi.loc[int(v), "visit_id"]) for v in ROOMS], "sky": [mi.loc[int(v), "sky_direction"] for v in ROOMS],
              "group": ["pilot"] * 12 + ["new"] * 18}).to_csv(f"{OUT}/rooms_used.csv", index=False)
print(len(ROOMS), "rooms:", ROOMS)

### CELL 3
# 3. FUNCTIONS: download, phone poses and lens (intrinsics), image rotation, laser ground truth, ceiling height
from plyfile import PlyData
import cv2

def download(v, force=False):
    if os.path.exists(f"{DATA}/raw/Training/{v}/lowres_wide.traj") and not force: return
    sh(f"cd /tmp/ARKitScenes && python3 download_data.py raw --split Training --video_id {v} --download_dir {DATA} "
       f"--raw_dataset_assets lowres_wide lowres_wide_intrinsics lowres_wide.traj lowres_depth --download_laser_scanner_point_cloud 2>&1 | tail -1")

def aa2R(a):
    th = np.linalg.norm(a); k = a / (th + 1e-12); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)

def read_traj(v):   # ARKitScenes stores world-to-camera; the dataset's own loader inverts it to camera-to-world (OpenCV camera axes)
    T = {}
    for l in open(f"{DATA}/raw/Training/{v}/lowres_wide.traj"):
        x = list(map(float, l.split()))
        if len(x) != 7: continue
        E = np.eye(4); E[:3, :3] = aa2R(np.array(x[1:4])); E[:3, 3] = x[4:7]
        T[round(x[0], 3)] = np.linalg.inv(E)
    return T

def pose_at(T, keys, ts): return T[keys[int(np.argmin(np.abs(keys - ts)))]]

def read_K(v, ts):
    for d in (0, -0.001, 0.001):
        f = f"{DATA}/raw/Training/{v}/lowres_wide_intrinsics/{v}_{ts + d:.3f}.pincam"
        if os.path.exists(f):
            w, h, fx, fy, cx, cy = np.loadtxt(f); return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), int(w), int(h)
    raise FileNotFoundError(v, ts)

# turn a sideways frame upright, and change the lens matrix K and the camera pose to match (so all inputs stay consistent)
ROT = {"Up": None, "Left": cv2.ROTATE_90_CLOCKWISE, "Right": cv2.ROTATE_90_COUNTERCLOCKWISE, "Down": cv2.ROTATE_180}
def rotate(img, K, c2w, sky):
    h, w = img.shape[:2]; fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if sky == "Up": return img, K, c2w
    if sky == "Left":    # 90 deg clockwise: u' = h-1-v, v' = u
        Kn = np.array([[fy, 0, h - 1 - cy], [0, fx, cx], [0, 0, 1.0]]); Rn = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])
    elif sky == "Right": # 90 deg counter-clockwise: u' = v, v' = w-1-u
        Kn = np.array([[fy, 0, cy], [0, fx, w - 1 - cx], [0, 0, 1.0]]); Rn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    else:                # 180 deg
        Kn = np.array([[fx, 0, w - 1 - cx], [0, fy, h - 1 - cy], [0, 0, 1.0]]); Rn = np.diag([-1.0, -1.0, 1.0])
    M = np.eye(4); M[:3, :3] = Rn
    return cv2.rotate(img, ROT[sky]), Kn, c2w @ M

def laser_cloud(v):
    vis = int(mi.loc[int(v), "visit_id"]); G = []
    for f in sorted(glob.glob(f"{DATA}/laser_scanner_point_clouds/{vis}/*.ply")):
        d = PlyData.read(f)["vertex"].data
        p = np.stack([np.asarray(d["x"][::30]), np.asarray(d["y"][::30]), np.asarray(d["z"][::30])], 1).astype(np.float64)
        pf = f.replace(".ply", "_pose.txt"); T = np.loadtxt(pf, delimiter=",").reshape(4, 4) if os.path.exists(pf) else np.eye(4)
        G.append(p @ T[:3, :3].T + T[:3, 3])
    return np.vstack(G)

# Ceiling height = gap between the floor peak (lowest part of the cloud) and the ceiling peak (highest part).
# Same rule for the laser and for every model output. A side with too few points means that surface was not seen: no height.
def floor_ceiling(y, bw=0.02, band=0.35, min_share=0.01):
    lo, hi = np.percentile(y, 1), np.percentile(y, 99)
    if hi - lo < 0.5: return np.nan, np.nan, np.nan
    h, e = np.histogram(y, bins=np.arange(lo, hi + bw, bw)); c = (e[:-1] + e[1:]) / 2
    fl, ce = np.where(c <= lo + band * (hi - lo))[0], np.where(c >= hi - band * (hi - lo))[0]
    i, j = fl[np.argmax(h[fl])], ce[np.argmax(h[ce])]
    if h[i] < min_share * len(y) or h[j] < min_share * len(y): return np.nan, c[i], c[j]
    return c[j] - c[i], c[i], c[j]

def gt_height(G):  # laser: the vertical axis is the one with the smallest 1-99 percentile spread
    spread = np.percentile(G, 99, axis=0) - np.percentile(G, 1, axis=0); ax = int(np.argmin(spread))
    return floor_ceiling(G[:, ax])[0], ax, spread

def umeyama(src, dst):   # dst ~ s * R @ src + t
    mu_s, mu_d = src.mean(0), dst.mean(0); S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src)); Sg = np.eye(3); Sg[2, 2] = np.sign(np.linalg.det(U) * np.linalg.det(Vt))
    R = U @ Sg @ Vt; s = np.trace(np.diag(sig) @ Sg) / (S ** 2).sum(1).mean(); return s, R, mu_d - s * R @ mu_s

### CELL 4
# 4. SELF-CHECK of the rotation maths: a 3D point must land on the same pixel before and after rotating image, K and pose
rng = np.random.default_rng(0)
for sky in ["Left", "Right", "Down"]:
    K = np.array([[211.0, 0, 127.3], [0, 212.0, 95.1], [0, 0, 1]]); c2w = np.eye(4); c2w[:3, :3] = aa2R(rng.normal(size=3)); c2w[:3, 3] = rng.normal(size=3)
    img = np.zeros((192, 256, 3), np.uint8); X = c2w[:3, :3] @ np.array([0.3, -0.2, 2.0]) + c2w[:3, 3]
    def proj(K, c2w): Xc = np.linalg.inv(c2w)[:3, :3] @ X + np.linalg.inv(c2w)[:3, 3]; return (K @ Xc)[:2] / Xc[2]
    u, v = np.round(proj(K, c2w)).astype(int); img[v, u] = 255
    im2, K2, P2 = rotate(img, K, c2w, sky); v2, u2 = np.argwhere(im2[..., 0] == 255)[0]
    print(sky, "pixel after rotation", (u2, v2), "projected with new K and pose", np.round(proj(K2, P2), 1))

### CELL 5
# 5. RUN. For each room: laser ground truth, then 3 repeats x 4 windows x 4 frames, each window in three input settings:
#    A  camera only              (images)                          - height uses only the phone's gravity sensor (accelerometer) to know which way is up
#    B  camera + lens            (images + intrinsics)             - every phone knows its own lens; still no motion tracking
#    C  camera + lens + tracking (images + intrinsics + ARKit poses) - what a normal phone without LiDAR has
#    D  camera only, then aligned to tracking afterwards (the pilot's method), for comparison
from mapanything.models import MapAnything
from mapanything.utils.image import load_images, preprocess_inputs
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = MapAnything.from_pretrained("facebook/map-anything").to(dev).eval()
KW = dict(memory_efficient_inference=True, use_amp=(dev == "cuda"), amp_dtype="fp16", apply_mask=True, mask_edges=True, apply_confidence_mask=False)
NWIN, KF, REPEATS, WIDTH = 4, 4, 3, 0.18
ROOM_CSV, WIN_CSV = f"{OUT}/per_room_repeat.csv", f"{OUT}/per_window.csv"
done = set(pd.read_csv(ROOM_CSV).scene.astype(str)) if os.path.exists(ROOM_CSV) else set()
os.makedirs(f"{OUT}/clouds", exist_ok=True)   # small samples of every 3D output are kept, so the height step can be re-checked later without the GPU

def run(views):
    with torch.no_grad(): pr = model.infer(views, **KW)
    P = np.vstack([p["pts3d"][0].float().cpu().numpy()[p["mask"][0, ..., 0].cpu().numpy().astype(bool)] for p in pr])
    Cp = np.stack([p["camera_poses"][0].float().cpu().numpy() for p in pr])
    Pc = [p["pts3d_cam"][0].float().cpu().numpy()[p["mask"][0, ..., 0].cpu().numpy().astype(bool)] for p in pr]; del pr; return P, Cp, Pc

def depth_err(Pc, Ks, Ds):   # each predicted point, in its own camera, projected with the true lens onto the phone's LiDAR depth map
    r = []
    for pc, K, D in zip(Pc, Ks, Ds):
        pc = pc[pc[:, 2] > 0.05]; uv = pc @ K.T; u = np.round(uv[:, 0] / uv[:, 2]).astype(int); v = np.round(uv[:, 1] / uv[:, 2]).astype(int)
        ok = (u >= 0) & (v >= 0) & (u < D.shape[1]) & (v < D.shape[0]); g = np.zeros(len(pc)); g[ok] = D[v[ok], u[ok]]
        ok &= g > 0.1; r.append(pc[ok, 2] / g[ok])
    r = np.concatenate(r) if r else np.array([])
    if len(r) < 100: return np.nan, np.nan, np.nan
    return float(np.mean(np.abs(r - 1))), float(np.mean(np.maximum(r, 1 / r) < 1.25)), float(np.median(r))   # AbsRel, delta<1.25, median scale

def rel_rot_err(Rm, poses):   # mean angle (deg) between the model's and the phone's camera-to-camera rotations
    e = []
    for i in range(1, len(poses)):
        A = Rm[0].T @ Rm[i]; B = poses[0][:3, :3].T @ poses[i][:3, :3]
        e.append(np.degrees(np.arccos(np.clip((np.trace(A @ B.T) - 1) / 2, -1, 1))))
    return float(np.mean(e))

def model_cams(Cp, poses):   # read the model's camera poses as camera-to-world, or as world-to-camera if that matches the phone better
    Rcw, Ccw = Cp[:, :3, :3], Cp[:, :3, 3]
    Rinv = np.transpose(Rcw, (0, 2, 1)); Cinv = -np.einsum("nij,nj->ni", Rinv, Ccw)
    e1, e2 = rel_rot_err(Rcw, poses), rel_rot_err(Rinv, poses)
    return (Rcw, Ccw, "cam2world", e1) if e1 <= e2 else (Rinv, Cinv, "world2cam", e2)

def rot_avg(Ms):   # closest rotation to the mean of several rotation matrices
    U, _, Vt = np.linalg.svd(np.sum(Ms, axis=0)); return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt

def up_from_gravity(Rm, poses):   # gravity sensor only: "up" seen from each camera, carried into the model's frame
    u = np.mean([Rm[i] @ poses[i][:3, :3].T @ np.array([0, 1.0, 0]) for i in range(len(poses))], axis=0); return u / np.linalg.norm(u)

def align_to_tracking(Rm, Cm, poses):   # rotation from camera orientations (robust when the cameras move in a line), then scale and shift from positions
    R = rot_avg([poses[i][:3, :3] @ Rm[i].T for i in range(len(poses))]); Pt = np.stack([p[:3, 3] for p in poses])
    a, b = (Cm - Cm.mean(0)) @ R.T, Pt - Pt.mean(0); s = float((a * b).sum() / (a * a).sum()); return s, R, Pt.mean(0) - s * R @ Cm.mean(0)

def fc_dbg(y):   # why a height may be missing: 1-99% spread, and the floor and ceiling peak shares (%)
    lo, hi = np.percentile(y, 1), np.percentile(y, 99)
    if hi - lo < 0.5: return round(float(hi - lo), 3), 0.0, 0.0
    h, e = np.histogram(y, bins=np.arange(lo, hi + 0.02, 0.02)); c = (e[:-1] + e[1:]) / 2
    fl, ce = c <= lo + 0.35 * (hi - lo), c >= hi - 0.35 * (hi - lo)
    return round(float(hi - lo), 3), round(100 * h[fl].max() / len(y), 2), round(100 * h[ce].max() / len(y), 2)

def sub(P, n=400000, seed=0):
    return P if len(P) <= n else P[np.random.default_rng(seed).choice(len(P), n, replace=False)]

for v in ROOMS + ROOMS:   # second pass retries any room that failed the first time
    done = set(pd.read_csv(ROOM_CSV).scene.astype(str)) if os.path.exists(ROOM_CSV) else set()
    if v in done: continue
    t0 = time.time()
    try:
        download(v); sky = mi.loc[int(v), "sky_direction"]
        if len(glob.glob(f"{DATA}/raw/Training/{v}/lowres_wide/*.png")) < 50: download(v, force=True)   # one retry if the frames did not arrive
        G = laser_cloud(v); gt, gax, spread = gt_height(G); del G; gc.collect()
        T = read_traj(v); keys = np.array(sorted(T)); fr = sorted(glob.glob(f"{DATA}/raw/Training/{v}/lowres_wide/*.png")); n = len(fr)
        rows, wrows = [], []
        for r in range(REPEATS):
            rng = np.random.default_rng(100 + r); starts = np.linspace(0.08, 0.92 - WIDTH, NWIN) + rng.uniform(-0.03, 0.03, NWIN)
            mergedC, mergedD, hA, hB, sA, sB, rmse = [], [], [], [], [], [], []
            for w, a in enumerate(np.clip(starts, 0.0, 1.0 - WIDTH)):
                sel = [fr[i] for i in np.linspace(int(a * n), int((a + WIDTH) * n) - 1, KF).astype(int)]
                imgs, Ks, poses, paths, Ds = [], [], [], [], []
                os.makedirs(f"/tmp/rot/{v}", exist_ok=True)
                for f in sel:
                    ts = float(os.path.basename(f).rsplit("_", 1)[1][:-4]); K, _, _ = read_K(v, ts)
                    im, K2, P2 = rotate(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB), K, pose_at(T, keys, ts), sky)
                    imgs.append(im); Ks.append(K2); poses.append(P2)
                    dp = f.replace("lowres_wide", "lowres_depth"); D = cv2.imread(dp, cv2.IMREAD_UNCHANGED) if os.path.exists(dp) else None
                    Ds.append(np.zeros(im.shape[:2]) if D is None else (D.astype(np.float64) / 1000.0 if ROT[sky] is None else cv2.rotate(D, ROT[sky]).astype(np.float64) / 1000.0))
                    p = f"/tmp/rot/{v}/{os.path.basename(f)}"; cv2.imwrite(p, cv2.cvtColor(im, cv2.COLOR_RGB2BGR)); paths.append(p)
                Ctrue = np.stack([p[:3, 3] for p in poses])
                # A: images only
                PA, TA, QA = run(load_images(paths)); RA, CA, convA, rotA = model_cams(TA, poses); s, R, t = align_to_tracking(RA, CA, poses); rm = float(np.sqrt(((s * CA @ R.T + t - Ctrue) ** 2).sum(1).mean()))
                yA = sub(PA) @ up_from_gravity(RA, poses); ha = floor_ceiling(yA)[0]; dA = fc_dbg(yA); mergedD.append(sub(s * PA @ R.T + t, 150000))
                # B: images + lens
                vb = preprocess_inputs([{"img": torch.from_numpy(im).float(), "intrinsics": torch.tensor(K, dtype=torch.float32)} for im, K in zip(imgs, Ks)])
                PB, TB, QB = run(vb); RB, CB, convB, rotB = model_cams(TB, poses); sb, Rb, tb = align_to_tracking(RB, CB, poses); yB = sub(PB) @ up_from_gravity(RB, poses); hb = floor_ceiling(yB)[0]; dB = fc_dbg(yB)
                # C: images + lens + phone tracking (poses in metres)
                vc = preprocess_inputs([{"img": torch.from_numpy(im).float(), "intrinsics": torch.tensor(K, dtype=torch.float32),
                                         "camera_poses": torch.tensor(P, dtype=torch.float32), "is_metric_scale": torch.tensor([True])} for im, K, P in zip(imgs, Ks, poses)])
                PC, TC, QC = run(vc); CC = TC[:, :3, 3]; hc_win = floor_ceiling(sub(PC)[:, 1])[0]; mergedC.append(sub(PC, 150000))
                cpos_err = float(np.sqrt(((CC - Ctrue) ** 2).sum(1).mean()))
                wrows.append(dict(scene=v, repeat=r, window=w, start=round(float(a), 3), gt_m=gt, A_h=ha, B_h=hb, C_h=hc_win, A_s=s, B_s=sb,
                                  A_len_err_pct=(1 / s - 1) * 100, B_len_err_pct=(1 / sb - 1) * 100, A_align_rmse=rm, C_cam_pos_err=cpos_err,
                                  baseline_m=float(np.ptp(Ctrue, axis=0).max()), A_conv=convA, A_rot_err_deg=rotA, B_conv=convB, B_rot_err_deg=rotB,
                                  **{f"{c}_{m}": x for c, Q in (("A", QA), ("B", QB), ("C", QC)) for m, x in zip(("absrel", "d125", "zscale"), depth_err(Q, Ks, Ds))},
                                  A_dbg=dA, B_dbg=dB, C_dbg=fc_dbg(sub(PC)[:, 1]), D_dbg=fc_dbg(sub(s * PA @ R.T + t)[:, 1])))
                if r == 0 and w == 0: print("  first window:", {k: wrows[-1][k] for k in ["gt_m", "A_h", "B_h", "C_h", "A_s", "A_conv", "A_rot_err_deg", "A_dbg", "C_dbg", "D_dbg", "A_absrel", "B_absrel", "C_absrel", "A_zscale", "C_zscale"]}, flush=True)
                np.savez_compressed(f"{OUT}/clouds/{v}_r{r}_w{w}.npz", PA=sub(PA, 30000).astype(np.float16), PB=sub(PB, 30000).astype(np.float16), PC=sub(PC, 30000).astype(np.float16),
                                    TA=TA, TB=TB, TC=TC, poses=np.stack(poses), K=np.stack(Ks), gt=gt)
                hA.append(ha); hB.append(hb); sA.append(s); sB.append(sb); rmse.append(rm)
                del PA, PB, PC, QA, QB, QC; gc.collect(); torch.cuda.empty_cache() if dev == "cuda" else None
            hC = floor_ceiling(np.vstack(mergedC)[:, 1])[0]; hD = floor_ceiling(np.vstack(mergedD)[:, 1])[0]
            rows.append(dict(scene=v, repeat=r, sky=sky, frames=len(fr), gt_m=gt, gt_axis=gax, A_h=np.nanmedian(hA) if np.isfinite(hA).any() else np.nan,
                             B_h=np.nanmedian(hB) if np.isfinite(hB).any() else np.nan, C_h=hC, D_h=hD,
                             A_len_err_pct=float(np.median((1 / np.array(sA) - 1) * 100)), B_len_err_pct=float(np.median((1 / np.array(sB) - 1) * 100)),
                             A_align_rmse=float(np.median(rmse))))
        pd.DataFrame(rows).to_csv(ROOM_CSV, mode="a", header=not os.path.exists(ROOM_CSV), index=False)
        pd.DataFrame(wrows).to_csv(WIN_CSV, mode="a", header=not os.path.exists(WIN_CSV), index=False)
        print(v, f"gt {gt:.3f}", " | ".join(f"{k} {np.nanmean([x[k] for x in rows]):.3f}" for k in ["A_h", "B_h", "C_h", "D_h"]), f"| {time.time() - t0:.0f}s", flush=True)
    except Exception as e:
        import traceback; tb = traceback.extract_tb(e.__traceback__)[-1]
        print(v, "FAILED:", type(e).__name__, str(e)[:300], "| line", tb.lineno, tb.line, "| frames", len(glob.glob(f"{DATA}/raw/Training/{v}/lowres_wide/*.png")), flush=True)
        with open(f"{OUT}/failures.txt", "a") as fh: fh.write(f"{v}\t{type(e).__name__}\t{str(e)[:300]}\n")
    finally:
        shutil.rmtree(f"{DATA}/raw/Training/{v}", ignore_errors=True); shutil.rmtree(f"/tmp/rot/{v}", ignore_errors=True)
        vis = mi.loc[int(v), "visit_id"]; shutil.rmtree(f"{DATA}/laser_scanner_point_clouds/{int(vis)}", ignore_errors=True)

### CELL 6
# 6. RESULTS: error per condition (mean over 3 repeats per room), spread across repeats, statistical tests, figures
from scipy.stats import wilcoxon, binomtest
rr = pd.read_csv(ROOM_CSV); rr["scene"] = rr.scene.astype(str)
NAMES = {"A_h": "A camera only", "B_h": "B camera + lens", "C_h": "C camera + lens + tracking", "D_h": "D camera only, aligned afterwards"}
for k in NAMES:
    rr[k + "_err_cm"] = (rr[k] - rr.gt_m) * 100; rr[k + "_err_pct"] = (rr[k] / rr.gt_m - 1) * 100
room = rr.groupby("scene").agg(gt_m=("gt_m", "first"), **{f"{k}_err_cm": (f"{k}_err_cm", "mean") for k in NAMES}, **{f"{k}_err_pct": (f"{k}_err_pct", "mean") for k in NAMES},
                               **{f"{k}_sd_cm": (f"{k}_err_cm", "std") for k in NAMES}, A_len_err_pct=("A_len_err_pct", "mean"), B_len_err_pct=("B_len_err_pct", "mean"))
room.to_csv(f"{OUT}/per_room_mean.csv")
S = []
for k, nm in NAMES.items():
    e = room[f"{k}_err_cm"].dropna(); p = room[f"{k}_err_pct"].dropna().abs()
    S.append(dict(condition=nm, rooms_with_height=f"{len(e)} of {len(room)}", median_abs_err_cm=round(e.abs().median(), 1), mean_abs_err_cm=round(e.abs().mean(), 1),
                  sd_abs_err_cm=round(e.abs().std(), 1), mean_signed_err_cm=round(e.mean(), 1), median_abs_err_pct=round(p.median(), 1),
                  within_5pct=f"{(p <= 5).sum()} of {len(p)}", within_10pct=f"{(p <= 10).sum()} of {len(p)}",
                  repeat_sd_cm_median=round(room[f'{k}_sd_cm'].median(), 1)))
summary = pd.DataFrame(S); summary.to_csv(f"{OUT}/summary.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
print("CEILING HEIGHT ERROR vs LASER (per room = mean of 3 repeats)\n", summary.to_string(index=False))
T = []
for a, b in [("A_h", "C_h"), ("B_h", "C_h"), ("A_h", "B_h"), ("A_h", "D_h"), ("D_h", "C_h")]:
    d = room[[f"{a}_err_cm", f"{b}_err_cm"]].dropna()
    if len(d) >= 5:
        w = wilcoxon(d.iloc[:, 0].abs(), d.iloc[:, 1].abs())
        T.append(dict(test=f"|error| {NAMES[a]} vs {NAMES[b]}", rooms=len(d), median_diff_cm=round((d.iloc[:, 0].abs() - d.iloc[:, 1].abs()).median(), 1), W=w.statistic, p=round(w.pvalue, 4)))
for k in ["A_len_err_pct", "B_len_err_pct"]:
    x = room[k].dropna(); bt = binomtest(int((x > 0).sum()), len(x))
    T.append(dict(test=f"sign test: {k} > 0 (model measures too long)", rooms=len(x), median_diff_cm=round(x.median(), 1), W=int((x > 0).sum()), p=round(bt.pvalue, 4)))
wn = pd.read_csv(WIN_CSV); wn["scene"] = wn.scene.astype(str)
dr = wn.groupby("scene")[[f"{c}_{m}" for c in "ABC" for m in ("absrel", "d125", "zscale")]].mean(); dr.to_csv(f"{OUT}/per_room_depth.csv")
DS = [dict(condition=NAMES[c + "_h"], rooms=int(dr[f"{c}_absrel"].notna().sum()), AbsRel_median=round(dr[f"{c}_absrel"].median(), 3), AbsRel_mean=round(dr[f"{c}_absrel"].mean(), 3),
           delta125_mean=round(dr[f"{c}_d125"].mean(), 3), depth_scale_median=round(dr[f"{c}_zscale"].median(), 3),
           scale_off_more_than_10pct=f"{int(((dr[f'{c}_zscale'] - 1).abs() > 0.10).sum())} of {int(dr[f'{c}_zscale'].notna().sum())}") for c in "ABC"]
depth_summary = pd.DataFrame(DS); depth_summary.to_csv(f"{OUT}/depth_summary.csv", index=False)
print("\nDEPTH ERROR vs the phone's LiDAR depth (per room = mean of its windows)\n", depth_summary.to_string(index=False))
for a, b in [("A", "C"), ("B", "C"), ("A", "B")]:
    d = dr[[f"{a}_absrel", f"{b}_absrel"]].dropna()
    if len(d) >= 5:
        w = wilcoxon(d.iloc[:, 0], d.iloc[:, 1]); T.append(dict(test=f"depth AbsRel {a} vs {b}", rooms=len(d), median_diff_cm=round((d.iloc[:, 0] - d.iloc[:, 1]).median(), 3), W=w.statistic, p=round(w.pvalue, 4)))
tests = pd.DataFrame(T); tests.to_csv(f"{OUT}/tests.csv", index=False); print("\nTESTS\n", tests.to_string(index=False))
print("\nPER ROOM (cm; mean over repeats)\n", room.round(1).to_string())
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
data = [room[f"{k}_err_cm"].dropna().values for k in NAMES]
ax[0].boxplot(data, labels=["A", "B", "C", "D"], showfliers=False)
for i, d in enumerate(data): ax[0].scatter(np.full(len(d), i + 1) + np.random.default_rng(i).uniform(-.12, .12, len(d)), d, s=12, color="k")
ax[0].axhline(0, color="gray", lw=0.8); ax[0].set_ylabel("ceiling height error (cm)"); ax[0].set_xlabel("A camera, B + lens, C + lens + tracking, D camera aligned after")
ax[1].hist(room.A_len_err_pct.dropna(), bins=12, color="#c05621", alpha=.7, label="A camera only"); ax[1].hist(room.B_len_err_pct.dropna(), bins=12, color="#2b6cb0", alpha=.6, label="B camera + lens")
ax[1].axvline(0, color="k", lw=0.8); ax[1].set_xlabel("model length error (%)"); ax[1].set_ylabel("rooms"); ax[1].legend(frameon=False)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_results.png", dpi=200); plt.savefig(f"{OUT}/fig_results.pdf"); plt.show()
open(f"{OUT}/run_log.txt", "w").write(f"python {sys.version.split()[0]} | torch {torch.__version__} | device {dev} {torch.cuda.get_device_name(0) if dev=='cuda' else ''} | rooms {len(ROOMS)} | windows {NWIN} x frames {KF} x repeats {REPEATS}\n")
shutil.make_archive(f"{W}/results", "zip", OUT); print(sorted(os.listdir(OUT)))
