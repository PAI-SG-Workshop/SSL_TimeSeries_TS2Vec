"""slam.py - state estimation / LiDAR odometry / place recognition on KITTI tracking (CPU), S-run checks.

    python p1/slam.py --model kissicp     # kissicp | icp | scancontext | teaser | ekf | ukf | factorgraph | octomap
Ground truth: OXTS poses of the KITTI tracking training sequences (devkit conversion). Sequences 0000, 0004, 0011
(first 200 frames). Each model is compared with a trivial reference:
  kissicp / icp   LiDAR odometry (frame to frame / frame to local map); ATE after rigid alignment  <  ATE of
                  standing still. KISS-ICP (Vizzo et al. 2023, pip kiss-icp), point-to-plane ICP (Open3D)
  teaser          TEASER++ (Yang et al. 2020) global registration of frames 10 apart on FPFH matches; rotation
                  error < 5 deg on > 50 % of pairs (pip teaserpp-python)
  scancontext     Scan Context (Kim & Kim 2018) descriptors: distance to the next frame < to a frame 50 later;
                  AUROC > 0.6
  ekf / ukf / factorgraph   2D pose from OXTS speed + yaw rate (noisy) fused with noisy GPS (sigma 2 m);
                  position RMSE < raw GPS RMSE. EKF / UKF own implementations (unicycle model);
                  factor graph = GTSAM Pose2 batch smoothing (pip gtsam)
  octomap         OctoMap (Hornung et al. 2013, pip octomap-python): 20 scans inserted with their poses; scan
                  end points of a held-out scan are occupied, points half-way along the beams are free;
                  accuracy > 0.6
A model whose package cannot be installed is blocked.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Run  # noqa: E402

KT = Path(__import__("os").environ.get("P1_KT", "<data_root>/Physical_AI/datasets/KITTI_tracking/training"))
SEQS, NF = ("0000", "0004", "0011"), 200


def oxts_poses(seq):
    """KITTI devkit: OXTS -> 4x4 poses (IMU) relative to the first frame."""
    rows = np.loadtxt(KT / "oxts" / f"{seq}.txt")
    er = 6378137.0
    scale = np.cos(rows[0, 0] * np.pi / 180)
    poses, t0 = [], None
    for r in rows:
        lat, lon, alt, roll, pitch, yaw = r[:6]
        tx = scale * lon * np.pi * er / 180
        ty = scale * er * np.log(np.tan((90 + lat) * np.pi / 360))
        t = np.array([tx, ty, alt])
        rx = np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
        ry = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
        rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = rz @ ry @ rx, t
        if t0 is None:
            t0 = np.linalg.inv(T)
        poses.append(t0 @ T)
    return np.array(poses), rows


def scan(seq, i):
    return np.fromfile(KT / "velodyne" / seq / f"{i:06d}.bin", np.float32).reshape(-1, 4)[:, :3]


def ate(est, gt):
    """Rigid (Umeyama, no scale) alignment of positions, then RMSE."""
    mu_e, mu_g = est.mean(0), gt.mean(0)
    u, _, vt = np.linalg.svd((gt - mu_g).T @ (est - mu_e))
    d = np.sign(np.linalg.det(u @ vt))
    R = u @ np.diag([1, 1, d]) @ vt
    al = (R @ (est - mu_e).T).T + mu_g
    return float(np.sqrt(((al - gt) ** 2).sum(1).mean()))


def odometry(model):
    errs, still = [], []
    for seq in SEQS:
        gt, _ = oxts_poses(seq)
        n = min(NF, len(gt), len(list((KT / "velodyne" / seq).glob("*.bin"))))
        if model == "kissicp":
            from kiss_icp.kiss_icp import KissICP
            try:
                from kiss_icp.config import load_config
                cfg = load_config(None)
            except TypeError:
                from kiss_icp.config import load_config
                cfg = load_config(None, None, 100.0)
            if hasattr(cfg, "data"):
                cfg.data.max_range = 100.0
            cfg.data.deskew = False
            od = KissICP(cfg)
            est = []
            for i in range(n):
                p = scan(seq, i).astype(np.float64)
                od.register_frame(p, np.linspace(0.0, 1.0, len(p)))
                pose = getattr(od, "last_pose", None)
                pose = pose if pose is not None else od.poses[-1]
                est.append(np.asarray(pose)[:3, 3])
        else:
            import open3d as o3d
            T, est, prev = np.eye(4), [np.zeros(3)], None
            for i in range(n):
                pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scan(seq, i).astype(np.float64)))
                pc = pc.voxel_down_sample(0.5)
                pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.5, max_nn=30))
                if prev is not None:
                    r = o3d.pipelines.registration.registration_icp(
                        pc, prev, 1.0, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPlane())
                    T = T @ r.transformation
                    est.append(T[:3, 3].copy())
                prev = pc
        est = np.array(est)
        g = gt[:n, :3, 3]
        errs.append(ate(est, g))
        still.append(ate(np.zeros_like(g) + 1e-6 * np.arange(len(g))[:, None], g))
    return "ATE m", float(np.mean(errs)), float(np.mean(still)), np.mean(errs) < np.mean(still), \
        f"per sequence {np.round(errs, 2).tolist()} (standing still {np.round(still, 2).tolist()}), {NF} frames"


def scancontext_desc(p, rings=20, sectors=60, rmax=80.0):
    r = np.linalg.norm(p[:, :2], axis=1)
    a = (np.arctan2(p[:, 1], p[:, 0]) + np.pi) / (2 * np.pi)
    m = r < rmax
    ri = np.minimum((r[m] / rmax * rings).astype(int), rings - 1)
    si = np.minimum((a[m] * sectors).astype(int), sectors - 1)
    d = np.full((rings, sectors), -3.0)
    np.maximum.at(d, (ri, si), p[m, 2])
    return d


def sc_dist(a, b):
    best = 1e9
    for s in range(a.shape[1]):                                  # column shift = yaw invariance
        bb = np.roll(b, s, 1)
        num = (a * bb).sum(0)
        den = np.linalg.norm(a, axis=0) * np.linalg.norm(bb, axis=0) + 1e-9
        best = min(best, 1 - (num / den).mean())
    return best


def task_scancontext():
    from sklearn.metrics import roc_auc_score
    s, y = [], []
    for seq in SEQS:
        n = min(NF, len(list((KT / "velodyne" / seq).glob("*.bin"))))
        for i in range(0, n - 60, 10):
            d0 = scancontext_desc(scan(seq, i))
            s += [sc_dist(d0, scancontext_desc(scan(seq, i + 1))), sc_dist(d0, scancontext_desc(scan(seq, i + 50)))]
            y += [0, 1]
    auc = float(roc_auc_score(y, s))
    return "AUROC near vs far", auc, 0.5, auc > 0.6, f"{len(y) // 2} pairs"


def task_teaser():
    import open3d as o3d
    import teaserpp_python
    ok, n = 0, 0
    for seq in SEQS:
        gt, _ = oxts_poses(seq)
        for i in range(0, min(NF, len(gt)) - 10, 40):
            pcs = []
            for j in (i, i + 10):
                pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scan(seq, j).astype(np.float64)))
                pc = pc.voxel_down_sample(0.8)
                pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=30))
                f = o3d.pipelines.registration.compute_fpfh_feature(pc, o3d.geometry.KDTreeSearchParamHybrid(radius=4.0,
                                                                                                         max_nn=100))
                pcs.append((pc, np.asarray(f.data).T))
            (p0, f0), (p1, f1) = pcs
            from scipy.spatial import cKDTree
            nn = cKDTree(f1).query(f0)[1]
            src, dst = np.asarray(p0.points).T, np.asarray(p1.points)[nn].T
            prm = teaserpp_python.RobustRegistrationSolver.Params()
            prm.noise_bound, prm.estimate_scaling = 0.5, False
            solver = teaserpp_python.RobustRegistrationSolver(prm)
            solver.solve(src, dst)
            R = solver.getSolution().rotation
            rel = np.linalg.inv(gt[i + 10]) @ gt[i]
            err = np.degrees(np.arccos(np.clip((np.trace(R.T @ rel[:3, :3]) - 1) / 2, -1, 1)))
            ok += err < 5
            n += 1
    return "pairs rot err < 5 deg", ok / n, 0.0, ok / n > 0.5, f"{n} pairs, frames 10 apart"


def task_filter(model):
    rng = np.random.default_rng(777)
    rm, rg = [], []
    for seq in SEQS:
        gt, rows = oxts_poses(seq)
        n = min(NF, len(gt))
        xy = gt[:n, :2, 3]
        yaw = np.unwrap(np.arctan2(gt[:n, 1, 0], gt[:n, 0, 0]))
        v = np.hypot(rows[:n, 6], rows[:n, 7]) + rng.normal(0, 0.2, n)          # vf, vl (m/s)
        w = rows[:n, 19] + rng.normal(0, 0.02, n)                               # wz: yaw rate (rad/s)
        gps = xy + rng.normal(0, 2.0, xy.shape)
        dt = 0.1
        if model == "factorgraph":
            import gtsam
            g, init = gtsam.NonlinearFactorGraph(), gtsam.Values()
            od = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.05, 0.05, 0.01]))
            gp = gtsam.noiseModel.Diagonal.Sigmas(np.array([2.0, 2.0, 1e3]))        # heading unconstrained
            g.add(gtsam.PriorFactorPose2(0, gtsam.Pose2(gps[0, 0], gps[0, 1], yaw[0]),
                                         gtsam.noiseModel.Diagonal.Sigmas(np.array([2.0, 2.0, 0.1]))))
            for k in range(n):
                init.insert(k, gtsam.Pose2(gps[k, 0], gps[k, 1], yaw[0]))
                if k:
                    g.add(gtsam.BetweenFactorPose2(k - 1, k, gtsam.Pose2(v[k] * dt, 0, w[k] * dt), od))
                g.add(gtsam.PriorFactorPose2(k, gtsam.Pose2(gps[k, 0], gps[k, 1], 0.0), gp))   # GPS: position only
            res = gtsam.LevenbergMarquardtOptimizer(g, init).optimize()
            est = np.array([[res.atPose2(k).x(), res.atPose2(k).y()] for k in range(n)])
        else:
            x = np.array([gps[0, 0], gps[0, 1], yaw[0]])
            P = np.diag([4.0, 4.0, 0.1])
            Q, Rm = np.diag([0.02, 0.02, 0.001]), np.eye(2) * 4.0
            f = lambda s, k: s + np.array([v[k] * dt * np.cos(s[2]), v[k] * dt * np.sin(s[2]), w[k] * dt])
            est = []
            for k in range(n):
                if model == "ekf":
                    F = np.array([[1, 0, -v[k] * dt * np.sin(x[2])], [0, 1, v[k] * dt * np.cos(x[2])], [0, 0, 1]])
                    x, P = f(x, k), F @ P @ F.T + Q
                else:                                                            # UKF, alpha 1e-1, beta 2
                    L, al, be = 3, 1e-1, 2.0
                    lam = al ** 2 * L - L
                    S = np.linalg.cholesky((L + lam) * P)
                    sig = np.vstack([x, x + S.T, x - S.T])
                    wm = np.full(2 * L + 1, 1 / (2 * (L + lam)))
                    wc = wm.copy()
                    wm[0], wc[0] = lam / (L + lam), lam / (L + lam) + 1 - al ** 2 + be
                    sig = np.array([f(s, k) for s in sig])
                    x = wm @ sig
                    P = (wc[:, None] * (sig - x)).T @ (sig - x) + Q
                H = np.array([[1, 0, 0], [0, 1, 0]])
                Kg = P @ H.T @ np.linalg.inv(H @ P @ H.T + Rm)
                x = x + Kg @ (gps[k] - H @ x)
                P = (np.eye(3) - Kg @ H) @ P
                est.append(x[:2].copy())
            est = np.array(est)
        rm.append(np.sqrt(((est - xy) ** 2).sum(1).mean()))
        rg.append(np.sqrt(((gps - xy) ** 2).sum(1).mean()))
    return "position RMSE m", float(np.mean(rm)), float(np.mean(rg)), np.mean(rm) < np.mean(rg), \
        f"raw GPS RMSE {np.mean(rg):.2f} m; speed noise 0.2 m/s, yaw-rate noise 0.02 rad/s"


def task_octomap():
    import octomap
    seq = SEQS[0]
    gt, _ = oxts_poses(seq)
    tree = octomap.OcTree(0.4)
    for i in range(0, 100, 5):
        p = scan(seq, i).astype(np.float64)
        p = p[np.linalg.norm(p, axis=1) < 40]
        w = (gt[i][:3, :3] @ p.T).T + gt[i][:3, 3]
        tree.insertPointCloud(w, gt[i][:3, 3], maxrange=40.0)
    tree.updateInnerOccupancy()
    i = 52
    p = scan(seq, i).astype(np.float64)
    p = p[(np.linalg.norm(p, axis=1) < 40) & (np.linalg.norm(p, axis=1) > 3)][::50]
    w = (gt[i][:3, :3] @ p.T).T + gt[i][:3, 3]
    mid = (w + gt[i][:3, 3]) / 2
    ok = n = 0
    for pt, occ in [(q, True) for q in w] + [(q, False) for q in mid]:
        node = tree.search(pt)
        try:
            o = tree.isNodeOccupied(node)
        except Exception:
            continue                                                          # unknown space
        ok += o == occ
        n += 1
    return "occupancy accuracy", ok / max(n, 1), 0.5, n > 0 and ok / n > 0.6, f"{n} known query points of scan {i}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["kissicp", "icp", "scancontext", "teaser", "ekf", "ukf", "factorgraph", "octomap"])
    a = ap.parse_args()
    group = {"ekf": "FUSION", "ukf": "FUSION", "factorgraph": "FUSION", "octomap": "SPATIAL"}.get(a.model, "SLAM")
    run = Run(f"slam_{a.model}", group, "S-run", 120)
    try:
        if a.model in ("kissicp", "icp"):
            r = odometry(a.model)
        elif a.model in ("ekf", "ukf", "factorgraph"):
            r = task_filter(a.model)
        else:
            r = {"scancontext": task_scancontext, "teaser": task_teaser, "octomap": task_octomap}[a.model]()
    except (ImportError, ModuleNotFoundError, AttributeError) as e:
        return run.finish("blocked", f"package: {type(e).__name__}: {str(e).splitlines()[0][:140]}")
    metric, value, ref, ok, notes = r
    run.finish("pass" if ok else "fail", "better than the trivial reference" if ok else
               "not better than the trivial reference", metric, value, ref, notes)


if __name__ == "__main__":
    main()
