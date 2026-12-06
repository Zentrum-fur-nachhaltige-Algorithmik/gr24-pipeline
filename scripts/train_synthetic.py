"""
Train a Gr(2,4) (2-plane) model — with or without the learnable 3D lift — on a
self-contained synthetic multi-camera scene, then RENDER (infer) eval frames and
report PSNR. No external data required.

This reproduces the wave-1 "R2" experiment,
now through the INTEGRATED core (`enable_lift=True` + Trainer), so it doubles as
the quickstart demo and the end-to-end smoke for the `--lift` feature.

Geometry (the regime where the lift matters): a linear array of K cameras with a
1 m baseline all looking down +z at ~60 moving colored blobs (blob_sigma 5 px),
ray-dot init committed to the centre camera. The 2-plane time-conditioned
covariance is rank-1 (a needle): from off-centre cameras a needle is a STREAK, so
without the lift PSNR plateaus (wave-1: base-dot 17.5, free-needle 22.0). The
learnable per-Gaussian world-space sigma_i^2 I lifts each needle to a ball:
wave-1 R2 reached ~32 dB.

  --lift     : enable_lift + freeze L (lift carries the extent)   -> R2 regime
  --no-lift  : pure 2-plane, L learnable (free needle)            -> R1 regime

Examples:
    python scripts/train_synthetic.py --lift    --iters 3000 --out runs/lift
    python scripts/train_synthetic.py --no-lift --iters 3000 --out runs/nolift
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

# Importable when run as `python scripts/train_synthetic.py` from the repo root
# (scripts/ is sys.path[0], not the root). Harmless on Modal, which mounts the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grassmann import quaternion as Q
from grassmann import grassmann as G
from grassmann.projection import Camera
from grassmann.gaussian import GaussianParams
from grassmann.synthetic import MultiCameraSyntheticScene, ScenePoint, render_synthetic_frame
from grassmann.trainable import TrainableGaussians
from grassmann.training import Trainer, TrainerConfig
from grassmann.fast_rasterizer import is_available as fast_available

DT = torch.float64


def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = (a - b).pow(2).mean().clamp_min(1e-12)
    return float(-10.0 * torch.log10(mse))


def _save_png(img: torch.Tensor, path: Path) -> None:
    """img: (H, W, 3) in [0, 1] -> PNG. Documented fallback to .npy if Pillow is absent."""
    arr = (img.detach().clamp(0, 1).cpu().numpy() * 255).round().astype("uint8")
    try:
        from PIL import Image
        Image.fromarray(arr).save(path)
    except Exception as e:  # fail-soft on the image write ONLY (result already computed)
        import numpy as np
        np.save(path.with_suffix(".npy"), arr)
        print(f"  [warning] Pillow unavailable ({e}); wrote {path.with_suffix('.npy')} instead")


def make_demo_scene(n_cams: int, n_points: int, t_frames: int, seed: int,
                    H: int = 120, W: int = 200, F: float = 400.0):
    """Linear camera array (1 m baseline, +z) over a box of moving colored blobs.
    Mirrors the wave-1 toy harness."""
    bg = torch.tensor([0.05, 0.05, 0.1], dtype=DT)
    cams = []
    for k in range(n_cams):
        x = (-0.5 + 1.0 * k / (n_cams - 1)) if n_cams > 1 else 0.0
        cams.append(Camera(R=torch.eye(3, dtype=DT), c=torch.tensor([x, 0.0, 0.0], dtype=DT),
                           fx=F, fy=F, cx=W / 2, cy=H / 2))
    g = torch.Generator().manual_seed(seed)
    P0 = (torch.rand(n_points, 3, generator=g, dtype=DT) * torch.tensor([1.6, 0.9, 1.0], dtype=DT)
          + torch.tensor([-0.8, -0.45, 3.0], dtype=DT))
    VEL = (torch.rand(n_points, 3, generator=g, dtype=DT) - 0.5) * 0.04
    COL = torch.rand(n_points, 3, generator=g, dtype=DT) * 0.8 + 0.2

    def make_traj(i):
        return lambda t: P0[i] + t * VEL[i]

    scene = MultiCameraSyntheticScene(
        cameras=cams,
        scene_points=[ScenePoint(trajectory=make_traj(i), color=COL[i]) for i in range(n_points)],
        H=H, W=W, background=bg,
    )
    times = [float(t) for t in range(t_frames)]
    return scene, times, P0, VEL, COL, F


def gt_frames(scene, times, blob_sigma, device, dtype) -> torch.Tensor:
    frames = torch.stack([
        torch.stack([render_synthetic_frame(scene, k, t, blob_sigma=blob_sigma) for t in times])
        for k in range(len(scene.cameras))
    ])  # (K, T, H, W, 3) f64
    return frames.to(device=device, dtype=dtype)


def ray_dot_init(scene, P0, VEL, COL, F, n_time_centers, n_per, t_frames, seed,
                 time_scale: float = 1.0) -> GaussianParams:
    """Ray-dot init from the centre camera (sigma_aa=1e-6 -> pure dots), one bundle
    of `n_per` Gaussians per (time-centre, scene point). Mirrors wave-1 ray_dot_params.

    time_scale S (B4): the model's time coordinate is t' = S * t. Positions are
    computed at PHYSICAL time centres, but the temporal anchor / ray scaling
    use S * tcen and the temporal variance sigma_bb co-transforms by S^2."""
    g = torch.Generator().manual_seed(seed)
    ref = scene.cameras[len(scene.cameras) // 2]
    sigma_w = 5.0 * 3.5 / F  # blob radius in world units (~0.044 m at F=400)
    span = max(1.0, float(t_frames - 1))
    tcs = [0.5 + span * j / n_time_centers for j in range(n_time_centers)]
    n_points = P0.shape[0]
    S = float(time_scale)
    pts_l, tms_l, col_l = [], [], []
    for tcen in tcs:
        for i in range(n_points):
            X = P0[i] + tcen * VEL[i]
            off = torch.randn(n_per, 3, generator=g, dtype=DT) * sigma_w
            off[:, 2] = 0.0
            pts_l.append(X.unsqueeze(0) + off)
            tms_l.append(torch.full((n_per,), float(tcen) * S, dtype=DT))
            col_l.append(COL[i].expand(n_per, 3))
    pts, tms, cols = torch.cat(pts_l), torch.cat(tms_l), torch.cat(col_l)

    u = pts - ref.c
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    x_line = ref.c.unsqueeze(0) / tms.unsqueeze(-1)
    p, q = G.line_to_pq(x_line, u)
    # Affine anchor: the mean sits exactly at (t', X) -- no projection needed.
    mu = torch.cat([tms.unsqueeze(-1), pts], dim=-1)

    N = pts.shape[0]
    L = torch.zeros(N, 2, 2, dtype=DT)
    L[:, 0, 0] = 1e-6 ** 0.5         # sigma_aa -> pure dot
    L[:, 1, 1] = (2.0 ** 0.5) * S    # sigma_bb (temporal extent; variance *= S^2)
    opacity = torch.full((N,), 1.0 / n_time_centers, dtype=DT)
    return GaussianParams(p_im=Q.imag(p), q_im=Q.imag(q), mu=mu,
                          L=L, opacity=opacity, color=cols.clone(),
                          sigma_k_pixel=1.0, sigma_k_temporal=0.0 * S * S)


def _eval_grid(K: int, T: int):
    cams = sorted(set([0, K // 4, K // 2, (3 * K) // 4, K - 1]))
    n_t = min(6, T)
    tms = sorted(set(int(round(i * (T - 1) / max(1, n_t - 1))) for i in range(n_t)))
    return cams, tms


def main() -> None:
    ap = argparse.ArgumentParser(description="Gr(2,4) synthetic train+infer demo (3D lift).")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--lift", dest="lift", action="store_true", default=True,
                    help="enable the learnable 3D lift (default on)")
    ap.add_argument("--no-lift", dest="lift", action="store_false",
                    help="disable the lift -> pure rank-1 2-plane (free-needle) baseline")
    ap.add_argument("--lift-init-sigma", type=float, default=0.02)
    ap.add_argument("--lr-lift", type=float, default=2e-3)
    ap.add_argument("--lift-mode", choices=["iso", "binormal"], default="iso",
                    help="B6: 'binormal' pins the lift to the dhat x vhat axis "
                         "(requires --shutter); 'iso' (default) is sigma_i^2 I")
    ap.add_argument("--shutter", dest="shutter", action="store_true", default=False,
                    help="enable the per-primitive learnable shutter sigma_tmp (A1+A2; default off)")
    ap.add_argument("--no-shutter", dest="shutter", action="store_false")
    ap.add_argument("--shutter-init-sigma", type=float, default=0.05,
                    help="initial shutter width sigma_tmp in time units")
    ap.add_argument("--lr-shutter", type=float, default=2e-3)
    ap.add_argument("--param", choices=["pq", "dv"], default="pq",
                    help="plane parameterization: 'pq' (S^2 x S^2, default) or "
                         "'dv' (velocity chart (d_hat, v); B1)")
    ap.add_argument("--lr-dir", type=float, default=None,
                    help="dv-mode: LR for the needle direction (default: lr_pq)")
    ap.add_argument("--lr-vel", type=float, default=None,
                    help="dv-mode: LR for the transverse velocity (default: lr_pq)")
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="B4: multiply all time values by S (temporal variances by S^2); "
                         "1.0 = identity (default)")
    ap.add_argument("--auto-time-scale", action="store_true", default=False,
                    help="B4: compute S from the known blob velocities via "
                         "calibrate_time_scale (overrides --time-scale)")
    ap.add_argument("--affine", dest="affine", action="store_true", default=True,
                    help="free affine anchor mu in R^4 per primitive (default on)")
    ap.add_argument("--no-affine", dest="affine", action="store_false",
                    help="constrain mu to E_{p,q} -> linear support plane through the origin")
    ap.add_argument("--lr-mu", type=float, default=5e-4,
                    help="learning rate for the affine anchor mu")
    ap.add_argument("--freeze-l", dest="freeze_l", action="store_true", default=None,
                    help="freeze L so the lift carries all extent (default: on iff --lift)")
    ap.add_argument("--no-freeze-l", dest="freeze_l", action="store_false")
    ap.add_argument("--lr-l-free", type=float, default=5e-4, help="L learning rate when not frozen")
    ap.add_argument("--n-cams", type=int, default=21)
    ap.add_argument("--n-points", type=int, default=60)
    ap.add_argument("--n-time-centers", type=int, default=10)
    ap.add_argument("--n-per", type=int, default=8)
    ap.add_argument("--t-frames", type=int, default=20)
    ap.add_argument("--blob-sigma", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="runs/synthetic")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if device == "cuda" else torch.float64
    use_fast = fast_available() and device == "cuda"
    if args.freeze_l is None:
        args.freeze_l = bool(args.lift)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[setup] device={device} dtype={dtype} fast_rasterizer={use_fast} "
          f"lift={args.lift} freeze_L={args.freeze_l} affine={args.affine}")

    scene, times, P0, VEL, COL, F = make_demo_scene(
        args.n_cams, args.n_points, args.t_frames, args.seed)
    frames = gt_frames(scene, times, args.blob_sigma, device, dtype)

    # B4: time-scale calibration. GT frames are rendered at PHYSICAL times; the
    # MODEL's time coordinate is t' = S * t (temporal variances co-scale by S^2).
    S = float(args.time_scale)
    if args.auto_time_scale:
        from grassmann.initialization import calibrate_time_scale
        S = calibrate_time_scale(VEL.norm(dim=-1))
        print(f"[setup] auto time scale: median speed={float(VEL.norm(dim=-1).median()):.4f} "
              f"world-units/frame -> S={S:.5f}")
    model_times = [t * S for t in times]

    init = ray_dot_init(scene, P0, VEL, COL, F, args.n_time_centers, args.n_per,
                        args.t_frames, args.seed, time_scale=S)
    K, T, N = len(scene.cameras), len(times), init.p_im.shape[0]
    print(f"[setup] K={K} T={T} N_init={N} HxW={scene.H}x{scene.W} time_scale={S}")

    model = TrainableGaussians(
        init, dtype=dtype, device=device,
        enable_lift=args.lift, lift_init_sigma=args.lift_init_sigma,
        enable_affine=args.affine,
        enable_shutter=args.shutter, shutter_init_sigma=args.shutter_init_sigma,
        parameterization=args.param,
        lift_mode=args.lift_mode,
    )
    cfg = TrainerConfig(
        num_iters=args.iters,
        log_every=max(1, args.iters // 6),
        lr_pq=5e-4, lr_mean=args.lr_mu, lr_opacity=5e-3, lr_color=2e-3,
        lr_L=(0.0 if args.freeze_l else args.lr_l_free),
        lr_lift=args.lr_lift,
        lr_shutter=args.lr_shutter,
        lr_dir=args.lr_dir, lr_vel=args.lr_vel,
        background=scene.background.to(dtype=dtype),
        use_fast_rasterizer=use_fast,
    )
    trainer = Trainer(model, scene.cameras, frames, model_times, scene.H, scene.W, cfg)

    eval_cams, eval_ts = _eval_grid(K, T)

    def eval_psnr() -> float:
        vals = []
        with torch.no_grad():
            for k in eval_cams:
                for ti in eval_ts:
                    vals.append(_psnr(trainer.render_one(k, model_times[ti]).clamp(0, 1), frames[k, ti]))
        return sum(vals) / len(vals)

    psnr0 = eval_psnr()
    print(f"[train] iter-0 PSNR={psnr0:.2f} dB  (eval grid {len(eval_cams)}x{len(eval_ts)})")

    # ---- TRAIN ----
    t0 = time.time()
    trainer.train()
    train_wall = time.time() - t0

    # ---- INFER / RENDER ----
    psnr1 = eval_psnr()
    save_pairs = [(eval_cams[0], eval_ts[0]),
                  (eval_cams[len(eval_cams) // 2], eval_ts[len(eval_ts) // 2]),
                  (eval_cams[-1], eval_ts[-1])]
    with torch.no_grad():
        for (k, ti) in save_pairs:
            _save_png(frames[k, ti], out / f"gt_cam{k}_t{ti}.png")
            _save_png(trainer.render_one(k, model_times[ti]).clamp(0, 1), out / f"render_cam{k}_t{ti}.png")

    torch.save({"state_dict": model.state_dict(), "N": int(model.N), "lift": args.lift,
                "affine": args.affine,
                "iters": args.iters, "times": model_times, "time_scale": S}, out / "checkpoint.pt")
    metrics = {
        "lift": args.lift, "affine": args.affine, "freeze_L": args.freeze_l, "iters": args.iters,
        "shutter": args.shutter,
        "N": int(model.N), "K": K, "T": T,
        "psnr_iter0": round(psnr0, 3), "psnr_trained": round(psnr1, 3),
        "train_wall_s": round(train_wall, 1),
        "device": device, "fast_rasterizer": use_fast,
        "eval_frames": len(eval_cams) * len(eval_ts),
    }
    # Log the learned width medians (SPEC 1(d): watch for sigma_tmp inflation).
    with torch.no_grad():
        if model.lift_raw is not None:
            metrics["median_lift_sigma"] = round(
                float(torch.nn.functional.softplus(model.lift_raw).median()), 6)
        if model.shutter_raw is not None:
            metrics["median_shutter_sigma"] = round(
                float(torch.nn.functional.softplus(model.shutter_raw).median()), 6)
        # |v| population (SPEC 3(d): a diverging |v| should be visible, not silent).
        params_now = model.forward()
        v_now, _ = G.pq_to_dv(params_now.p(), params_now.q())
        vn = v_now.norm(dim=-1)
        metrics["param"] = args.param
        metrics["v_median"] = round(float(vn.median()), 6)
        metrics["v_p90"] = round(float(vn.quantile(0.9)), 6)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[result] {json.dumps(metrics)}")
    print(f"[infer] trained PSNR={psnr1:.2f} dB; wrote {2 * len(save_pairs)} PNGs + "
          f"checkpoint.pt + metrics.json to {out}")


if __name__ == "__main__":
    main()
