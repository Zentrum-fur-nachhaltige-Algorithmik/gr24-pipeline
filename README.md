# grassmann-gr24 — Gr(2,4) Gaussian Splatting (the 2-plane / moving-line model)

A self-contained implementation of the **Gr(2,4)** parameterization of Grassmannian
Gaussian Splatting: each primitive is a **2-plane in ℝ⁴ = (time, space)** — i.e. a
*moving line* in 3D — plus the **learnable 3D lift** that makes it actually renderable.

> This repo was split out of the main `grassmann` project, which has since moved to a
> **Gr(3,4)** (3-plane) parameterization. This is the standalone home for the 2-plane line
> of work. See [Provenance](#provenance).

---

## TL;DR — what is the lift, and why does it matter?

A Gr(2,4) primitive is a 2-plane `E_{p,q}` with `p, q ∈ S²`. After conditioning on a render
time `t₀`, the 3D covariance handed to the rasterizer, `Σ_3D(t₀)`, is **rank exactly 1** — a
*needle* along `d = p+q` (Jacobian paper, Remark 20). A needle can render as a dot (end-on) or
a streak (side-on), **never a 2D footprint**, from any camera, for any init. In a
multi-camera rig the needle looks like a dot from the camera it was initialized on and a
**streak from every other camera** — so reconstruction plateaus.

The fix is a **learnable per-Gaussian isotropic world-space lift**: add `σᵢ² · I₃` to
`Σ_3D(t₀)`, turning the rank-1 needle into a full-rank, splattable ellipsoid. `σᵢ` is stored
softplus-parameterized (`lift_raw`) and trained jointly. On the toy harness this moved PSNR
from **17.5 dB (dots) / 22.0 dB (free needles) → ~32 dB (lift)**. The lift is the
`apply_world_lift` step in [`grassmann/gaussian.py`](grassmann/gaussian.py).

| Wave-1 lever (toy harness, 24k Gaussians, 3k iters) | trained PSNR |
| --- | --- |
| R0 — base dots (L frozen, no lift) | 17.5 dB |
| R1 — free needles (L learnable) | 22.0 dB |
| **R2 — learnable 3D lift** (L frozen, σᵢ² I, lr 2e-3) | **32.0 dB** |

---

## Install

```bash
pip install -r requirements.txt
# CUDA rasterizer (GPU only; the toy CPU rasterizer is used automatically otherwise):
pip install git+https://github.com/graphdeco-inria/diff-gaussian-rasterization.git
```

Requires Python 3.10+ and PyTorch ≥ 2.0. `requirements.txt` covers the synthetic quickstart, the
tests, and the Modal launcher (`modal`). The CUDA rasterizer above is needed only for the GPU fast
path (incl. the Modal run); without a GPU everything still runs on the pure-Python toy rasterizer
(slower, used by the tests). `scipy` and `lpips` are optional — see `requirements.txt`.

## Quickstart — train **and** infer (no data needed)

A fully self-contained synthetic demo: a linear camera array over moving colored blobs. Trains
the model, then renders (infers) eval frames and reports PSNR.

```bash
# with the lift (the R2 recipe: L frozen, lift carries the spatial extent)
python scripts/train_synthetic.py --lift    --iters 3000 --out runs/lift

# the pure rank-1 baseline for comparison (L learnable, free needles)
python scripts/train_synthetic.py --no-lift --iters 3000 --out runs/nolift
```

Each run writes `metrics.json`, a `checkpoint.pt`, and `gt_*`/`render_*` PNG pairs to `--out`.
On a GPU you should see the lift run land well above the no-lift baseline (the rank-1 needle
cannot make 2D footprints). Key flags: `--lift-init-sigma` (0.02), `--lr-lift` (2e-3),
`--freeze-l/--no-freeze-l`, `--n-cams`, `--n-points`, `--iters`.

### On Modal (L4 GPU)

```bash
modal run scripts/train_modal.py --cmd lift            # synthetic train+infer, lift vs baseline
modal run scripts/train_modal.py --cmd lift --iters 3000
```

This is self-contained — no dataset upload required. It trains both the lift and the baseline
on the L4 and prints the PSNRs, committing renders to the `gs-checkpoints` volume.

## Using the lift in your own code

```python
from grassmann.trainable import TrainableGaussians
from grassmann.training import Trainer, TrainerConfig

model = TrainableGaussians(init_params, device="cuda", enable_lift=True, lift_init_sigma=0.02)
cfg = TrainerConfig(num_iters=3000, lr_L=0.0, lr_lift=2e-3, use_fast_rasterizer=True)  # freeze L
trainer = Trainer(model, cameras, frames, times, H, W, cfg)
trainer.train()
img = trainer.render_one(cam_idx=0, t_value=0.5)   # inference
```

The lift is opt-in (`enable_lift=False` by default → the plain 2-plane model). When enabled,
`model.lift_sigma2()` exposes `σᵢ²`, and it is carried through adaptive density control
(clone/split/prune) automatically.

## Layout

```
grassmann/              core library (2-plane Gr(2,4) parameterization)
  gaussian.py           GaussianParams (p,q,α,β,L), compute_derived, condition_on_time,
                        apply_world_lift  <- the 3D lift
  trainable.py          TrainableGaussians (enable_lift), build_optimizer (lr_lift)
  training.py           Trainer / TrainerConfig (lr_lift)
  density_control.py    clone/split/prune (lift-aware)
  fast_rasterizer.py    CUDA diff-gaussian-rasterization adapter (toy fallback)
  grassmann.py, quaternion.py, projection.py, initialization.py, synthetic.py, ...
scripts/
  train_synthetic.py    self-contained train+infer demo (the --lift quickstart)
  train_modal.py        Modal launcher (--cmd lift | smoke | train | ...)
  train_n3dv.py         legacy/era N3DV multi-camera entry (needs N3DV data; not in the quickstart)
tests/                  pytest suite (incl. tests/test_lift.py)
docs/IMPLEMENTATION.md  detailed phase-by-phase era notes (historical; former README)
```

## Provenance

Forked from the `grassmann` repo at commit **`7de1412`** — the last commit before that project
pivoted to the Gr(3,4) 3-plane parameterization (pivot `5503087`). The learnable 3D lift here is
the wave-1 "R2" result integrated into the core. Background:

- [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) — the full Phases 1–7 implementation notes.

## Licence

Apache License, Version 2.0; see `LICENSE` and `NOTICE`.
