"""
Modal entry for GPU training/diagnostics on L4.

Volumes (created on first run):
  gs-n3dv         /data          N3DV scenes (cam??/, cameras.json, points3D.txt)
  gs-checkpoints  /checkpoints   per-run output

One-time data upload (from repo root):
  modal volume create gs-n3dv
  modal volume put gs-n3dv ./data/n3dv/flame_steak /flame_steak

Usage:
  modal run scripts/train_modal.py --cmd lift          # self-contained synthetic train+infer (3D lift vs baseline)
  modal run scripts/train_modal.py --cmd affine        # self-contained A/B: affine plane vs linear plane
  modal run scripts/train_modal.py --cmd shutter       # self-contained A/B: lift vs lift+shutter (A1+A2)
  modal run scripts/train_modal.py --cmd smoke
  modal run scripts/train_modal.py --cmd train --iters 30000
  modal run scripts/train_modal.py --cmd diagnose
  modal run scripts/train_modal.py --cmd sanity

Smoke = train with --num_iters 100 --downscale_factor 4 to validate the
entire Modal + CUDA + data path before committing GPU-hours to a real run.
"""
import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent

image = (
    modal.Image.from_registry(
        "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel",
        add_python="3.11",
    )
    .apt_install("git", "build-essential", "ninja-build")
    .pip_install(
        "numpy",
        "matplotlib",
        "pillow",
        "tqdm",
        "pytest",
    )
    .pip_install(
        "git+https://github.com/graphdeco-inria/diff-gaussian-rasterization.git",
        gpu="L4",
    )
    .add_local_python_source("grassmann")
    .add_local_dir(str(REPO / "scripts"), remote_path="/root/scripts")
)

app = modal.App("grassmann-train", image=image)

n3dv_vol = modal.Volume.from_name("gs-n3dv", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("gs-checkpoints", create_if_missing=True)

VOLUMES = {"/data": n3dv_vol, "/checkpoints": ckpt_vol}
GPU = "L4"


def _run(argv: list[str]) -> None:
    print(f">>> {' '.join(argv)}", flush=True)
    subprocess.run(argv, check=True, cwd="/root")


@app.function(gpu=GPU, volumes=VOLUMES, timeout=24 * 3600)
def train(scene: str, num_iters: int, downscale: int, use_fast: bool) -> None:
    scene_dir = f"/data/{scene}"
    out_dir = f"/checkpoints/{scene}-{num_iters}it"
    argv = [
        "python", "scripts/train_n3dv.py", "train",
        "--scene_dir", scene_dir,
        "--output_dir", out_dir,
        "--num_iters", str(num_iters),
        "--downscale_factor", str(downscale),
    ]
    if use_fast:
        argv.append("--use_fast_rasterizer")
    _run(argv)
    ckpt_vol.commit()


@app.function(gpu=GPU, volumes=VOLUMES, timeout=3600)
def diagnose(scene: str) -> None:
    _run([
        "python", "scripts/diagnose_n3dv.py",
        "--scene_dir", f"/data/{scene}",
    ])
    ckpt_vol.commit()


@app.function(gpu=GPU, volumes=VOLUMES, timeout=3600)
def sanity(scene: str) -> None:
    _run([
        "python", "scripts/sanity_one_gaussian.py",
        "--scene_dir", f"/data/{scene}",
    ])
    ckpt_vol.commit()


@app.function(gpu=GPU, volumes=VOLUMES, timeout=3600)
def affine_ab(iters: int, lr_mu: float) -> None:
    """A/B the AFFINE support plane (mu + E_{p,q}) against the linear one.

    Both arms keep the 3D lift on, so the only difference is whether the free
    anchor mu is used as-is or projected back onto E_{p,q}.

    Use enough iterations: on CPU the affine arm is 0.35 dB BEHIND at 300 iters
    and 0.12 dB AHEAD at 1500 (with lower loss from ~500 onward), so a short run
    inverts the conclusion. Leave lr_mu at its default -- raising it makes the
    early transient worse, not better. See docs/affine_support_plane.md.
    """
    for tag, flag in (("affine", "--affine"), ("linear", "--no-affine")):
        _run([
            "python", "scripts/train_synthetic.py", flag,
            "--iters", str(iters),
            "--lr-mu", str(lr_mu),
            "--out", f"/checkpoints/affine_ab/{tag}_lr{lr_mu}",
        ])
    ckpt_vol.commit()


@app.function(gpu=GPU, volumes=VOLUMES, timeout=3600)
def lift_smoke(iters: int) -> None:
    """Self-contained end-to-end: train (with AND without the learnable 3D lift)
    on the synthetic multi-camera scene, then render/infer + report PSNR. No data
    upload required; demonstrates the integrated `--lift` feature beats the pure
    rank-1 2-plane baseline."""
    for tag, flag in (("lift", "--lift"), ("nolift", "--no-lift")):
        _run([
            "python", "scripts/train_synthetic.py", flag,
            "--iters", str(iters),
            "--out", f"/checkpoints/lift_smoke/{tag}",
        ])
    ckpt_vol.commit()


@app.function(gpu=GPU, volumes=VOLUMES, timeout=3600)
def shutter_ab(iters: int) -> None:
    """A/B the per-primitive learnable shutter sigma_tmp (A1+A2) on the
    synthetic scene: `lift` (isotropic lift only) vs `lift+shutter` (isotropic
    lift + shutter-blurred conditioning). No nolift baseline needed -- the lift
    A/B already covers it (see lift_smoke)."""
    for tag, extra in (("lift", []), ("lift_shutter", ["--shutter"])):
        _run([
            "python", "scripts/train_synthetic.py", "--lift", *extra,
            "--iters", str(iters),
            "--out", f"/checkpoints/shutter_ab/{tag}",
        ])
    ckpt_vol.commit()


@app.local_entrypoint()
def main(
    cmd: str = "smoke",
    scene: str = "flame_steak",
    iters: int = 30000,
    lr_mu: float = 5e-4,
):
    if cmd == "lift":
        # Self-contained synthetic train+infer for the 3D lift; default 3000 iters.
        lift_smoke.remote(iters=(3000 if iters == 30000 else iters))
    elif cmd == "affine":
        # Self-contained affine-vs-linear A/B; default 3000 iters.
        affine_ab.remote(iters=(3000 if iters == 30000 else iters), lr_mu=lr_mu)
    elif cmd == "shutter":
        # Self-contained lift vs lift+shutter A/B; default 3000 iters.
        shutter_ab.remote(iters=(3000 if iters == 30000 else iters))
    elif cmd == "smoke":
        train.remote(scene=scene, num_iters=100, downscale=4, use_fast=True)
    elif cmd == "train":
        train.remote(scene=scene, num_iters=iters, downscale=1, use_fast=True)
    elif cmd == "diagnose":
        diagnose.remote(scene=scene)
    elif cmd == "sanity":
        sanity.remote(scene=scene)
    else:
        raise SystemExit(
            f"unknown --cmd {cmd!r}; expected lift|affine|shutter|smoke|train|diagnose|sanity")
