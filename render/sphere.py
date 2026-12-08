"""Render a spinning asteroid seen by an onboard camera: 16-bit PNG frames, frames.txt, truth.json.

Usage: python3 render/sphere.py OUT_DIR [--frames 120] [--dt 15] [--period-min 28] [--seed 3]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

# ponytail: sphere with dark albedo spots, orthographic view, camera fixed in inertial space.
# A real shape (Blender), the spacecraft's own attitude (SPICE) and perspective come later in the protocol.
N_PX, R_PX, N_SPOT, NOISE = 256, 100.0, 140, 0.01  # image size, disk radius (px), surface details, sensor noise
FULL_SCALE = 1.2  # brightness written as 65535


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


AXIS = unit(np.array([0.25, 0.45, 0.86]))  # camera frame: x right, y up, z towards the camera
SUN = unit(np.array([0.45, 0.15, 1.0]))  # phase angle ~26°


def rodrigues(k: np.ndarray, ang: float) -> np.ndarray:
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def render_sequence(out: Path, frames: int, dt: float, period: float, seed: int) -> None:
    """Lommel-Seeliger sphere with dark albedo spots, turned by the true spin, plus sensor noise."""
    rng = np.random.default_rng(seed)
    spots = unit(rng.normal(size=(N_SPOT, 3)))
    sig, con = rng.uniform(0.035, 0.07, N_SPOT), rng.uniform(0.35, 0.6, N_SPOT)
    yy, xx = np.mgrid[0:N_PX, 0:N_PX].astype(float)
    c0 = N_PX / 2 - 0.5
    x, y = (xx - c0) / R_PX, (c0 - yy) / R_PX
    inside = x**2 + y**2 < 1
    nrm = np.stack([x, y, np.sqrt(np.clip(1 - x**2 - y**2, 0, None))], -1)[inside]
    mu0 = np.clip(nrm @ SUN, 0, None)
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for k in range(frames):
        body = nrm @ rodrigues(AXIS, 2 * np.pi * k * dt / period)  # camera frame -> body frame
        alb = np.clip(1 - (con * np.exp(-(2 - 2 * body @ spots.T) / (2 * sig**2))).sum(1), 0.15, 1)
        img = np.zeros((N_PX, N_PX))
        img[inside] = alb * mu0 / (mu0 + nrm[:, 2] + 1e-9)
        img += rng.normal(0, NOISE, img.shape)
        name = f"{k:04d}.png"
        Image.fromarray(np.round(np.clip(img / FULL_SCALE, 0, 1) * 65535).astype(np.uint16)).save(out / name)
        lines.append(f"{k * dt:.3f} {name}")
    (out / "frames.txt").write_text("\n".join(lines) + "\n")
    truth = {"period_s": period, "axis": AXIS.round(6).tolist(), "sun": SUN.round(6).tolist(),
             "dt_s": dt, "frames": frames, "seed": seed, "frame": "camera: x right, y up, z towards the camera"}
    (out / "truth.json").write_text(json.dumps(truth, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Render a spinning asteroid seen by an onboard camera.")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--dt", type=float, default=15.0, help="seconds between frames")
    ap.add_argument("--period-min", type=float, default=28.0, help="true spin period in minutes (Kamo'oalewa-like)")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    render_sequence(a.out_dir, a.frames, a.dt, a.period_min * 60, a.seed)


if __name__ == "__main__":
    main()
