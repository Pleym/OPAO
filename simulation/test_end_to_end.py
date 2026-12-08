"""End-to-end check: render a spinning asteroid (render/sphere.py), measure its spin with the Rust
binary `opao`, compare with the truth.

Run: python3 simulation/test_end_to_end.py   (pytest finds the test_* functions too)
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def run_opao(frames_dir: Path | str) -> dict:
    """opao's estimate (its JSON output) for a directory of frames, or {"error": message}."""
    run = subprocess.run(["cargo", "run", "--release", "--quiet", "--", str(frames_dir)],
                         cwd=ROOT, capture_output=True, text=True)
    return json.loads(run.stdout) if run.returncode == 0 else {"error": run.stderr.strip()}


def errors(est: dict, truth: dict) -> dict:
    """Errors of the estimate. The error on omega is also split, in % of the true rate, along the line of
    sight (z) and across it (along the true axis seen in the image plane)."""
    axis = np.array(truth["axis"])
    omega = axis * 2 * np.pi / truth["period_s"]
    d = (np.array(est["omega_rad_s"]) - omega) / np.linalg.norm(omega)
    axis_err = float(np.degrees(np.arccos(np.clip(np.dot(est["axis"], axis), -1, 1))))
    return {
        "period_err_pct": 100 * (est["period_s"] / truth["period_s"] - 1),
        "period_err_sigma": (est["period_s"] - truth["period_s"]) / est["period_sigma_s"],
        "axis_err_deg": axis_err,
        "axis_err_sigma": axis_err / est["axis_sigma_deg"],
        "omega_err_los_pct": float(100 * d[2]),
        "omega_err_plane_pct": float(100 * d[:2] @ axis[:2] / max(float(np.linalg.norm(axis[:2])), 1e-12)),
    }


def measure(frames: int, seed: int = 3) -> dict:
    """Render `frames` images 15 s apart, run opao on them, return the estimate's errors."""
    with tempfile.TemporaryDirectory() as tmp:
        render = [sys.executable, str(ROOT / "render" / "sphere.py"), tmp, "--frames", str(frames), "--seed", str(seed)]
        subprocess.run(render, check=True)
        est, truth = run_opao(tmp), json.loads((Path(tmp) / "truth.json").read_text())
    assert "error" not in est, est["error"]
    result = errors(est, truth)
    axis_err = result["axis_err_deg"]
    print(f"{frames} images: period {est['period_s'] / 60:.2f} ± {est['period_sigma_s'] / 60:.2f} min "
          f"(true {truth['period_s'] / 60:.2f}, off by {result['period_err_pct']:+.2f}% = "
          f"{result['period_err_sigma']:+.1f} σ); axis {axis_err:.2f}° off ({result['axis_err_sigma']:.1f} σ); "
          f"{est['median_matches']} details matched per pair")
    return result


def test_thirty_minutes_of_images() -> None:
    r = measure(120)
    assert abs(r["period_err_pct"]) < 1 and r["axis_err_deg"] < 2, r
    assert abs(r["period_err_sigma"]) < 3 and r["axis_err_sigma"] < 3, r  # the error bars cover the truth


def test_first_two_and_a_half_minutes() -> None:
    r = measure(11)  # 10 pairs, under a tenth of a turn
    assert abs(r["period_err_pct"]) < 3 and r["axis_err_deg"] < 5, r
    assert abs(r["period_err_sigma"]) < 3 and r["axis_err_sigma"] < 3, r


if __name__ == "__main__":
    test_thirty_minutes_of_images()
    test_first_two_and_a_half_minutes()
    print("ok")
