"""How opao copes with real asteroid shapes. Each shape is rendered with its spin axis at several angles
from the line of sight (render/mesh.py); opao measures the spin on the whole sequence (30 min, a little
over one turn) and on its first 11 frames (2.5 min); the errors are set against opao's error bars.

Run: python3 simulation/shapes_study.py [OUT_DIR, default out/study] [--reuse]   (about 5 minutes;
--reuse keeps the images already rendered there and only reruns opao)
Shape models, downloaded into out/shapes/ (see README): Ryugu SFM 49k (Watanabe et al. 2019) and
Itokawa Gaskell ver64q (PDS).
"""

import json
import subprocess
import sys
from pathlib import Path

from test_end_to_end import ROOT, errors, run_opao  # pyright: ignore[reportMissingImports]  (script dir)

SHAPES = {
    "sphere": "sphere",
    "kamooalewa": "kamooalewa",
    "ryugu": "out/shapes/ryugu/SHAPE_SFM_49k_v20180804.obj",
    "itokawa": "out/shapes/itokawa/ver64q.tab",
}
TILTS_DEG = (30, 60, 85)
SHORT_FRAMES = 11


def first_frames(seq: Path, n: int) -> Path:
    """A directory whose frames.txt lists the first n frames of seq, by absolute path."""
    short = seq / f"first{n}"
    short.mkdir(exist_ok=True)
    lines = (seq / "frames.txt").read_text().splitlines()[:n]
    short.joinpath("frames.txt").write_text("".join(f"{t} {seq / name}\n" for t, name in map(str.split, lines)))
    return short


def sequence(out: Path, shape: str, tilt: int, reuse: bool) -> Path:
    """out/<shape>-<tilt>: the images of `shape` with its axis `tilt` degrees from the line of sight, rendered
    there unless `reuse` and they already are."""
    seq = out / f"{shape}-{tilt}"
    if not (reuse and (seq / "truth.json").exists()):
        render = [sys.executable, "-I", str(ROOT / "render" / "mesh.py"), SHAPES[shape], str(seq), "--tilt-deg", str(tilt)]
        subprocess.run(render, cwd=ROOT, check=True)
    return seq


def report(r: dict) -> str:
    head = f"{r['shape']:10} axis {r['tilt_deg']:2}° from the line of sight, {r['frames']:3} images:"
    if "error" in r:
        return f"{head} failed ({r['error']})"
    return (f"{head} period {r['period_err_pct']:+6.2f}% ({r['period_err_sigma']:+5.1f} σ), "
            f"axis {r['axis_err_deg']:5.2f}° ({r['axis_err_sigma']:4.1f} σ); ω error "
            f"{r['omega_err_los_pct']:+5.2f}% along the line of sight, {r['omega_err_plane_pct']:+6.2f}% across; "
            f"{r['median_matches']} details matched, {r['tracks_used']} tracks")


def main() -> None:
    reuse = "--reuse" in sys.argv  # keep the images already rendered in OUT_DIR
    args = [a for a in sys.argv[1:] if a != "--reuse"]
    out = (Path(args[0]) if args else ROOT / "out" / "study").resolve()
    rows = []
    for shape in SHAPES:
        for tilt in TILTS_DEG:
            seq = sequence(out, shape, tilt, reuse)
            truth = json.loads((seq / "truth.json").read_text())
            for frames, frames_dir in ((truth["frames"], seq), (SHORT_FRAMES, first_frames(seq, SHORT_FRAMES))):
                est = run_opao(frames_dir)
                found = est if "error" in est else {**errors(est, truth), "median_matches": est["median_matches"],
                                                    "tracks_used": est["tracks_used"]}
                rows.append({"shape": shape, "tilt_deg": tilt, "frames": frames, **found})
                print(report(rows[-1]), flush=True)
    (out / "results.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
