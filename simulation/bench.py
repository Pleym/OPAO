"""Measurement bench: every method on the same inputs, and the README's figures.

1. The Wahba solvers alone (examples/wahba_bench.rs): accuracy against noise and the Cramér–Rao bound,
   digits kept as the directions crowd into a narrow cone, turns up to half a turn, speed.
2. The whole pipeline on the rendered sequences of the shapes study (4 shapes × 3 tilts of the axis;
   30 min and 2.5 min of images): each stage (pairs, tracks, rematch), and each solver.
Writes out/bench/{wahba,pipeline}.json and out/bench/tables.md, and the figures into docs/figures/.

Run: python3 simulation/bench.py [--reuse]   (~1 min, plus ~5 min the first time to render the images;
--reuse keeps the measurements already in out/bench and only redraws)
"""

import json
import os
import platform
import subprocess
import sys

import matplotlib
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFilter, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after the backend)

from concurrent.futures import ThreadPoolExecutor  # noqa: E402

from shapes_study import SHAPES, SHORT_FRAMES, TILTS_DEG, first_frames, sequence  # noqa: E402  # pyright: ignore[reportMissingImports]
from test_end_to_end import ROOT, errors  # noqa: E402  # pyright: ignore[reportMissingImports]

OUT, FIGURES, STUDY = ROOT / "out" / "bench", ROOT / "docs" / "figures", ROOT / "out" / "study"
OPAO, WAHBA_BENCH = ROOT / "target" / "release" / "opao", ROOT / "target" / "release" / "examples" / "wahba_bench"
STAGES = {"pairs": "pairs (sphere model)", "tracks": "tracks", "rematch": "rematch"}
SOLVERS = ("svd-jacobi", "svd-nalgebra", "q-method", "quest", "quest-lean", "foam", "triad")
LABELS = {"svd-jacobi": "SVD Jacobi (lib.rs)", "svd-nalgebra": "SVD nalgebra", "q-method": "q-method (Davenport)",
          "quest": "QUEST", "quest-lean": "Certified QUEST (Lean 4)", "foam": "FOAM", "triad": "TRIAD",
          "quest-unrotated": "QUEST without sequential rotations"}
SHAPE_NAMES = {"sphere": "sphere", "kamooalewa": "Kamoʻoalewa", "ryugu": "Ryugu", "itokawa": "Itokawa"}
# reference palette of the dataviz skill: categorical slots in their fixed order, one per solver (red, slot 8,
# would sit next to FOAM's magenta: too close, so the certified QUEST takes violet); an ordinal blue ramp (steps
# 250, 500, 700) for the stages, which come in order
COLOURS: dict[str, str] = dict(zip(("svd-jacobi", "svd-nalgebra", "q-method", "quest", "foam", "triad", "quest-lean",
                                    "quest-unrotated"),
                                   ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")))
STAGE_COLOURS: dict[str, str] = dict(zip(STAGES, ("#84b9f3", "#2370cd", "#0e3d7e")))
INK, MUTED, GRID, QUIET = "#191919", "#666666", "#e5e5e5", "#c4c4c4"
FLOOR = 1e-15  # errors of exactly 0 drawn here, on the log scales
HERO, HERO_STEP, HERO_SCALE, TRAIL = "itokawa-60", 3, 1.75, 6  # sequence, one frame in three, scale, trails
BLACK = 0.03  # below this fraction of the white, the sky: black, so the animation compresses
AXIS_PX = 140  # half length of a spin axis lying in the image plane, drawn over the body (~110 px)
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def run(job: tuple) -> dict:
    """One run of opao: its errors against the truth, or the error it printed."""
    shape, tilt, frames, frames_dir, wahba, stage = job
    row = {"shape": shape, "tilt_deg": tilt, "frames": frames, "wahba": wahba, "stage": stage}
    done = subprocess.run([OPAO, frames_dir, "--wahba", wahba, "--stage", stage], capture_output=True, text=True)
    if done.returncode != 0:
        return {**row, "error": done.stderr.strip()}
    est = json.loads(done.stdout)
    truth = json.loads((STUDY / f"{shape}-{tilt}" / "truth.json").read_text())
    return {**row, **errors(est, truth), "tracks_used": est["tracks_used"], "time_ms": est["time_ms"]}


def measure(reuse: bool) -> tuple[dict, list[dict]]:
    """The solver bench and every (sequence, duration, solver, stage) run of the pipeline."""
    if reuse and (OUT / "pipeline.json").exists():
        return json.loads((OUT / "wahba.json").read_text()), json.loads((OUT / "pipeline.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cargo", "build", "--release", "--quiet", "--bins", "--examples"], cwd=ROOT, check=True)
    wahba = subprocess.run([WAHBA_BENCH], capture_output=True, text=True, check=True).stdout
    (OUT / "wahba.json").write_text(wahba)
    jobs = []
    for shape in SHAPES:
        for tilt in TILTS_DEG:
            seq = sequence(STUDY, shape, tilt, reuse=True)
            for frames, frames_dir in ((120, seq), (SHORT_FRAMES, first_frames(seq, SHORT_FRAMES))):
                jobs += [(shape, tilt, frames, frames_dir, "svd-jacobi", stage) for stage in STAGES]
                jobs += [(shape, tilt, frames, frames_dir, s, stage) for s in SOLVERS[1:] for stage in ("pairs", "rematch")]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        rows = list(pool.map(run, jobs))
    (OUT / "pipeline.json").write_text(json.dumps(rows, indent=1) + "\n")
    return json.loads(wahba), rows


def style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def machine() -> str:
    found = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
    return found.stdout.strip() if found.returncode == 0 else platform.machine()


def solver_figure(w: dict) -> None:
    fig, ((noise, cone), (turn, speed)) = plt.subplots(2, 2, figsize=(12, 8.8))
    sigma, v = w["noise"]["sigma_rad"], w["noise"]["values"]
    spread = max(abs(a / b - 1) for s in SOLVERS if s != "triad" for a, b in zip(v[s], v["svd-jacobi"]))
    assert spread < 1e-3, f"the optimal solvers differ by {spread:.1e}: draw them apart"
    noise.loglog(sigma, v["svd-jacobi"], color=COLOURS["svd-jacobi"], lw=1.5, marker="o", ms=6,
                 label="the six optimal solvers, overlapping")
    noise.loglog(sigma, v["triad"], color=COLOURS["triad"], lw=1.5, marker="s", ms=6, label="TRIAD")
    noise.loglog(sigma, v["cramer-rao"], color=MUTED, lw=1.5, ls="--", label="Cramér–Rao bound")
    noise.set(xlabel="noise on each direction, σ (rad)", ylabel="RMS rotation error (°)")
    noise.legend(frameon=False)
    style(noise, "(a) Against noise: 20 directions, 1000 draws")

    half, v = w["cone"]["half_angle_deg"], w["cone"]["values"]
    for s in SOLVERS:
        cone.loglog(half, np.maximum(v[s], FLOOR), color=COLOURS[s], lw=1.5, marker="o", ms=5, label=LABELS[s])
    cone.invert_xaxis()
    cone.set(xlabel="half-angle of the cone the directions fall in (°)", ylabel="worst error, noise-free (°)")
    cone.legend(frameon=False, fontsize=9, ncol=2)
    style(cone, "(b) Digits kept as the directions crowd together")

    angles, v = w["turn"]["turn_deg"], w["turn"]["values"]
    xs = range(len(angles))
    shown = ("quest-unrotated", "quest", "quest-lean")
    for k, s in enumerate(s for s in SOLVERS if s not in shown):
        turn.semilogy(xs, np.maximum(v[s], FLOOR), color=QUIET, lw=1.2, label="the other solvers" if k == 0 else None)
    for s in shown:
        turn.semilogy(xs, np.maximum(v[s], FLOOR), color=COLOURS[s], lw=1.5, marker="s" if s == "quest-lean" else "o",
                      ms=6, label=LABELS[s] if s != "quest" else "QUEST, with sequential rotations")
    turn.set_xticks(list(xs), [f"{a:g}°" for a in angles], rotation=30)
    turn.set(xlabel="rotation angle", ylabel="worst error, noise-free (°)")
    turn.legend(frameon=False, loc="upper left")
    style(turn, "(c) Up to the half-turn")

    k = w["speed"]["vectors"].index(32)
    times = sorted(((w["speed"]["values"][s][k], s) for s in SOLVERS), reverse=True)
    bars = speed.barh([LABELS[s] for _, s in times], [t for t, _ in times], color=[COLOURS[s] for _, s in times],
                      height=0.62)
    speed.bar_label(bars, [f"{t:.0f} ns" for t, _ in times], padding=4, color=INK, fontsize=10)
    speed.set(xlabel=f"time per solve (ns), 32 directions — {machine()}")
    speed.set_xlim(0, 1.18 * times[0][0])
    style(speed, "(d) Speed")
    speed.grid(False, axis="y")
    fig.tight_layout()
    fig.savefig(FIGURES / "solvers.svg", metadata={"Date": None})
    plt.close(fig)


def pipeline_figure(rows: list[dict]) -> None:
    index = {(r["shape"], r["tilt_deg"], r["frames"], r["wahba"], r["stage"]): r for r in rows}
    cases = [(s, t) for s in SHAPES for t in TILTS_DEG][::-1]  # drawn bottom up: the first shape on top
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.6), sharey=True)
    spans = ((120, "30 min, 120 images"), (SHORT_FRAMES, "2.5 min, 11 images"))
    measures = (("period_err_pct", "period", "|period error| (%)"), ("axis_err_deg", "axis", "axis error (°)"))
    for row_axes, (frames, span) in zip(axes, spans):
        for ax, (key, what, label) in zip(row_axes, measures):
            for y, case in enumerate(cases):
                found = [index.get((*case, frames, "svd-jacobi", stage), {}) for stage in STAGES]
                xs = [abs(f[key]) if key in f else np.nan for f in found]
                ax.plot(xs, [y] * len(xs), color=GRID, lw=2, zorder=1)
                for stage, x in zip(STAGES, xs):
                    ax.scatter([x], [y], s=64, color=STAGE_COLOURS[stage], edgecolors="white", linewidths=1.5, zorder=2,
                               label=STAGES[stage] if y == 0 else None)
            for boundary in range(len(TILTS_DEG), len(cases), len(TILTS_DEG)):
                ax.axhline(boundary - 0.5, color=GRID, lw=0.8)
            ax.set_xscale("log")
            ax.set_xlabel(label)
            ax.set_yticks(range(len(cases)), [f"{SHAPE_NAMES[s]}, axis at {t}°" for s, t in cases])
            style(ax, f"{span}: {what}")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, title="pipeline stage (SVD Jacobi solver)")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURES / "pipeline.svg", metadata={"Date": None})
    plt.close(fig)


def grey(raw: np.ndarray, white: float) -> Image.Image:
    """A 16-bit frame as an 8-bit image, slightly brightened."""
    level = np.clip(raw / white, 0, 1)
    return Image.fromarray((255 * np.where(level < BLACK, 0, level) ** 0.75).astype(np.uint8))


def hero() -> None:
    """Animation of the Itokawa sequence, with the details opao tracks and the spin axis it finds."""
    seq, track_file = STUDY / HERO, OUT / "tracks.json"
    done = subprocess.run([OPAO, seq, "--tracks", track_file], capture_output=True, text=True, check=True)
    est, truth, tracks = json.loads(done.stdout), json.loads((seq / "truth.json").read_text()), json.loads(track_file.read_text())
    names = {float(t): name for t, name in (line.split() for line in (seq / "frames.txt").read_text().splitlines())}
    seen: dict[int, dict[int, tuple[float, float]]] = {}
    for track, frame, x, y, _ in tracks["details"]:
        seen.setdefault(frame, {})[track] = (x, y)
    raw = [np.asarray(Image.open(seq / names[float(t)]), dtype=np.float64) for t in tracks["t"]]
    white, size = np.percentile(raw[0], 99.9), int(raw[0].shape[0] * HERO_SCALE)
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 13)  # DejaVu: every symbol the captions use
    at = lambda x, y: (x * HERO_SCALE + HERO_SCALE / 2, -y * HERO_SCALE + HERO_SCALE / 2)  # noqa: E731
    centre = np.array([size / 2, size / 2])  # the renderer puts the body's centre in the middle of the image
    found = (f"opao: P = {est['period_s'] / 60:.2f} ± {est['period_sigma_s'] / 60:.2f} min "
             f"(true {truth['period_s'] / 60:g}) · axis {errors(est, truth)['axis_err_deg']:.1f}° from the truth")
    frames = []
    for o in range(0, len(raw), HERO_STEP):
        canvas = Image.new("RGB", (size, size + 48), (25, 25, 25))
        canvas.paste(grey(raw[o], white).filter(ImageFilter.GaussianBlur(0.5)).resize((size, size), Image.Resampling.LANCZOS))
        draw = ImageDraw.Draw(canvas, "RGBA")
        for axis, colour, width in ((truth["axis"], (255, 255, 255, 170), 1), (est["axis"], (51, 140, 237, 255), 3)):
            reach = np.array([axis[0], -axis[1]]) * AXIS_PX * HERO_SCALE
            draw.line([tuple(centre - reach), tuple(centre + reach)], fill=colour, width=width)
            tip = centre + reach
            draw.ellipse((tip[0] - 4, tip[1] - 4, tip[0] + 4, tip[1] + 4), fill=colour)
        for track in seen.get(o, {}):
            trail = [at(*seen[k][track]) for k in range(max(0, o - TRAIL), o + 1) if track in seen.get(k, {})]
            if len(trail) > 1:
                draw.line(trail, fill=(244, 114, 48, 150), width=2)
            x, y = trail[-1]
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(244, 114, 48, 255))
        when = f"{tracks['t'][o] / 60:.1f}"
        draw.text((10, size + 6), f"Itokawa (real shape) · axis 60° from the line of sight · t = {when} min", font=font,
                  fill=(239, 239, 239))
        draw.text((10, size + 25), found, font=font, fill=(239, 239, 239))
        frames.append(canvas.quantize(colors=64, method=Image.Quantize.MEDIANCUT))
    frames[0].save(FIGURES / "hero.gif", save_all=True, append_images=frames[1:], duration=150, loop=0, optimize=True)


def shapes_strip() -> None:
    """The first frame of each shape of the bench, axis at 60° from the line of sight."""
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 15)
    raws = [np.asarray(Image.open(STUDY / f"{s}-60" / "0000.png"), dtype=np.float64) for s in SHAPES]
    side = raws[0].shape[0]
    strip = Image.new("RGB", (len(raws) * side, side + 30), (25, 25, 25))
    draw = ImageDraw.Draw(strip)
    for k, (raw, shape) in enumerate(zip(raws, SHAPES)):
        strip.paste(grey(raw, np.percentile(raw, 99.9)), (k * side, 0))
        draw.text((k * side + side / 2, side + 15), SHAPE_NAMES[shape], font=font, fill=(239, 239, 239), anchor="mm")
    strip.save(FIGURES / "shapes.png", optimize=True)


def sci(x: float) -> str:
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.1e}".split("e")
    return f"{mantissa}·10{str(int(exponent)).translate(SUP)}"


def tables(w: dict, rows: list[dict]) -> str:
    """The README's tables, from the measurements."""
    pick = lambda section, x_name, x: w[section][x_name].index(x)  # noqa: E731
    k_noise, k_cone = pick("noise", "sigma_rad", 1e-3), pick("cone", "half_angle_deg", 0.1)
    k_turn, k_speed = pick("turn", "turn_deg", 180.0), pick("speed", "vectors", 32)
    out = ["| solver | RMS error, noise 10⁻³ rad | worst error, 0.1° cone | worst error at 180° | time, 32 directions |",
           "|---|---|---|---|---|"]
    for s in SOLVERS:
        out.append(f"| {LABELS[s]} | {sci(w['noise']['values'][s][k_noise])}° | {sci(w['cone']['values'][s][k_cone])}° | "
                   f"{sci(w['turn']['values'][s][k_turn])}° | {w['speed']['values'][s][k_speed]:.0f} ns |")
    out.append(f"| *Cramér–Rao bound* | {sci(w['noise']['values']['cramer-rao'][k_noise])}° | | | |")

    def worst(shape: str | None, frames: int, wahba: str, stage: str, key: str) -> str:
        found = [r for r in rows if (r["frames"], r["wahba"], r["stage"]) == (frames, wahba, stage)
                 and shape in (None, r["shape"])]
        failed = sum("error" in r for r in found)
        value = max(abs(r[key]) for r in found if "error" not in r)
        return (f"{value:.2f}%" if key == "period_err_pct" else f"{value:.1f}°") + (f" ({failed} failures)" if failed else "")

    for frames, span in ((120, "30 min, 120 images"), (SHORT_FRAMES, "2.5 min, 11 images")):
        out += ["", f"**{span}**: worst error over the 3 axis tilts, period · axis", "",
                "| shape | " + " | ".join(STAGES.values()) + " |", "|---|---|---|---|"]
        for shape in SHAPES:
            cells = [f"{worst(shape, frames, 'svd-jacobi', st, 'period_err_pct')} · {worst(shape, frames, 'svd-jacobi', st, 'axis_err_deg')}"
                     for st in STAGES]
            out.append(f"| {SHAPE_NAMES[shape]} | " + " | ".join(cells) + " |")
    out += ["", "**Each solver in the pipeline** (30 min): worst error over the 4 shapes × 3 tilts, period · axis", "",
            "| solver | pairs alone (sphere model) | full pipeline |", "|---|---|---|"]
    for s in SOLVERS:
        cells = [f"{worst(None, 120, s, st, 'period_err_pct')} · {worst(None, 120, s, st, 'axis_err_deg')}" for st in ("pairs", "rematch")]
        out.append(f"| {LABELS[s]} | " + " | ".join(cells) + " |")
    full = [r["time_ms"] for r in rows if (r["frames"], r["wahba"], r["stage"]) == (120, "svd-jacobi", "rematch") and "time_ms" in r]
    out += ["", f"120 images: reading and detection {np.median([t['images'] for t in full]):.0f} ms, "
                f"spin {np.median([t['spin'] for t in full]):.0f} ms (medians, {machine()})."]
    return "\n".join(out) + "\n"


def main() -> None:
    w, rows = measure("--reuse" in sys.argv)
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "svg.fonttype": "path", "text.color": INK, "axes.labelcolor": INK})
    solver_figure(w)
    pipeline_figure(rows)
    hero()
    shapes_strip()
    (OUT / "tables.md").write_text(tables(w, rows))
    print((OUT / "tables.md").read_text())


if __name__ == "__main__":
    main()
