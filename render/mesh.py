"""Render a spinning asteroid of real shape seen by an onboard camera: 16-bit PNG frames, frames.txt, truth.json.

Usage: python3 -I render/mesh.py SHAPE OUT_DIR [--tilt-deg 30] [--frames 120] [--dt 15] [--period-min 28]
                                 [--spots 140] [--seed 3]
SHAPE: a Wavefront .obj file, a PDS vertex-facet .tab file (Gaskell models), "sphere", or "kamooalewa"
(ellipsoid 68 x 46 x 39 m from lightcurve inversion, Zhang et al. 2026).
The body spins about its axis of largest inertia, tilted by --tilt-deg from the line of sight.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

# ponytail: orthographic view, Lommel-Seeliger shading, cast shadows from a depth map seen from the Sun.
# No Hapke photometry, no perspective, no spacecraft motion: later steps of the protocol.
N_PX, R_MAX_PX, NOISE, FULL_SCALE = 256, 110.0, 0.01, 1.2  # image size, farthest surface point (px), noise, 16-bit scale
SPOT_SIGMA, SPOT_CONTRAST = (0.035, 0.07), (0.35, 0.6)  # dark albedo spots, as in sphere.py
AXIS_AZIMUTH_DEG = 60.0  # direction in the image towards which the spin axis is tilted
KAMOOALEWA_AXES_M = (68.0, 46.0, 39.0)
ICOSPHERE_LEVEL = 6  # 81 920 facets
SHADOW_BIAS_PX = 1.0
MAX_SHADOW_SLOPE = 4.0
C0 = N_PX / 2 - 0.5  # pixel (row i, column j) sits at x = j - C0, y = C0 - i


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


SUN = unit(np.array([0.45, 0.15, 1.0]))  # camera frame: x right, y up, z towards the camera; phase ~26°


def rodrigues(k: np.ndarray, ang: float) -> np.ndarray:
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


# ---------------------------------------------------------------- shapes: (facets, 3 vertices, xyz)

def icosphere(level: int) -> np.ndarray:
    t = (1 + 5**0.5) / 2
    v = unit(np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                       [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float))
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
                  [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
                  [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    tris = v[f]
    for _ in range(level):
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        ab, bc, ca = unit(a + b), unit(b + c), unit(c + a)
        tris = np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return tris


def checked(vertices: np.ndarray, faces: np.ndarray, source: str) -> np.ndarray:
    """Facets from vertex and face tables read from a file: indices in range, coordinates finite."""
    if len(faces) < 4 or faces.min() < 0 or faces.max() >= len(vertices) or not np.isfinite(vertices).all():
        raise ValueError(f"{source}: not a usable shape model")
    return vertices[faces]


def load_obj(path: Path) -> np.ndarray:
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        tok = line.split()
        if tok[:1] == ["v"]:
            vertices.append([float(x) for x in tok[1:4]])
        elif tok[:1] == ["f"]:
            idx = [int(t.split("/")[0]) for t in tok[1:]]
            idx = [i - 1 if i > 0 else len(vertices) + i for i in idx]  # 1-based, or relative if negative
            faces += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]  # fan for polygons
    return checked(np.array(vertices), np.array(faces), path.name)


def load_tab(path: Path) -> np.ndarray:
    """PDS vertex-facet table: 'nv nf', then nv lines 'id x y z', then nf lines 'id v1 v2 v3' (1-based)."""
    tok = path.read_text().split()
    nv, nf = int(tok[0]), int(tok[1])
    if len(tok) < 2 + 4 * (nv + nf):
        raise ValueError(f"{path.name}: truncated shape model")
    vertices = np.array(tok[2:2 + 4 * nv], float).reshape(nv, 4)[:, 1:]
    faces = np.array(tok[2 + 4 * nv:2 + 4 * (nv + nf)], int).reshape(nf, 4)[:, 1:] - 1
    return checked(vertices, faces, path.name)


def load_shape(spec: str) -> np.ndarray:
    if spec == "sphere":
        return icosphere(ICOSPHERE_LEVEL)
    if spec == "kamooalewa":
        return icosphere(ICOSPHERE_LEVEL) * np.array(KAMOOALEWA_AXES_M) / 2
    path = Path(spec)
    loaders = {".obj": load_obj, ".tab": load_tab}
    if path.suffix.lower() not in loaders:
        raise ValueError(f"{path.name}: expected .obj or .tab, or 'sphere' / 'kamooalewa'")
    return loaders[path.suffix.lower()](path)


def to_body_frame(tris: np.ndarray) -> np.ndarray:
    """Centre of mass at the origin, x = longest axis, z = shortest (largest inertia: the spin axis),
    scaled so the farthest point sits R_MAX_PX from the centre; facets wound outwards."""
    vol = np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])) / 6  # tetrahedra from the origin
    if vol.sum() < 0:
        tris, vol = tris[:, [0, 2, 1]], -vol
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    s = a + b + c
    com = (vol[:, None] * s).sum(0) / (4 * vol.sum())
    outer = sum(np.einsum("ij,ik->ijk", x, x) for x in (a, b, c, s))
    second = np.einsum("i,ijk->jk", vol / 20, outer) - vol.sum() * np.outer(com, com)
    axes = np.linalg.eigh(second)[1][:, ::-1]  # longest, middle, shortest
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    body = (tris - com) @ axes
    return body * (R_MAX_PX / np.linalg.norm(body, axis=-1).max())


def albedo(tris: np.ndarray, n_spots: int, rng: np.random.Generator) -> np.ndarray:
    """Dark spots defined on the unit sphere, mapped radially onto the surface."""
    spots = unit(rng.normal(size=(n_spots, 3)))
    sig, con = rng.uniform(*SPOT_SIGMA, n_spots), rng.uniform(*SPOT_CONTRAST, n_spots)
    d = unit(tris.mean(1))
    return np.clip(1 - (con * np.exp(-(2 - 2 * d @ spots.T) / (2 * sig**2))).sum(1), 0.15, 1)


# ---------------------------------------------------------------- rendering

def rasterize(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Front-most facet at each pixel centre, viewed along -z: facet index (-1 where none) and depth."""
    px, py = tris[..., 0] + C0, C0 - tris[..., 1]  # column and row of each vertex
    j0, i0 = np.ceil(px.min(1)).astype(int), np.ceil(py.min(1)).astype(int)
    j1, i1 = np.floor(px.max(1)).astype(int), np.floor(py.max(1)).astype(int)
    k = int(max((j1 - j0).max(), (i1 - i0).max(), 0)) + 1
    dj, di = (g.ravel() for g in np.meshgrid(np.arange(k), np.arange(k)))
    jj, ii = j0[:, None] + dj, i0[:, None] + di
    ok = (jj <= j1[:, None]) & (ii <= i1[:, None]) & (jj >= 0) & (jj < N_PX) & (ii >= 0) & (ii < N_PX)
    f, m = np.nonzero(ok)
    jj, ii = jj[f, m], ii[f, m]
    (ax, bx, cx), (ay, by, cy) = px[f].T, py[f].T
    with np.errstate(divide="ignore", invalid="ignore"):  # degenerate facets give NaN, never inside
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        l1 = ((by - cy) * (jj - cx) + (cx - bx) * (ii - cy)) / den
        l2 = ((cy - ay) * (jj - cx) + (ax - cx) * (ii - cy)) / den
    l3 = 1 - l1 - l2
    inside = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
    z = (np.stack([l1, l2, l3], 1) * tris[f, :, 2]).sum(1)
    f, pix, z = f[inside], (ii * N_PX + jj)[inside], z[inside]
    order = np.lexsort((-z, pix))  # by pixel, nearest first
    first = order[np.r_[True, pix[order][1:] != pix[order][:-1]]]
    face, depth = np.full(N_PX * N_PX, -1), np.full(N_PX * N_PX, -np.inf)
    face[pix[first]], depth[pix[first]] = f[first], z[first]
    return face.reshape(N_PX, N_PX), depth.reshape(N_PX, N_PX)


def sunlit(points: np.ndarray, mu0: np.ndarray, tris: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """True where nothing stands between the point and the Sun: depth test against the body seen from the Sun."""
    e1 = unit(np.cross([0.0, 1.0, 0.0], SUN))
    to_sun = np.stack([e1, np.cross(SUN, e1), SUN])  # rows: x, y, z (towards the Sun) of the Sun's view
    _, depth = rasterize(tris[normals @ SUN > 0] @ to_sun.T)
    q = points @ to_sun.T
    j = np.clip(np.rint(q[:, 0] + C0).astype(int), 0, N_PX - 1)
    i = np.clip(np.rint(C0 - q[:, 1]).astype(int), 0, N_PX - 1)
    slope = np.minimum(np.sqrt(1 - mu0**2) / np.maximum(mu0, 1e-6), MAX_SHADOW_SLOPE)
    return depth[i, j] <= q[:, 2] + SHADOW_BIAS_PX * (1 + slope)


def render_frame(tris: np.ndarray, alb: np.ndarray, rng: np.random.Generator, shadows: bool = True) -> np.ndarray:
    """Lommel-Seeliger shading with cast shadows, orthographic view along -z, plus sensor noise."""
    normals = unit(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]))
    front = np.nonzero(normals[:, 2] > 0)[0]
    face, depth = rasterize(tris[front])
    hit = face >= 0
    f = front[face[hit]]
    ii, jj = np.nonzero(hit)
    points = np.stack([jj - C0, C0 - ii, depth[hit]], 1)
    mu0 = np.clip(normals[f] @ SUN, 0, None)
    lit = (mu0 > 0) & (sunlit(points, mu0, tris, normals) if shadows else True)
    img = np.zeros((N_PX, N_PX))
    img[hit] = alb[f] * mu0 / (mu0 + normals[f, 2]) * lit
    return img + rng.normal(0, NOISE, img.shape)


def spin_axis(tilt_deg: float) -> np.ndarray:
    tilt, az = np.radians(tilt_deg), np.radians(AXIS_AZIMUTH_DEG)
    return np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])


def main() -> None:
    ap = argparse.ArgumentParser(description="Render a spinning asteroid of real shape seen by an onboard camera.")
    ap.add_argument("shape", help=".obj or .tab shape model, 'sphere' or 'kamooalewa'")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--tilt-deg", type=float, default=30.0, help="angle between the spin axis and the line of sight")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--dt", type=float, default=15.0, help="seconds between frames")
    ap.add_argument("--period-min", type=float, default=28.0, help="spin period in minutes (Kamo'oalewa-like)")
    ap.add_argument("--spots", type=int, default=140, help="dark albedo spots on the surface")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--no-shadows", action="store_true", help="no cast shadows, to tell their effect apart")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    body = to_body_frame(load_shape(a.shape))
    alb = albedo(body, a.spots, rng)
    axis, period = spin_axis(a.tilt_deg), a.period_min * 60
    tip = np.cross([0.0, 0.0, 1.0], axis)  # turns the body's z (spin axis) onto the tilted axis
    r0 = rodrigues(unit(tip), np.arccos(axis[2])) if np.linalg.norm(tip) > 1e-12 else np.eye(3)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for k in range(a.frames):
        turn = rodrigues(axis, 2 * np.pi * k * a.dt / period) @ r0
        img = render_frame(body @ turn.T, alb, rng, shadows=not a.no_shadows)
        name = f"{k:04d}.png"
        Image.fromarray(np.round(np.clip(img / FULL_SCALE, 0, 1) * 65535).astype(np.uint16)).save(a.out_dir / name)
        lines.append(f"{k * a.dt:.3f} {name}")
    (a.out_dir / "frames.txt").write_text("\n".join(lines) + "\n")
    truth = {"shape": Path(a.shape).name, "period_s": period, "axis": axis.round(6).tolist(),
             "tilt_deg": a.tilt_deg, "sun": SUN.round(6).tolist(), "dt_s": a.dt, "frames": a.frames,
             "spots": a.spots, "seed": a.seed, "shadows": not a.no_shadows, "frame": "camera: x right, y up, z towards the camera"}
    (a.out_dir / "truth.json").write_text(json.dumps(truth, indent=1) + "\n")


if __name__ == "__main__":
    main()
