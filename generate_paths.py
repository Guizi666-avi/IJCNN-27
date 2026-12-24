"""Diverse expert paths per segment: Differential Evolution over cubic B-splines.

    python generate_paths.py maps/map_seed_0.json
    python generate_paths.py maps/*.json --workers 4   (wildcards work in PowerShell too)

Keep this file next to generate_maps.py.
"""
import argparse
import glob
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from generate_maps import astar, min_distance

N_CTRL, DEGREE, N_POINTS = 6, 3, 60
SDF_RES = 0.05


# ------------------------------------------------------------------ B-spline
def basis_matrix(n_samples):
    """(n_samples, 6) matrix of a clamped uniform cubic B-spline."""
    knots = np.r_[[0.0] * DEGREE, np.linspace(0, 1, N_CTRL - DEGREE + 1), [1.0] * DEGREE]
    u = np.linspace(0, 1, n_samples)
    u[-1] = 1 - 1e-12
    B = ((knots[:-1] <= u[:, None]) & (u[:, None] < knots[1:])).astype(float)
    for d in range(1, DEGREE + 1):                      # Cox-de Boor recursion
        nxt = np.zeros((n_samples, B.shape[1] - 1))
        for i in range(nxt.shape[1]):
            left, right = knots[i + d] - knots[i], knots[i + d + 1] - knots[i + 1]
            if left > 0:
                nxt[:, i] += (u - knots[i]) / left * B[:, i]
            if right > 0:
                nxt[:, i] += (knots[i + d + 1] - u) / right * B[:, i + 1]
        B = nxt
    return B


B_EVAL = basis_matrix(100)     # used inside DE
B_DENSE = basis_matrix(600)    # used for the exact final check


def resample(curves, n=N_POINTS):
    """Resample curves (P,M,3) to n points equally spaced by arc length."""
    step = np.linalg.norm(np.diff(curves, axis=1), axis=2)
    s = np.concatenate([np.zeros((len(curves), 1)), np.cumsum(step, axis=1)], axis=1)
    s /= np.maximum(s[:, -1:], 1e-12)
    t = np.linspace(0, 1, n)
    out = np.empty((len(curves), n, 3))
    for i, (si, c) in enumerate(zip(s, curves)):
        for k in range(3):
            out[i, :, k] = np.interp(t, si, c[:, k])
    return out


def path_distance(a, b):
    """Mean distance between matching points; broadcasts over leading axes."""
    return np.linalg.norm(a - b, axis=-1).mean(axis=-1)


# ------------------------------------------------------- distance field
class DistanceField:
    """Obstacle distances precomputed on a grid, so DE runs quickly."""

    def __init__(self, obstacles, bounds):
        self.n = np.ceil(bounds / SDF_RES).astype(int) + 1
        axes = [np.linspace(0, b, n) for b, n in zip(bounds, self.n)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        self.d = min_distance(grid.reshape(-1, 3), obstacles).reshape(self.n)
        self.scale = (self.n - 1) / bounds

    def __call__(self, p):                              # trilinear lookup
        x = np.clip(p * self.scale, 0, self.n - 1.000001)
        i = x.astype(int)
        f = x - i
        out = 0.0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = ((f[..., 0] if dx else 1 - f[..., 0])
                         * (f[..., 1] if dy else 1 - f[..., 1])
                         * (f[..., 2] if dz else 1 - f[..., 2]))
                    out = out + w * self.d[i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz]
        return out


# ------------------------------------------------------- Differential Evolution
def differential_evolution(cost, init, lo, hi, rng, iters, F=0.6, CR=0.9):
    """Vectorised DE/rand/1/bin."""
    pop = init.copy()
    fit = cost(pop)
    n, dim = pop.shape
    for _ in range(iters):
        # three distinct donors per individual, none equal to itself
        keys = rng.random((n, n))
        np.fill_diagonal(keys, np.inf)
        r = np.argsort(keys, axis=1)[:, :3]
        mutant = np.clip(pop[r[:, 0]] + F * (pop[r[:, 1]] - pop[r[:, 2]]), lo, hi)
        mask = rng.random((n, dim)) < CR
        mask[np.arange(n), rng.integers(dim, size=n)] = True
        trial = np.where(mask, mutant, pop)
        trial_fit = cost(trial)
        better = trial_fit < fit
        pop[better], fit[better] = trial[better], trial_fit[better]
    return pop[np.argmin(fit)]


def control_points(x, a, b):
    """x (P,12) -> control points (P,6,3) with fixed endpoints."""
    P = len(x)
    return np.concatenate([np.broadcast_to(a, (P, 1, 3)), x.reshape(P, N_CTRL - 2, 3),
                           np.broadcast_to(b, (P, 1, 3))], axis=1)


def plan_segment(a, b, field, obstacles, bounds, rng, args):
    straight = np.linalg.norm(b - a)
    r = args.radius
    lo = np.tile(np.full(3, r), N_CTRL - 2)
    hi = np.tile(bounds - r, N_CTRL - 2)
    line = np.linspace(a, b, N_CTRL)[1:-1]
    found = []                                          # accepted paths
    shortest = None
    guide = None                                        # A* warm start, if needed

    for attempt in range(args.paths * 4):
        if len(found) == args.paths:
            break
        previous = np.array([f["points"] for f in found])
        limit = args.max_length_ratio * shortest if shortest else np.inf

        def cost(x):
            curve = B_EVAL @ control_points(x, a, b)    # (P,100,3)
            seg = np.diff(curve, axis=1)
            length = np.linalg.norm(seg, axis=2).sum(axis=1)
            bend = np.linalg.norm(np.diff(curve, n=2, axis=1), axis=2)
            hit = np.maximum(0, r + 0.03 - field(curve))
            outside = np.maximum(0, r - curve) + np.maximum(0, curve - (bounds - r))
            J = (length / straight
                 + 3.0 * (bend ** 2).sum(axis=1) * len(B_EVAL) / straight ** 2
                 + 100 * hit.mean(axis=1) + 500 * hit.max(axis=1)
                 + 500 * outside.sum(axis=(1, 2))
                 + 10 * np.maximum(0, length - limit) / straight)
            if len(found):                              # push away from earlier paths
                pts = resample(curve)
                gap = path_distance(pts[:, None], previous[None]).min(axis=1)
                J += 3.0 * np.maximum(0, args.separation - gap) / args.separation
            return J

        # population spread around the straight line, with a random widening
        spread = rng.uniform(0.3, 1.0) * max(straight, 1.0) * 0.6
        offset = rng.normal(0, spread / 2, 3)
        init = (line + offset).ravel() + rng.normal(0, spread / 2, (args.population, lo.size))
        init = np.clip(init, lo, hi)
        if guide is not None:
            init[: args.population // 5] = np.clip(
                guide + rng.normal(0, 0.15, (args.population // 5, lo.size)), lo, hi)

        best = differential_evolution(cost, init, lo, hi, rng, args.iterations)
        ctrl = control_points(best[None], a, b)[0]
        dense = B_DENSE @ ctrl
        length = float(np.linalg.norm(np.diff(dense, axis=0), axis=1).sum())
        points = resample(dense[None])[0]

        # exact acceptance test on the true obstacle geometry
        valid = (min_distance(dense, obstacles).min() >= r
                 and dense.min() >= r - 1e-6 and (bounds - dense).min() >= r - 1e-6
                 and length <= limit * 1.02
                 and all(path_distance(points, f["points"]) >= args.min_gap for f in found))
        if valid:
            found.append({"control_points": ctrl, "points": points, "length": length})
            shortest = min(shortest or length, length)
        elif not found and guide is None:
            res = 0.1
            free = field(np.stack(np.meshgrid(
                *[np.arange(res / 2, v, res) for v in bounds], indexing="ij"),
                axis=-1)) >= r + res / 2
            route = astar(free, a, b, res)
            if route:
                guide = resample(np.array(route)[None], N_CTRL)[0, 1:-1].ravel()
    return found


def add_diversity(paths):
    """Per-path and per-segment diversity from the 60-point distances."""
    if len(paths) < 2:
        for p in paths:
            p["diversity"] = 0.0
        return 0.0, 0.0, []
    pts = np.array([p["points"] for p in paths])
    D = path_distance(pts[:, None], pts[None])
    for p, row in zip(paths, D):
        p["diversity"] = float(row.sum() / (len(paths) - 1))
    pairs = D[np.triu_indices(len(paths), 1)]
    return float(pairs.mean()), float(pairs.min()), D.tolist()


def process_map(file, args):
    file = Path(file)
    data = json.loads(file.read_text(encoding="utf-8"))
    pts = np.array([data["start"], *data["waypoints"], data["goal"]])
    bounds = np.array(args.size, dtype=float)
    field = DistanceField(data["obstacles"], bounds)
    segments = []
    for k, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        rng = np.random.default_rng([args.seed, zlib.crc32(file.stem.encode()), k])
        paths = plan_segment(a, b, field, data["obstacles"], bounds, rng, args)
        mean, low, matrix = add_diversity(paths)
        print(f"{file.stem} segment {k}: {len(paths)}/{args.paths} paths, "
              f"diversity mean {mean:.3f} m, min {low:.3f} m", flush=True)
        segments.append({
            "segment": k, "from": a.tolist(), "to": b.tolist(),
            "diversity_mean": mean, "diversity_min": low, "distance_matrix": matrix,
            "paths": [{"length": p["length"], "diversity": p["diversity"],
                       "control_points": p["control_points"].tolist(),
                       "points": p["points"].tolist()} for p in paths],
        })
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{file.stem}_paths.json"
    target.write_text(json.dumps({"map": file.name, "radius": args.radius,
                                  "segments": segments}), encoding="utf-8")
    print(f"Saved {target}")


def main():
    ap = argparse.ArgumentParser(description="DE + B-spline expert path generator.")
    ap.add_argument("maps", nargs="+", help="map JSON files")
    ap.add_argument("--paths", type=int, default=10, help="paths per segment")
    ap.add_argument("--radius", type=float, default=0.10, help="UAV safety radius (m)")
    ap.add_argument("--size", type=float, nargs=3, default=[5.0, 5.0, 3.0],
                    help="workspace; must match the value used for the maps")
    ap.add_argument("--separation", type=float, default=0.5,
                    help="target distance between paths (m); higher = more diverse")
    ap.add_argument("--min-gap", type=float, default=0.10,
                    help="reject a path closer than this to an accepted one (m)")
    ap.add_argument("--max-length-ratio", type=float, default=2.0,
                    help="maximum length relative to the shortest path found so far")
    ap.add_argument("--population", type=int, default=50)
    ap.add_argument("--iterations", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="maps processed in parallel")
    ap.add_argument("--out-dir", default="paths")
    args = ap.parse_args()

    files = [f for m in args.maps for f in (sorted(glob.glob(m)) or [m])]
    missing = [f for f in files if not Path(f).is_file()]
    if missing:
        ap.error(f"file not found: {missing[0]}")
    if args.paths < 1 or args.population < 4 or args.separation <= 0:
        ap.error("need --paths >= 1, --population >= 4, --separation > 0")

    run = partial(process_map, args=args)
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(run, files))
    else:
        for f in files:
            run(f)


if __name__ == "__main__":
    main()
