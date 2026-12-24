"""Seeded 3D obstacle map generator for MuJoCo.

Example:
    python generate_maps.py --start-seed 0 --num-scenarios 5 --waypoints 4 --obstacles 25
"""
import argparse
import heapq
import json
from pathlib import Path

import numpy as np

SHAPES = ("sphere", "cube", "cuboid", "cylinder", "capsule", "ellipsoid")


# ---------------------------------------------------------------- geometry
def signed_distance(points, obs):
    """Distance from points (N,3) to an obstacle surface; negative inside.

    Sizes follow MuJoCo (half extents / radius / half height). The ellipsoid
    value is a conservative lower bound with the correct sign.
    """
    p = points - np.asarray(obs["pos"])
    c, s = np.cos(obs["yaw"]), np.sin(obs["yaw"])
    p = np.stack([c * p[:, 0] + s * p[:, 1],          # world -> obstacle frame
                  -s * p[:, 0] + c * p[:, 1],
                  p[:, 2]], axis=1)
    size = np.asarray(obs["size"])
    shape = obs["shape"]
    if shape == "sphere":
        return np.linalg.norm(p, axis=1) - size[0]
    if shape in ("cube", "cuboid"):
        q = np.abs(p) - size
        return (np.linalg.norm(np.maximum(q, 0), axis=1)
                + np.minimum(q.max(axis=1), 0))
    if shape == "cylinder":
        r, h = size
        q = np.stack([np.linalg.norm(p[:, :2], axis=1) - r,
                      np.abs(p[:, 2]) - h], axis=1)
        return (np.linalg.norm(np.maximum(q, 0), axis=1)
                + np.minimum(q.max(axis=1), 0))
    if shape == "capsule":
        r, h = size
        q = p.copy()
        q[:, 2] -= np.clip(q[:, 2], -h, h)
        return np.linalg.norm(q, axis=1) - r
    if shape == "ellipsoid":
        return (np.linalg.norm(p / size, axis=1) - 1.0) * size.min()
    raise ValueError(f"Unknown shape: {shape}")


def min_distance(points, obstacles):
    d = np.full(len(points), np.inf)
    for obs in obstacles:
        d = np.minimum(d, signed_distance(points, obs))
    return d


def segment_points(a, b, step=0.01):
    n = max(2, int(np.linalg.norm(b - a) / step) + 1)
    return a + np.linspace(0, 1, n)[:, None] * (b - a)


def is_blocked(a, b, obstacles):
    """True if the straight line a->b passes through at least one obstacle."""
    return bool(obstacles) and bool((min_distance(segment_points(a, b), obstacles) < 0).any())


# ---------------------------------------------------------------- sampling
def random_obstacle(rng, pos, scale):
    """Random shape whose characteristic half size is about `scale` metres."""
    shape = str(rng.choice(SHAPES))
    u = lambda lo=0.7, hi=1.2: float(rng.uniform(lo, hi) * scale)
    if shape == "sphere":
        size = [u()]
    elif shape == "cube":
        size = [u(0.6, 1.0)] * 3
    elif shape == "cuboid":
        size = [u(0.4, 1.4), u(0.4, 1.4), u(0.4, 1.4)]
    elif shape == "cylinder":
        size = [u(0.5, 0.9), u(0.8, 1.6)]
    elif shape == "capsule":
        size = [u(0.4, 0.8), u(0.6, 1.4)]
    else:
        size = [u(0.6, 1.4), u(0.6, 1.4), u(0.6, 1.4)]
    return {"shape": shape, "pos": [float(v) for v in pos], "size": size,
            "yaw": float(rng.uniform(-np.pi, np.pi))}


def sample_waypoints(rng, count, bounds, min_dist, max_tries=5000):
    lo, hi = np.full(3, 0.25), bounds - 0.25
    pts = []
    for _ in range(max_tries):
        p = rng.uniform(lo, hi)
        if all(np.linalg.norm(p - q) >= min_dist for q in pts):
            pts.append(p)
            if len(pts) == count:
                return np.array(pts)
    return None


def place_obstacles(rng, pts, total, bounds, clearance, max_size):
    obstacles = []

    def keeps_waypoints_free(obs):
        return signed_distance(pts, obs).min() >= clearance

    # 1) Make sure every consecutive pair is blocked.
    for a, b in zip(pts[:-1], pts[1:]):
        if is_blocked(a, b, obstacles):
            continue
        length = np.linalg.norm(b - a)
        for _ in range(300):
            centre = a + rng.uniform(0.35, 0.65) * (b - a)
            scale = rng.uniform(0.5, 1.0) * min(max_size, 0.2 * length)
            obs = random_obstacle(rng, centre, scale)
            if keeps_waypoints_free(obs) and is_blocked(a, b, [obs]):
                obstacles.append(obs)
                break
        else:
            return None

    if len(obstacles) > total:
        return None

    # 2) Fill the remaining obstacle budget with random clutter.
    for _ in range(total * 200):
        if len(obstacles) == total:
            return obstacles
        obs = random_obstacle(rng, rng.uniform(0, bounds),
                              rng.uniform(0.4, 1.0) * max_size)
        if keeps_waypoints_free(obs):
            obstacles.append(obs)
    return obstacles if len(obstacles) == total else None


# ---------------------------------------------------------------- A* check
MOVES = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
         if (i, j, k) != (0, 0, 0)]


def build_free_grid(obstacles, bounds, res, inflate):
    axes = [np.arange(res / 2, b, res) for b in bounds]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    free = min_distance(grid.reshape(-1, 3), obstacles) >= inflate
    return free.reshape(grid.shape[:3])


def astar(free, a, b, res):
    """Collision-free path between two world points, or None."""
    def nearest(p):
        return tuple(int(v) for v in
                     np.clip(np.round(p / res - 0.5), 0, np.array(free.shape) - 1))

    start, goal = nearest(a), nearest(b)
    if not (free[start] and free[goal]):
        return None
    h = lambda n: res * sum((x - y) ** 2 for x, y in zip(n, goal)) ** 0.5
    queue = [(h(start), 0.0, start)]
    cost, parent = {start: 0.0}, {}
    while queue:
        _, g, node = heapq.heappop(queue)
        if node == goal:
            cells = [node]
            while node in parent:
                node = parent[node]
                cells.append(node)
            mid = [((np.array(c) + 0.5) * res).tolist() for c in reversed(cells)]
            return [a.tolist()] + mid + [b.tolist()]
        if g > cost[node]:
            continue
        for m in MOVES:
            nxt = (node[0] + m[0], node[1] + m[1], node[2] + m[2])
            if any(v < 0 or v >= s for v, s in zip(nxt, free.shape)) or not free[nxt]:
                continue
            ng = g + res * (m[0] ** 2 + m[1] ** 2 + m[2] ** 2) ** 0.5
            if ng < cost.get(nxt, np.inf):
                cost[nxt], parent[nxt] = ng, node
                heapq.heappush(queue, (ng + h(nxt), ng, nxt))
    return None


# ---------------------------------------------------------------- main logic
def generate_map(seed, args):
    rng = np.random.default_rng(seed)
    bounds = np.array(args.size, dtype=float)
    res = 0.1
    clearance = args.robot_radius + res   # free space around every waypoint

    for _ in range(100):
        # start + intermediate waypoints + goal
        pts = sample_waypoints(rng, args.waypoints + 2, bounds, args.min_dist)
        if pts is None:
            continue
        obstacles = place_obstacles(rng, pts, args.obstacles, bounds,
                                    clearance, args.max_obstacle_size)
        if obstacles is None:
            continue
        free = build_free_grid(obstacles, bounds, res, args.robot_radius + res / 2)
        # Solvability check only: reject maps where a waypoint is walled off.
        # The route itself is discarded and never saved.
        if all(astar(free, a, b, res) is not None for a, b in zip(pts[:-1], pts[1:])):
            return {
                "start": pts[0].tolist(),
                "waypoints": pts[1:-1].tolist(),
                "goal": pts[-1].tolist(),
                "obstacles": obstacles,
            }
    raise RuntimeError(f"Seed {seed}: no valid map. Increase --size, or reduce "
                       "--waypoints, --obstacles or --max-obstacle-size.")


def main():
    ap = argparse.ArgumentParser(description="Generate seeded 3D obstacle maps.")
    ap.add_argument("--start-seed", type=int, required=True)
    ap.add_argument("--num-scenarios", type=int, required=True)
    ap.add_argument("--waypoints", type=int, default=3,
                    help="intermediate waypoints (start and goal are extra)")
    ap.add_argument("--obstacles", type=int, default=20)
    ap.add_argument("--size", type=float, nargs=3, default=[5.0, 5.0, 3.0],
                    metavar=("X", "Y", "Z"), help="workspace size in metres")
    ap.add_argument("--min-dist", type=float, default=0.5,
                    help="minimum distance between any two waypoints (>= 0.5)")
    ap.add_argument("--robot-radius", type=float, default=0.08)
    ap.add_argument("--max-obstacle-size", type=float, default=0.3,
                    help="typical maximum obstacle half size in metres")
    ap.add_argument("--out-dir", default="maps")
    args = ap.parse_args()

    if args.start_seed < 0 or args.num_scenarios < 1 or args.waypoints < 0:
        ap.error("seed and waypoints must be >= 0, num-scenarios >= 1")
    if args.obstacles < args.waypoints + 1:
        ap.error(f"--obstacles must be at least waypoints + 1 = {args.waypoints + 1}")
    if args.min_dist < 0.5:
        ap.error("--min-dist must be at least 0.5")
    if args.min_dist < 2 * (args.robot_radius + 0.1) + 0.05:
        ap.error("--robot-radius is too large for this --min-dist")
    if min(args.size) < 1.0 or args.max_obstacle_size <= 0:
        ap.error("each --size must be >= 1.0 and --max-obstacle-size > 0")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for seed in range(args.start_seed, args.start_seed + args.num_scenarios):
        try:
            data = generate_map(seed, args)
        except RuntimeError as err:
            print(err)
            continue
        file = out / f"map_seed_{seed}.json"
        file.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Saved {file}")


if __name__ == "__main__":
    main()
