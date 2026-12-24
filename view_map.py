"""Show a generated map in the MuJoCo viewer.

Examples:
    python view_map.py maps/map_seed_0.json
    python view_map.py --seed 0
"""
import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer

COLORS = {
    "sphere": "0.90 0.35 0.30 0.75", "cube": "0.25 0.55 0.90 0.75",
    "cuboid": "0.55 0.40 0.80 0.75", "cylinder": "0.95 0.65 0.20 0.75",
    "capsule": "0.20 0.70 0.65 0.75", "ellipsoid": "0.85 0.45 0.65 0.75",
}


def fmt(values):
    return " ".join(f"{v:.5f}" for v in values)


def extent(data):
    """Scene size, derived from the saved points and obstacle centres."""
    pts = [data["start"], *data["waypoints"], data["goal"],
           *[o["pos"] for o in data["obstacles"]]]
    return [max(p[i] for p in pts) + 0.3 for i in range(3)]


def build_xml(data, name="map"):
    bx, by, bz = extent(data)
    body = [f'<geom name="floor" type="plane" pos="{bx/2} {by/2} 0" '
            f'size="{bx/2} {by/2} 0.1" rgba="0.82 0.82 0.82 1"/>']

    for i, o in enumerate(data["obstacles"]):
        kind = "box" if o["shape"] in ("cube", "cuboid") else o["shape"]
        half = o["yaw"] / 2
        body.append(
            f'<geom name="obs{i}_{o["shape"]}" type="{kind}" pos="{fmt(o["pos"])}" '
            f'size="{fmt(o["size"])}" quat="{math.cos(half):.6f} 0 0 {math.sin(half):.6f}" '
            f'rgba="{COLORS[o["shape"]]}"/>')

    pts = [data["start"], *data["waypoints"], data["goal"]]
    names = ["START", *[f"WP{i+1}" for i in range(len(data["waypoints"]))], "GOAL"]
    for i, (name, p) in enumerate(zip(names, pts)):
        rgba = ("0 0.8 0 1" if i == 0 else
                "1 0 0 1" if i == len(pts) - 1 else "1 0.9 0 1")
        body.append(f'<site name="{name}" pos="{fmt(p)}" size="0.08" rgba="{rgba}"/>')

    return f"""<mujoco model="{name}">
  <visual><headlight ambient="0.4 0.4 0.4" diffuse="0.6 0.6 0.6"/></visual>
  <worldbody>
    <light pos="{bx/2} {by/2} {bz+3}" dir="0 0 -1"/>
    {chr(10).join(body)}
  </worldbody>
</mujoco>"""


def main():
    ap = argparse.ArgumentParser(description="View a generated map in MuJoCo.")
    ap.add_argument("file", nargs="?", help="path to a map JSON file")
    ap.add_argument("--seed", type=int, help="load <maps-dir>/map_seed_<seed>.json")
    ap.add_argument("--maps-dir", default="maps")
    args = ap.parse_args()

    if (args.file is None) == (args.seed is None):
        ap.error("give either a JSON file or --seed")
    path = Path(args.file or Path(args.maps_dir) / f"map_seed_{args.seed}.json")
    if not path.is_file():
        ap.error(f"file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_xml_string(
        build_xml(data, path.stem))
    sim = mujoco.MjData(model)
    mujoco.mj_forward(model, sim)

    with mujoco.viewer.launch_passive(model, sim) as viewer:
        with viewer.lock():
            viewer.opt.label = mujoco.mjtLabel.mjLABEL_SITE
            bx, by, bz = extent(data)
            viewer.cam.lookat[:] = [bx / 2, by / 2, bz / 3]
            viewer.cam.distance = 1.6 * max(bx, by, bz)
            viewer.cam.azimuth, viewer.cam.elevation = 135, -35
        viewer.sync()
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
