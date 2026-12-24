"""Show the expert paths and fly a cuboid UAV along them.

    python view_paths.py maps/map_seed_0.json paths/map_seed_0_paths.json
    python view_paths.py <map> <paths> --path 3       # fly only path number 3
    python view_paths.py <map> <paths> --segment 1    # show only segment 1
"""
import argparse
import colorsys
import json
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from view_map import build_xml, extent, fmt


def quat_from_direction(d):
    """Quaternion (w,x,y,z) turning the body x-axis along d, with zero roll."""
    yaw = math.atan2(d[1], d[0])
    tilt = -math.atan2(d[2], math.hypot(d[0], d[1]))
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(tilt / 2), math.sin(tilt / 2)
    return [cy * cp, -sy * sp, cy * sp, sy * cp]


def main():
    ap = argparse.ArgumentParser(description="View expert paths in MuJoCo.")
    ap.add_argument("map_file")
    ap.add_argument("paths_file")
    ap.add_argument("--path", type=int, help="path index (default: cycle through all)")
    ap.add_argument("--segment", type=int, help="segment index (default: all)")
    ap.add_argument("--speed", type=float, default=0.8, help="UAV speed in m/s")
    args = ap.parse_args()

    data = json.loads(Path(args.map_file).read_text(encoding="utf-8"))
    segments = json.loads(Path(args.paths_file).read_text(encoding="utf-8"))["segments"]
    if args.segment is not None:
        if not 0 <= args.segment < len(segments):
            ap.error(f"--segment must be 0..{len(segments) - 1}")
        segments = [segments[args.segment]]
    if any(not s["paths"] for s in segments):
        ap.error("a segment has no paths; regenerate them")
    count = max(len(s["paths"]) for s in segments)
    if args.path is not None and not 0 <= args.path < count:
        ap.error(f"--path must be 0..{count - 1}")
    chosen = range(count) if args.path is None else [args.path]

    geoms = []
    for seg in segments:
        for i in chosen:
            if i >= len(seg["paths"]):
                continue
            rgb = colorsys.hsv_to_rgb(i / count, 0.9, 0.85)
            p = seg["paths"][i]["points"]
            geoms += [f'<geom type="capsule" fromto="{fmt(a)} {fmt(b)}" size="0.008" '
                      f'rgba="{fmt(rgb)} 1" contype="0" conaffinity="0"/>'
                      for a, b in zip(p, p[1:])]
    uav = ('<body name="uav" mocap="true">'
           '<geom type="box" size="0.075 0.05 0.02" rgba="0.1 0.1 0.1 1"/>'
           '<geom type="box" pos="0.085 0 0" size="0.012 0.02 0.012" rgba="1 0 0 1"/>'
           '</body>')
    xml = build_xml(data).replace("</worldbody>", "\n".join(geoms) + uav + "</worldbody>")
    model = mujoco.MjModel.from_xml_string(xml)
    sim = mujoco.MjData(model)

    # one flight = the same path index through every shown segment
    flights = []
    for i in chosen:
        pts = np.concatenate([np.array(s["paths"][i % len(s["paths"])]["points"])
                              for s in segments])
        step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        keep = np.r_[True, step > 1e-9]                 # drop duplicated joints
        pts = pts[keep]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        flights.append((i, pts, s))

    with mujoco.viewer.launch_passive(model, sim) as viewer:
        with viewer.lock():
            bx, by, bz = extent(data)
            viewer.opt.label = mujoco.mjtLabel.mjLABEL_SITE
            viewer.cam.lookat[:] = [bx / 2, by / 2, bz / 3]
            viewer.cam.distance = 1.6 * max(bx, by, bz)
            viewer.cam.azimuth, viewer.cam.elevation = 135, -35
        n = 0
        while viewer.is_running():
            index, pts, s = flights[n % len(flights)]
            print(f"Flying path {index}")
            start = time.time()
            while viewer.is_running():
                d = (time.time() - start) * args.speed
                if d >= s[-1]:
                    break
                k = min(np.searchsorted(s, d, side="right") - 1, len(pts) - 2)
                f = (d - s[k]) / (s[k + 1] - s[k])
                direction = pts[k + 1] - pts[k]
                with viewer.lock():
                    sim.mocap_pos[0] = pts[k] + f * direction
                    sim.mocap_quat[0] = quat_from_direction(direction)
                    mujoco.mj_forward(model, sim)
                viewer.sync()
                time.sleep(0.02)
            n += 1


if __name__ == "__main__":
    main()
