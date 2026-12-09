#!/usr/bin/env python3
"""Derive a physics-only MJCF training model from wheelbipe_lqr.xml.

The original model references 37 STL visual meshes.  For large-scale RL we only
need collision primitives (floor / box / spheres / wheel cylinders), so all
visual mesh geoms and the <asset> block are stripped.  This keeps the model
portable and cheap to compile on MJWarp.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "assets" / "wheelbipe" / "wheelbipe_lqr.xml"
DEFAULT_DST = ROOT / "assets" / "wheelbipe" / "wheelbipe_train.xml"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--dst", type=Path, default=DEFAULT_DST)
    ap.add_argument("--timestep", type=float, default=0.002)
    ap.add_argument("--iterations", type=int, default=20)
    args = ap.parse_args()

    txt = args.src.read_text()

    # drop visual mesh geoms
    txt = "\n".join(l for l in txt.splitlines() if '<geom type="mesh"' not in l)
    # drop <asset> (textures / materials / meshes) and <visual>
    txt = re.sub(r"\s*<visual>.*?</visual>", "", txt, flags=re.S)
    txt = re.sub(r"\s*<asset>.*?</asset>", "", txt, flags=re.S)
    # material attributes now point at removed assets
    txt = txt.replace(' material="floor_mat"', "").replace(' material="step_mat"', "")
    # MJWarp computes sensors only on demand; drop the unused four
    txt = re.sub(r"\s*<sensor>.*?</sensor>", "", txt, flags=re.S)

    txt = txt.replace('timestep="0.001"', f'timestep="{args.timestep}"')
    txt = txt.replace('iterations="80"', f'iterations="{args.iterations}"')

    keyframe = (
        '  <keyframe>\n'
        '    <key name="home" qpos="0 0 0.18483 1 0 0 0 0 0 0 0 0 0"/>\n'
        '  </keyframe>\n'
    )
    txt = re.sub(r"\s*<keyframe>.*?</keyframe>", "", txt, flags=re.S)
    txt = txt.replace("</mujoco>", keyframe + "</mujoco>")

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    args.dst.write_text(txt)
    print(f"wrote {args.dst} ({len(txt)} bytes)")


if __name__ == "__main__":
    main()
