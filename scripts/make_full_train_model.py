#!/usr/bin/env python3
"""Derive a physics-only full-fidelity MJCF from wheelbipeV14_2.xml.

Keeps all 37 bodies, the six <connect> closed-chain constraints and the eight
actuators.  Visual mesh geoms are stripped (MJWarp does not need them); a base
collision box is added and the two wheel cylinders become the only robot
collision geoms.  Robot geoms use contype=2/conaffinity=0 so they collide with
the floor (conaffinity=3) but not with each other, matching the reference
"enabled_self_collisions=False" setting.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "assets" / "wheelbipe" / "wheelbipeV14_2.xml"
DST = ROOT / "assets" / "wheelbipe" / "wheelbipe_full_train.xml"

BASE_COLLISION = (
    '      <geom name="base_collision" type="box" size="0.25 0.27 0.085" '
    'pos="0.0075 0 -0.04" contype="2" conaffinity="0" '
    'friction="0.001 0.0001 0.00001" condim="3" rgba="0.2 0.8 0.25 0.10"/>\n'
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--dst", type=Path, default=DST)
    ap.add_argument("--timestep", type=float, default=0.005)
    ap.add_argument("--iterations", type=int, default=20)
    args = ap.parse_args()

    txt = args.src.read_text()

    # visual-only mesh geoms
    txt = "\n".join(l for l in txt.splitlines() if '<geom type="mesh"' not in l)
    # visual / asset / sensor blocks
    txt = re.sub(r"\s*<visual>.*?</visual>", "", txt, flags=re.S)
    txt = re.sub(r"\s*<asset>.*?</asset>", "", txt, flags=re.S)
    txt = re.sub(r"\s*<sensor>.*?</sensor>", "", txt, flags=re.S)
    txt = txt.replace(' material="floor_mat"', "")

    # floor: collide with everything (robot geoms have contype=2)
    txt = txt.replace(
        '<geom name="floor" type="plane" size="6 6 0.1" pos="0 0 0"',
        '<geom name="floor" type="plane" size="6 6 0.1" pos="0 0 0" conaffinity="3"',
    )

    # wheels: robot collision group
    txt = txt.replace(
        '<geom type="cylinder" size="0.06 0.022"',
        '<geom type="cylinder" size="0.06 0.022" contype="2" conaffinity="0"',
    )

    # base collision box (same proxy as the simplified model)
    txt = txt.replace(
        '<freejoint name="root"/>\n',
        '<freejoint name="root"/>\n' + BASE_COLLISION,
    )

    txt = txt.replace('timestep="0.002"', f'timestep="{args.timestep}"')
    txt = txt.replace('iterations="60"', f'iterations="{args.iterations}"')

    args.dst.write_text(txt)
    print(f"wrote {args.dst} ({len(txt)} bytes)")


if __name__ == "__main__":
    main()
