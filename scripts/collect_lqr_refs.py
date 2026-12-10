#!/usr/bin/env python3
"""Collect steady-state references from the MuJoCo LQR teacher.

Stage C does NOT clone actions.  For each command we average the last 2 s of a
5 s LQR run and store: vx, base height, virtual leg angles, pitch, roll.
The full-fidelity MJWarp policy tracks these references as rewards.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "teacher"))

from sim_lqr import WheelLegLQR  # noqa: E402


def quat_to_mat(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "lqr_ref" / "refs.npz"))
    ap.add_argument("--commands", type=float, nargs="+", default=[0.0, 0.2, 0.4])
    ap.add_argument("--model", default=str(ROOT / "assets" / "wheelbipe" / "wheelbipe_lqr.xml"))
    ap.add_argument("--seconds", type=float, default=5.0)
    args = ap.parse_args()

    rows = []
    for cmd in args.commands:
        sim = WheelLegLQR(model_path=args.model, target_speed=cmd, target_yaw=0.0)
        sim.reset()
        samples = []
        n = int(args.seconds / 0.001)
        for t in range(n):
            sim.step()
            if t >= n - 2000:  # last 2 s
                R = quat_to_mat(sim.d.qpos[3:7])
                vx = float(R[:, 0] @ sim.d.qvel[:3])
                meas = sim.measure()
                samples.append(
                    [
                        vx,
                        float(sim.d.qpos[2]),
                        float(meas["leg"]["left"][1]),
                        float(meas["leg"]["right"][1]),
                        float(meas["pitch"]),
                        float(meas["roll"]),
                    ]
                )
        rows.append([cmd] + list(np.mean(np.array(samples), axis=0)))
        print(f"cmd={cmd:.2f} -> vx={rows[-1][1]:+.3f} h={rows[-1][2]:.3f} "
              f"theta=({rows[-1][3]:+.3f},{rows[-1][4]:+.3f}) "
              f"pitch={rows[-1][5]:+.3f} roll={rows[-1][6]:+.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        cmd=np.array([r[0] for r in rows], dtype=np.float32),
        vx=np.array([r[1] for r in rows], dtype=np.float32),
        height=np.array([r[2] for r in rows], dtype=np.float32),
        theta_l=np.array([r[3] for r in rows], dtype=np.float32),
        theta_r=np.array([r[4] for r in rows], dtype=np.float32),
        pitch=np.array([r[5] for r in rows], dtype=np.float32),
        roll=np.array([r[6] for r in rows], dtype=np.float32),
    )
    print("saved", out)


if __name__ == "__main__":
    main()
