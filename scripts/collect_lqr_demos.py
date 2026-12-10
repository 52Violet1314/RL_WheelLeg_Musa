#!/usr/bin/env python3
"""Collect LQR teacher demonstrations on the simplified wheel-leg model.

Teacher:  teacher/sim_lqr.py  (VMC + LQR, wheelbipe_lqr.xml)
Student:  29-dim obs / 6-dim action used by WheelbipeEnv

The leg action label is the *total* leg force: teacher motor force + gas spring
force, so the student (whose model has no gas spring) receives the same total
support force.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "teacher"))

from sim_lqr import WheelLegLQR, theta_trim  # noqa: E402


def quat_to_mat(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def projected_gravity(q):
    w, x, y, z = q
    return np.array(
        [-2.0 * (x * z - w * y), -2.0 * (y * z + w * x), -(1.0 - 2.0 * (x * x + y * y))]
    )


def make_obs(qpos, qvel, prev_action, cmd, leg_err=None):
    quat = qpos[3:7]
    R = quat_to_mat(quat)
    grav = projected_gravity(quat)
    angvel = qvel[3:6] * 0.25
    linvel = R.T @ qvel[0:3]
    joint_pos = qpos[[7, 8, 10, 11]]
    joint_vel = np.clip(qvel[6:12] * 0.05, -10.0, 10.0)
    height = qpos[2:3]
    blocks = [grav, angvel, linvel, joint_pos, joint_vel, prev_action, cmd, height]
    if leg_err is not None:
        blocks.append(leg_err)
    return np.concatenate(blocks).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "bc_lqr" / "demos.npz"))
    ap.add_argument("--model", default=str(ROOT / "assets" / "wheelbipe" / "wheelbipe_lqr.xml"))
    ap.add_argument("--commands", type=float, nargs="+", default=[0.0, 0.2, 0.4])
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--every", type=int, default=20, help="teacher 1ms steps per control sample")
    ap.add_argument("--stateless", action="store_true", help="disable position/PID integrators and speed ramp")
    ap.add_argument("--leg-obs", action="store_true", help="append 2-dim virtual leg-angle error")
    args = ap.parse_args()

    obs_all, act_all, cmd_all, ep_all = [], [], [], []
    ep = 0
    for cmd_vx in args.commands:
        for k in range(args.episodes):
            sim = WheelLegLQR(model_path=args.model, target_speed=cmd_vx, target_yaw=0.0)
            if args.stateless:
                sim.speed_ramp = 0.0
                sim.anti_crash_enable = False
                sim.yaw_pid_enable = False
                sim.target_speed = cmd_vx
            sim.reset()
            prev = np.zeros(6, dtype=np.float32)
            cmd = np.array([cmd_vx, 0.0, 0.18483], dtype=np.float32)
            trim = theta_trim(sim.leg_length)
            n = int(args.seconds / (0.001 * args.every))
            for t in range(n):
                qpos = sim.d.qpos.copy()
                qvel = sim.d.qvel.copy()
                leg_err = None
                if args.leg_obs:
                    meas = sim.measure()
                    leg_err = np.array(
                        [meas["leg"]["left"][1] - trim, meas["leg"]["right"][1] - trim],
                        dtype=np.float32,
                    )
                obs = make_obs(qpos, qvel, prev, cmd, leg_err)
                sim.step()  # first 1 ms of this 20 ms control interval
                ctrl = sim.d.ctrl.copy()
                gas_l = sim.last_gas_force["left"]
                gas_r = sim.last_gas_force["right"]
                raw = np.array(
                    [
                        ctrl[sim.a_wheel["left"]],
                        ctrl[sim.a_hip["left"]],
                        ctrl[sim.a_leg["left"]] + gas_l,
                        ctrl[sim.a_wheel["right"]],
                        ctrl[sim.a_hip["right"]],
                        ctrl[sim.a_leg["right"]] + gas_r,
                    ],
                    dtype=np.float32,
                )
                act = np.array(
                    [
                        raw[0] / 7.0,
                        raw[1] / 20.0,
                        (raw[2] - 98.0) / 150.0,
                        raw[3] / 7.0,
                        raw[4] / 20.0,
                        (raw[5] - 98.0) / 150.0,
                    ],
                    dtype=np.float32,
                )
                act = np.clip(act, -1.0, 1.0)
                obs_all.append(obs)
                act_all.append(act)
                cmd_all.append(cmd)
                ep_all.append(ep)
                prev = act
                if args.stateless:
                    sim.s = 0.0
                    sim.s_int = 0.0
                    sim.position_tracking = False
                    sim.pid_l.reset()
                    sim.pid_r.reset()
                for _ in range(args.every - 1):
                    sim.step()
                if not np.isfinite(sim.d.qpos).all() or sim.d.qpos[2] < 0.1:
                    break
            ep += 1
            print(f"cmd={cmd_vx:.2f} episode={k} samples={len(obs_all)}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        obs=np.asarray(obs_all, dtype=np.float32),
        act=np.asarray(act_all, dtype=np.float32),
        cmd=np.asarray(cmd_all, dtype=np.float32),
        episode=np.asarray(ep_all, dtype=np.int32),
        leg_trim=np.asarray([trim, trim], dtype=np.float32),
    )
    print(f"saved {out}: obs={len(obs_all)} episodes={ep}")


if __name__ == "__main__":
    main()
