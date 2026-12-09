#!/usr/bin/env python3
"""Run the trained wheel-leg policy on Windows/Linux CPU with a MuJoCo GUI.

No MUSA, no Warp, no PyTorch: just `mujoco` + `onnxruntime`.
The observation vector, hand-tuned balance prior and action scaling mirror
`wheelleg_rl/env.py` from the training repo.

Examples
--------
    python play_cpu.py --vx 0.2
    python play_cpu.py --vx 0.0 --yaw 0.1 --height 0.20
    python play_cpu.py --headless --steps 500
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def projected_gravity(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            -2.0 * (x * z - w * y),
            -2.0 * (y * z + w * x),
            -(1.0 - 2.0 * (x * x + y * y)),
        ]
    )


def body_linvel(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return quat_to_mat(q).T @ v


def observe(qpos, qvel, prev_action, cmd) -> np.ndarray:
    quat = qpos[3:7]
    grav = projected_gravity(quat)                       # 3
    angvel = qvel[3:6] * 0.25                            # 3
    linvel = body_linvel(quat, qvel[0:3])                # 3
    joint_pos = qpos[[7, 8, 10, 11]]                     # 4
    joint_vel = np.clip(qvel[6:12] * 0.05, -10.0, 10.0)  # 6
    height = qpos[2:3]                                   # 1
    return np.concatenate(
        [grav, angvel, linvel, joint_pos, joint_vel, prev_action, cmd, height]
    ).astype(np.float32)


def base_action(qpos, qvel, cmd) -> np.ndarray:
    quat = qpos[3:7]
    R = quat_to_mat(quat)
    pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    roll = np.arctan2(R[2, 1], R[2, 2])
    omega = qvel[3:6]  # MuJoCo free joint angular velocity is body-frame
    vx = body_linvel(quat, qvel[0:3])[0]
    h = qpos[2]
    vz = qvel[2]

    tw = 50.0 * pitch + 5.0 * omega[1] - 2.0 * (vx - cmd[0])
    yaw_err = omega[2] - cmd[1]
    tw_l = tw - 3.0 * yaw_err
    tw_r = tw + 3.0 * yaw_err

    tb_l = -50.0 * qpos[7] - 2.0 * qvel[6]
    tb_r = -50.0 * qpos[10] - 2.0 * qvel[9]

    f = 98.0 + 800.0 * (cmd[2] - h) - 25.0 * vz
    roll_comp = np.clip(60.0 * roll + 3.0 * omega[0], -30.0, 30.0)
    f_l = f - roll_comp
    f_r = f + roll_comp
    return np.array([tw_l, tb_l, f_l, tw_r, tb_r, f_r], dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="wheelbipe_render.xml")
    ap.add_argument("--onnx", default="policy.onnx")
    ap.add_argument("--vx", type=float, default=0.2)
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--height", type=float, default=0.20)
    ap.add_argument("--steps", type=int, default=0, help="0 = run until window closed")
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--no-realtime", action="store_true")
    args = ap.parse_args()

    import mujoco
    import onnxruntime as ort

    here = os.path.dirname(os.path.abspath(__file__))
    model_path = args.model if os.path.isabs(args.model) else os.path.join(here, args.model)
    onnx_path = args.onnx if os.path.isabs(args.onnx) else os.path.join(here, args.onnx)

    m = mujoco.MjModel.from_xml_path(model_path)
    m.opt.timestep = args.dt
    d = mujoco.MjData(m)
    if m.nkey > 0:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    else:
        mujoco.mj_resetData(m, d)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    obs_name = sess.get_inputs()[0].name

    cmd = np.array([args.vx, args.yaw, args.height], dtype=np.float32)
    prev_action = np.zeros(6, dtype=np.float32)
    lo = np.array([-7.0, -20.0, -200.0, -7.0, -20.0, -200.0], dtype=np.float32)
    hi = np.array([7.0, 20.0, 300.0, 7.0, 20.0, 300.0], dtype=np.float32)
    res_scale = np.array([7.0, 15.0, 100.0, 7.0, 15.0, 100.0], dtype=np.float32)

    handle = None
    if not args.headless:
        import mujoco.viewer

        handle = mujoco.viewer.launch_passive(m, d)
        handle.cam.lookat[:] = [0.0, 0.0, 0.2]
        handle.cam.distance = 1.6
        handle.cam.azimuth = 120.0
        handle.cam.elevation = -15.0

    print(f"model={model_path}")
    print(f"onnx ={onnx_path}")
    print(f"cmd  = vx={args.vx:.2f} yaw={args.yaw:.2f} height={args.height:.3f}")
    print("close the window to stop" if handle is not None else "headless mode")

    t0 = time.time()
    step = 0
    try:
        while True:
            if handle is not None and not handle.is_running():
                break
            if args.steps and step >= args.steps:
                break

            obs = observe(d.qpos, d.qvel, prev_action, cmd)
            mean = sess.run(None, {obs_name: obs[None, :]})[0][0]
            action = np.clip(mean, -1.0, 1.0).astype(np.float32)
            prev_action = action.copy()

            d.ctrl[:] = np.clip(base_action(d.qpos, d.qvel, cmd) + res_scale * action, lo, hi)
            for _ in range(args.frame_skip):
                mujoco.mj_step(m, d)

            if handle is not None:
                handle.sync()
            if step % 50 == 0:
                print(
                    f"t={step:5d} h={d.qpos[2]:.3f} vx={d.qvel[0]:+.2f} "
                    f"pitch={np.arcsin(np.clip(-quat_to_mat(d.qpos[3:7])[2, 0], -1, 1)):+.2f}",
                    flush=True,
                )
            step += 1

            if not args.no_realtime:
                dt = step * args.dt * args.frame_skip - (time.time() - t0)
                if dt > 0:
                    time.sleep(dt)
    except KeyboardInterrupt:
        pass
    finally:
        if handle is not None:
            handle.close()
    print(f"stopped after {step} control steps")


if __name__ == "__main__":
    main()
