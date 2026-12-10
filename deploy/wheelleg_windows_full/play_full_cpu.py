#!/usr/bin/env python3
"""Full-fidelity 37-body / five-bar policy player for Windows/Linux CPU.

Physics: wheelbipe_full_train.xml (real five-bar STL collision meshes).
Display: wheelbipeV14_2.xml (full 37-link visual meshes).
Policy: 28 -> 6 ONNX actor, 4 leg position targets + 2 wheel velocity targets,
same observation vector and PD torques as wheelleg_rl/full_env.py.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-xml", default="wheelbipe_full_train.xml")
    ap.add_argument("--render-xml", default="wheelbipeV14_2.xml")
    ap.add_argument("--onnx", default="policy.onnx")
    ap.add_argument("--vx", type=float, default=0.3)
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--height", type=float, default=0.20)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--no-realtime", action="store_true")
    args = ap.parse_args()

    import mujoco
    import onnxruntime as ort

    here = os.path.dirname(os.path.abspath(__file__))
    p = lambda f: f if os.path.isabs(f) else os.path.join(here, f)  # noqa: E731
    sim = mujoco.MjModel.from_xml_path(p(args.sim_xml))
    sim.opt.timestep = args.dt
    sd = mujoco.MjData(sim)
    mujoco.mj_resetData(sim, sd)

    render = mujoco.MjModel.from_xml_path(p(args.render_xml))
    rd = mujoco.MjData(render)
    rd.qpos[:] = sd.qpos
    mujoco.mj_forward(render, rd)

    sess = ort.InferenceSession(p(args.onnx), providers=["CPUExecutionProvider"])
    obs_name = sess.get_inputs()[0].name

    jid = lambda n: mujoco.mj_name2id(sim, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
    aid = lambda n: mujoco.mj_name2id(sim, mujoco.mjtObj.mjOBJ_ACTUATOR, n)  # noqa: E731
    leg_names = ["left_rear1_joint", "right_rear1_joint", "left_front1_joint", "right_front1_joint"]
    wheel_names = ["left_wheel_joint", "right_wheel_joint"]
    leg_q = [sim.jnt_qposadr[jid(n)] for n in leg_names]
    leg_d = [sim.jnt_dofadr[jid(n)] for n in leg_names]
    wheel_q = [sim.jnt_qposadr[jid(n)] for n in wheel_names]
    wheel_d = [sim.jnt_dofadr[jid(n)] for n in wheel_names]
    leg_a = ["L_rear1", "R_rear1", "L_front1", "R_front1"]
    wheel_a = ["L_wheel", "R_wheel"]
    gy_d = sim.jnt_dofadr[jid("gimbal_yaw_joint")]
    gp_q = sim.jnt_qposadr[jid("gimbal_pitch_joint")]
    gp_d = sim.jnt_dofadr[jid("gimbal_pitch_joint")]

    cmd = np.array([args.vx, 0.0, args.yaw], dtype=np.float32)
    prev = np.zeros(6, dtype=np.float32)

    def obs():
        q, v = sd.qpos, sd.qvel
        quat = q[3:7]
        grav = projected_gravity(quat)
        angvel = v[3:6]
        jp = q[leg_q + wheel_q]
        jv = v[leg_d + wheel_d] * 0.1
        h = np.array([args.height * 5.0], dtype=np.float32)
        return np.concatenate([cmd, h, angvel, grav, jp, jv[:4], jv[4:], prev]).astype(np.float32)

    viewer = None
    if not args.headless:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(render, rd)
        viewer.cam.lookat[:] = [0.0, 0.0, 0.2]
        viewer.cam.distance = 1.8
        viewer.cam.azimuth = 120.0
        viewer.cam.elevation = -12.0

    t0 = time.time()
    step = 0
    try:
        while True:
            if viewer is not None and not viewer.is_running():
                break
            if args.steps and step >= args.steps:
                break

            a = np.clip(sess.run(None, {obs_name: obs()[None, :]})[0][0], -10.0, 10.0).astype(np.float32)
            prev[:] = a

            leg_target = 0.5 * a[:4]
            tau_leg = np.clip(60.0 * (leg_target - sd.qpos[leg_q]) - 2.0 * sd.qvel[leg_d], -15.0, 15.0)
            for i, name in enumerate(leg_a):
                sd.ctrl[aid(name)] = tau_leg[i]
            wt = np.clip(10.0 * a[4:6] + 50.0 * args.vx, -100.0, 100.0)
            tau_w = np.clip(0.2 * (wt - sd.qvel[wheel_d]), -5.6, 5.6)
            for i, name in enumerate(wheel_a):
                sd.ctrl[aid(name)] = tau_w[i]
            sd.ctrl[aid("gimbal_yaw")] = np.clip(-0.5 * sd.qvel[gy_d], -2.0, 2.0)
            sd.ctrl[aid("gimbal_pitch")] = np.clip(
                20.0 * (0.0 - sd.qpos[gp_q]) - 0.5 * sd.qvel[gp_d], -10.0, 10.0
            )

            for _ in range(args.frame_skip):
                mujoco.mj_step(sim, sd)

            if viewer is not None:
                rd.qpos[:] = sd.qpos
                mujoco.mj_forward(render, rd)
                viewer.cam.lookat[:] = sd.qpos[:3]
                viewer.sync()
            if step % 50 == 0:
                vx = quat_to_mat(sd.qpos[3:7])[:, 0] @ sd.qvel[:3]
                print(f"t={step:5d} h={sd.qpos[2]:.3f} vx={vx:+.2f}", flush=True)
            step += 1
            if not args.no_realtime:
                dt = step * args.dt * args.frame_skip - (time.time() - t0)
                if dt > 0:
                    time.sleep(dt)
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()
    print(f"stopped after {step} control steps")


if __name__ == "__main__":
    main()
