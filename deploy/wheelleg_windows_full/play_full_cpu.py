#!/usr/bin/env python3
"""Full-fidelity 37-body / five-bar policy player for Windows/Linux CPU.

Physics: wheelbipe_full_train.xml (real five-bar STL collision meshes).
Display: wheelbipeV14_2.xml (full 37-link visual meshes).
Policy: policy_v50.onnx -- 30 -> 6 actor (leg position targets + wheel velocity
targets), height feed-forward + PID, gas-spring torque, and a high-level
speed/yaw governor so the measured vx / yaw rate tracks the operator target.

The 30-d observation matches wheelleg_rl/full_env.py:
  cmd vx, 0, cmd yaw, height*5, angvel(3), gravity(3),
  leg+wheel joint pos(6), leg joint vel(4), wheel joint vel(2),
  prev action(6), leg angle error(2)

LQR is NOT required.  The low-level controller is the RL policy; the governor
is a ~40-line PI loop and the height loop is PID + IK feed-forward.
"""

from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np

import controller as C

quat_to_mat = C.quat_to_mat
yaw_of = C.yaw_of



def keyboard_step(target, step):
    """Optional WASD input on Windows terminals (no extra dependency)."""
    if os.name != "nt":
        return target, False
    import msvcrt

    stop = False
    while msvcrt.kbhit():
        k = msvcrt.getch()
        try:
            ch = k.decode("utf-8").lower()
        except UnicodeDecodeError:
            continue
        if ch == "w":
            target[0] = min(0.5, target[0] + 0.02)
        elif ch == "s":
            target[0] = max(0.0, target[0] - 0.02)
        elif ch == "a":
            target[1] = max(-0.6, target[1] - 0.05)
        elif ch == "d":
            target[1] = min(0.6, target[1] + 0.05)
        elif ch == " ":
            target[0] = 0.0
            target[1] = 0.0
        elif ch in ("q", "\x1b"):
            stop = True
    return target, stop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-xml", default="wheelbipe_full_train.xml")
    ap.add_argument("--render-xml", default="wheelbipeV14_2.xml")
    ap.add_argument("--onnx", default="policy_v50.onnx")
    ap.add_argument("--vx", type=float, default=0.2, help="operator speed target [m/s]")
    ap.add_argument("--yaw", type=float, default=0.0, help="operator yaw-rate target [rad/s]")
    ap.add_argument("--height", type=float, default=0.23)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--pd-hz", type=float, default=0.0, help="800 for real-robot PD rate")
    ap.add_argument("--control-hz", type=float, default=50.0)
    ap.add_argument("--pd-every-substep", action="store_true")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--no-realtime", action="store_true")
    ap.add_argument("--no-governor", action="store_true")
    ap.add_argument("--keyboard", action="store_true", help="WASD control (Windows terminal)")
    ap.add_argument("--gov-kp-v", type=float, default=1.0)
    ap.add_argument("--gov-ki-v", type=float, default=1.0)
    ap.add_argument("--gov-kp-y", type=float, default=0.3)
    ap.add_argument("--gov-ki-y", type=float, default=5.0)
    ap.add_argument("--gov-v-ff", type=float, default=1.0 / 1.45)
    ap.add_argument("--gov-yaw-ff", type=float, default=1.0)
    ap.add_argument("--gov-v-min", type=float, default=-0.1)
    ap.add_argument("--gov-v-max", type=float, default=0.5)
    ap.add_argument("--gas-torque", type=float, default=15.0)
    ap.add_argument("--wheel-ff", type=float, default=0.0, help="16.67 = vx/r wheel-speed feed-forward")
    ap.add_argument("--wheel-scale", type=float, default=1.0)
    args = ap.parse_args()
    if args.pd_hz > 0.0:
        if args.pd_hz < args.control_hz:
            raise SystemExit("--pd-hz must be >= --control-hz")
        args.dt = 1.0 / args.pd_hz
        args.frame_skip = max(1, int(round(args.pd_hz / args.control_hz)))
        args.pd_every_substep = True

    import mujoco
    import onnxruntime as ort

    here = os.path.dirname(os.path.abspath(__file__))
    p = lambda f: f if os.path.isabs(f) else os.path.join(here, f)  # noqa: E731
    sim = mujoco.MjModel.from_xml_path(p(args.sim_xml))
    sim.opt.timestep = args.dt
    sd = mujoco.MjData(sim)
    mujoco.mj_resetData(sim, sd)
    mujoco.mj_forward(sim, sd)

    render = mujoco.MjModel.from_xml_path(p(args.render_xml))
    rd = mujoco.MjData(render)
    rd.qpos[:] = sd.qpos
    mujoco.mj_forward(render, rd)

    sess = ort.InferenceSession(p(args.onnx), providers=["CPUExecutionProvider"])
    obs_name = sess.get_inputs()[0].name

    jid = lambda n: mujoco.mj_name2id(sim, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
    bid = lambda n: mujoco.mj_name2id(sim, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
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
    base_id = bid("base_link")
    lw_id = bid("left_wheel_link")
    rw_id = bid("right_wheel_link")
    rear2_d = [sim.jnt_dofadr[jid("left_rear2_joint")], sim.jnt_dofadr[jid("right_rear2_joint")]]

    def leg_ang():
        return C.leg_angle(
            sd.qpos[3:7],
            sd.xpos[base_id],
            [sd.xpos[lw_id], sd.xpos[rw_id]],
        )

    trim = leg_ang()

    target = [float(args.vx), float(args.yaw)]
    h_cmd = float(args.height)
    control_dt = args.dt * args.frame_skip
    gov = C.SpeedYawGovernor(
        kp_v=args.gov_kp_v, ki_v=args.gov_ki_v, kp_y=args.gov_kp_y, ki_y=args.gov_ki_y,
        v_ff=args.gov_v_ff, yaw_ff=args.gov_yaw_ff, dt=control_dt,
        v_min=args.gov_v_min, v_max=args.gov_v_max, yaw_max=0.9,
    )
    height_ctrl = C.HeightController()
    prev = np.zeros(6, dtype=np.float32)

    def internal_cmd():
        quat = sd.qpos[3:7]
        vx = C.body_vx(quat, sd.qvel[:3])
        wz = sd.qvel[5]
        if args.no_governor:
            return float(target[0]), float(target[1]), float(vx), float(wz)
        vxi, yawi = gov.step(target[0], target[1], vx, wz)
        return vxi, yawi, float(vx), float(wz)

    def obs(vxi, yawi):
        q, v = sd.qpos, sd.qvel
        return C.build_observation(
            vxi,
            yawi,
            h_cmd,
            q[3:7],
            v[3:6],
            q[leg_q + wheel_q],
            v[leg_d + wheel_d],
            prev,
            leg_ang() - trim,
        )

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
    p0 = sd.qpos[:2].copy()
    yaw_start = yaw_of(sd.qpos[3:7])
    hist_vx = []
    hist_wz = []
    hist_h = []
    hist_leg = []
    try:
        while True:
            if viewer is not None and not viewer.is_running():
                break
            if args.steps and step >= args.steps:
                break

            if args.keyboard:
                target, stop = keyboard_step(target, step)
                if stop:
                    break

            vxi, yawi, vx_meas, wz_meas = internal_cmd()
            a = np.clip(sess.run(None, {obs_name: obs(vxi, yawi)[None, :]})[0][0], -10.0, 10.0).astype(np.float32)
            prev[:] = a

            # height IK feed-forward + smooth PID
            s = height_ctrl.step(h_cmd, float(sd.qpos[2]), control_dt)

            leg_target = C.leg_targets(a, s)

            def apply_pd():
                tau_leg = C.leg_torques(leg_target, sd.qpos[leg_q], sd.qvel[leg_d])
                for i, name in enumerate(leg_a):
                    sd.ctrl[aid(name)] = tau_leg[i]
                tau_w = C.wheel_torques(
                    a, sd.qvel[wheel_d], wheel_ff=args.wheel_ff, cmd_vx=vxi,
                    action_scale=args.wheel_scale,
                )
                for i, name in enumerate(wheel_a):
                    sd.ctrl[aid(name)] = tau_w[i]
                sd.ctrl[aid("gimbal_yaw")] = np.clip(-0.5 * sd.qvel[gy_d], -2.0, 2.0)
                sd.ctrl[aid("gimbal_pitch")] = np.clip(
                    20.0 * (0.0 - sd.qpos[gp_q]) - 0.5 * sd.qvel[gp_d], -10.0, 10.0
                )

            # passive gas-spring equivalent (real hardware has the spring)
            sd.qfrc_applied[rear2_d] = args.gas_torque
            if args.pd_every_substep:
                for _ in range(args.frame_skip):
                    apply_pd()
                    mujoco.mj_step(sim, sd)
            else:
                apply_pd()
                for _ in range(args.frame_skip):
                    mujoco.mj_step(sim, sd)
            mujoco.mj_forward(sim, sd)

            if viewer is not None:
                rd.qpos[:] = sd.qpos
                mujoco.mj_forward(render, rd)
                viewer.cam.lookat[:] = sd.qpos[:3]
                viewer.sync()
            if step % 50 == 0:
                vx = quat_to_mat(sd.qpos[3:7])[:, 0] @ sd.qvel[:3]
                wz = sd.qvel[5]
                print(
                    f"t={step:5d} h={sd.qpos[2]:.3f} vx={vx:+.2f} wz={wz:+.2f} "
                    f"cmd_vx={vxi:+.2f} cmd_yaw={yawi:+.2f}",
                    flush=True,
                )
            vx_now = quat_to_mat(sd.qpos[3:7])[:, 0] @ sd.qvel[:3]
            hist_vx.append(float(vx_now))
            hist_wz.append(float(sd.qvel[5]))
            hist_h.append(float(sd.qpos[2]))
            hist_leg.append(float(np.abs(leg_ang() - trim).mean()))
            step += 1
            if not args.no_realtime:
                dt = step * control_dt - (time.time() - t0)
                if dt > 0:
                    time.sleep(dt)
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()
    if hist_vx:
        tail = min(100, len(hist_vx))
        leg_tail = np.array(hist_leg[-tail:])
        drift = float(np.linalg.norm(sd.qpos[:2] - p0))
        dx, dy = sd.qpos[:2] - p0
        fwd = float(math.cos(yaw_start) * dx + math.sin(yaw_start) * dy)
        lat = float(-math.sin(yaw_start) * dx + math.cos(yaw_start) * dy)
        dyaw = float((yaw_of(sd.qpos[3:7]) - yaw_start + math.pi) % (2 * math.pi) - math.pi)
        print(
            f"SUMMARY steps={step} vx={np.mean(hist_vx[-tail:]):+.3f} "
            f"wz={np.mean(hist_wz[-tail:]):+.3f} h={np.mean(hist_h[-tail:]):.3f} "
            f"leg_p95={np.percentile(leg_tail, 95):.3f} leg_max={leg_tail.max():.3f} "
            f"drift={drift:.2f} fwd={fwd:.2f} lat={lat:+.2f} dyaw={dyaw:+.2f}",
            flush=True,
        )
    print(f"stopped after {step} control steps")


if __name__ == "__main__":
    main()
