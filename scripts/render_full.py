#!/usr/bin/env python3
"""Render the full 37-body / five-bar model with a trained full-model policy.

Simulation runs on MJWarp/MUSA; qpos is replayed on CPU MuJoCo + OSMesa so it
works over SSH/JupyterLab without a desktop.

    python scripts/render_full.py --ckpt runs/full_v1/model_100.pt \
        --out runs/full_5bar.mp4 --steps 500 --vx 0.2
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

import imageio.v2 as iio
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from wheelleg_rl.config import EnvCfg, PpoCfg
from wheelleg_rl.full_env import FullWheelbipeEnv
from wheelleg_rl.ppo import ActorCritic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default="runs/full_5bar.mp4")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--vx", type=float, default=0.2)
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--height", type=float, default=0.20)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height-px", type=int, default=360)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--device", default="musa:0")
    ap.add_argument("--sim-xml", default=str(REPO / "assets/wheelbipe/wheelbipe_full_train.xml"))
    ap.add_argument("--render-xml", default=str(REPO / "assets/wheelbipe/wheelbipeV14_2.xml"))
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--height-ff", action="store_true")
    ap.add_argument("--height-lock", action="store_true")
    ap.add_argument("--height-kp", type=float, default=0.0)
    ap.add_argument("--height-ki", type=float, default=0.0)
    ap.add_argument("--height-kd", type=float, default=0.0)
    ap.add_argument("--height-i-clamp", type=float, default=0.05)
    ap.add_argument("--gas-torque", type=float, default=0.0)
    ap.add_argument("--wheel-ff", type=float, default=50.0)
    ap.add_argument("--tau-leg-max", type=float, default=20.0)
    args = ap.parse_args()

    import mujoco

    cfg = EnvCfg(nworld=1, xml=args.sim_xml, device=args.device)
    cfg.cmd_vx = (args.vx, args.vx)
    cfg.cmd_yaw = (args.yaw, args.yaw)
    cfg.cmd_height = (args.height, args.height)
    cfg.use_graph = not args.no_graph
    cfg.height_ff = args.height_ff
    cfg.height_lock = args.height_lock
    cfg.height_kp = args.height_kp
    cfg.height_ki = args.height_ki
    cfg.height_kd = args.height_kd
    cfg.height_i_clamp = args.height_i_clamp
    cfg.gas_torque = args.gas_torque
    cfg.wheel_ff = args.wheel_ff
    cfg.tau_leg_max = args.tau_leg_max
    env = FullWheelbipeEnv(cfg)

    policy = None
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location=env.device)
        policy = ActorCritic(ck["obs_dim"], ck["act_dim"], PpoCfg()).to(env.device)
        policy.load_state_dict(ck["policy"])
        policy.eval()

    obs = env.reset_all()
    env.cmd[:] = torch.tensor([[args.vx, args.yaw, args.height]], device=env.device)
    obs = env._obs()

    render_model = mujoco.MjModel.from_xml_path(args.render_xml)
    data = mujoco.MjData(render_model)
    if render_model.nq != env.mjm.nq:
        raise SystemExit(f"nq mismatch: render={render_model.nq} sim={env.mjm.nq}")
    renderer = mujoco.Renderer(render_model, args.height_px, args.width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.2]
    cam.distance = 1.7
    cam.azimuth = 120.0
    cam.elevation = -12.0

    for _ in range(args.warmup):
        if policy is None:
            action = torch.zeros(1, env.num_act, device=env.device)
        else:
            with torch.no_grad():
                action = policy(obs)[0].clamp(-10.0, 10.0)
        obs, rew, term, timeout = env.step(action)
        if bool((term | timeout)[0]):
            obs = env.reset_done(term | timeout)
            env.cmd[:] = torch.tensor([[args.vx, args.yaw, args.height]], device=env.device)
            obs = env._obs()

    frames = []
    stride = max(1, round((1.0 / args.fps) / cfg.control_dt))
    t0 = time.time()
    for step in range(args.steps):
        if policy is None:
            action = torch.zeros(1, env.num_act, device=env.device)
        else:
            with torch.no_grad():
                action = policy(obs)[0].clamp(-10.0, 10.0)
        obs, rew, term, timeout = env.step(action)
        qpos = env.qpos[0].detach().cpu().numpy()
        data.qpos[:] = qpos
        mujoco.mj_forward(render_model, data)
        if step % stride == 0:
            cam.lookat[:] = qpos[:3]
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render().copy())
        if bool((term | timeout)[0]):
            obs = env.reset_done(term | timeout)
            env.cmd[:] = torch.tensor([[args.vx, args.yaw, args.height]], device=env.device)
            obs = env._obs()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    iio.mimsave(out, frames, fps=args.fps, macro_block_size=1)
    print(f"saved {out} ({len(frames)} frames, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
