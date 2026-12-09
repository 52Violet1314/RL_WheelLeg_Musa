#!/usr/bin/env python3
"""Evaluate a checkpoint on a grid of velocity / yaw / height commands."""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wheelleg_rl.config import EnvCfg, PpoCfg
from wheelleg_rl.env import WheelbipeEnv, _body_linvel
from wheelleg_rl.ppo import ActorCritic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--device", default="musa:0")
    ap.add_argument("--vx", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--yaw", type=float, nargs="+", default=[0.0, 0.3])
    ap.add_argument("--height", type=float, nargs="+", default=[0.20])
    args = ap.parse_args()

    grid = [(vx, yaw, h) for vx in args.vx for yaw in args.yaw for h in args.height]
    cfg = EnvCfg(nworld=len(grid), device=args.device)
    env = WheelbipeEnv(cfg)

    ckpt = torch.load(args.ckpt, map_location=env.device)
    policy = ActorCritic(ckpt["obs_dim"], ckpt["act_dim"], PpoCfg()).to(env.device)
    policy.load_state_dict(ckpt["policy"])
    policy.eval()

    cmd = torch.tensor(grid, dtype=torch.float32, device=env.device)
    obs = env.reset_all()
    env.cmd[:] = cmd
    alive = torch.zeros(len(grid), device=env.device)
    ret = torch.zeros(len(grid), device=env.device)
    vx_err = torch.zeros(len(grid), device=env.device)
    yaw_err = torch.zeros(len(grid), device=env.device)

    for _ in range(args.steps):
        with torch.no_grad():
            action = policy.act(obs)[0]
        obs, rew, term, timeout = env.step(action)
        alive += (~term).float()
        ret += rew
        vx_body = _body_linvel(env.qpos[:, 3:7], env.qvel[:, 0:3])[:, 0]
        vx_err += (vx_body - env.cmd[:, 0]).abs()
        yaw_err += (env.qvel[:, 5] - env.cmd[:, 1]).abs()
        done = term | timeout
        if bool(done.any()):
            obs = env.reset_done(done)
            env.cmd[:] = cmd

    n = float(args.steps)
    print(f"{'vx':>6} {'yaw':>6} {'h':>6}  {'alive':>8} {'return':>9} {'|vx err|':>9} {'|yaw err|':>10}")
    for i, (vx, yaw, h) in enumerate(grid):
        print(
            f"{vx:6.2f} {yaw:6.2f} {h:6.2f}  "
            f"{alive[i].item() / n:8.1%} {ret[i].item() / n:9.2f} "
            f"{vx_err[i].item() / n:9.2f} {yaw_err[i].item() / n:10.2f}"
        )


if __name__ == "__main__":
    main()
