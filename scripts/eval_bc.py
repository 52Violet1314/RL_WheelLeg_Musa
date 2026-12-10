#!/usr/bin/env python3
"""Evaluate a behavior-cloned LQR actor in the simplified MJWarp env."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from wheelleg_rl.config import EnvCfg  # noqa: E402
from wheelleg_rl.env import WheelbipeEnv, _body_linvel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / "bc_lqr" / "actor.pt"))
    ap.add_argument("--commands", type=float, nargs="+", default=[0.0, 0.2, 0.4])
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--device", default="musa:0")
    args = ap.parse_args()

    cfg = EnvCfg(nworld=len(args.commands), device=args.device, use_base=False)
    env = WheelbipeEnv(cfg)

    ck = torch.load(args.ckpt, map_location=env.device)
    from train_bc import mlp

    actor = mlp(ck["obs_dim"], (512, 256, 128), ck["act_dim"]).to(env.device)
    actor.load_state_dict(ck["actor"])
    actor.eval()

    cmd = torch.tensor(
        [[v, 0.0, 0.18483] for v in args.commands], dtype=torch.float32, device=env.device
    )
    obs = env.reset_all()
    env.cmd[:] = cmd
    obs = env._obs()
    alive = torch.zeros(len(args.commands), device=env.device)
    vx_sum = torch.zeros(len(args.commands), device=env.device)
    for t in range(args.steps):
        with torch.no_grad():
            action = actor(obs).clamp(-1.0, 1.0)
        obs, rew, term, timeout = env.step(action)
        alive += (~term).float()
        vx_sum += _body_linvel(env.qpos[:, 3:7], env.qvel[:, 0:3])[:, 0]
        done = term | timeout
        if bool(done.any()):
            obs = env.reset_done(done)
            env.cmd[:] = cmd
            obs = env._obs()
    for i, v in enumerate(args.commands):
        print(
            f"cmd={v:.2f}: alive={alive[i].item() / args.steps:.1%} "
            f"mean_vx={vx_sum[i].item() / args.steps:+.3f} "
            f"final_h={env.qpos[i, 2].item():.3f}"
        )


if __name__ == "__main__":
    main()
