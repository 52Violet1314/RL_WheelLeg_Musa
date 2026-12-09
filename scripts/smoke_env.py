#!/usr/bin/env python3
"""Smoke test: MJWarp + torch-MUSA + wheelbipe env."""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wheelleg_rl.config import EnvCfg
from wheelleg_rl.env import WheelbipeEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--device", default="musa:0")
    args = ap.parse_args()

    cfg = EnvCfg(nworld=args.num_envs, device=args.device)
    env = WheelbipeEnv(cfg)
    print("obs_dim", env.num_obs, "act_dim", env.num_act)
    obs = env.reset_all()
    print("reset obs", obs.shape, obs[0, :6].tolist())

    t0 = time.time()
    for i in range(args.steps):
        a = torch.randn(env.n, env.num_act, device=env.device).clamp(-1, 1)
        obs, rew, term, timeout = env.step(a)
    torch.musa.synchronize()
    dt = time.time() - t0
    print(
        f"{args.steps} control steps x {cfg.frame_skip} physics steps, "
        f"{env.n} worlds: {dt:.3f}s -> {args.steps * env.n / dt:.0f} env-steps/s"
    )
    print("rew", rew.mean().item(), "term", term.sum().item(), "timeout", timeout.sum().item())
    print("last obs[0]", obs[0].tolist())


if __name__ == "__main__":
    main()
