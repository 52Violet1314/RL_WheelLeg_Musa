from __future__ import annotations

import argparse
import time

import torch

from .config import EnvCfg, PpoCfg
from .env import WheelbipeEnv
from .ppo import ActorCritic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vx", type=float, default=0.5)
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--height", type=float, default=0.185)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--device", default="musa:0")
    args = ap.parse_args()

    cfg = EnvCfg(nworld=1, device=args.device)
    cfg.cmd_vx = (args.vx, args.vx)
    cfg.cmd_yaw = (args.yaw, args.yaw)
    cfg.cmd_height = (args.height, args.height)
    env = WheelbipeEnv(cfg)

    ckpt = torch.load(args.ckpt, map_location=env.device)
    policy = ActorCritic(ckpt["obs_dim"], ckpt["act_dim"], PpoCfg()).to(env.device)
    policy.load_state_dict(ckpt["policy"])
    policy.eval()

    obs = env.reset_all()
    t0 = time.time()
    for t in range(args.steps):
        with torch.no_grad():
            mean, _, _ = policy(obs)
        obs, rew, term, timeout = env.step(mean.clamp(-1, 1))
        if t % 100 == 0:
            print(
                f"t={t:4d} h={env.qpos[0,2].item():.3f} "
                f"vx={env.qvel[0,0].item():+.2f} rew={rew.item():+.2f} "
                f"term={bool(term[0])}"
            )
        if bool((term | timeout)[0]):
            obs = env.reset_done(term | timeout)
    dt = time.time() - t0
    print(f"{args.steps} steps in {dt:.2f}s ({args.steps / dt:.0f} Hz)")


if __name__ == "__main__":
    main()
