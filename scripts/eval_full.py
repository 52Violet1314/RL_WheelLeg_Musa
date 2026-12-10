#!/usr/bin/env python3
"""Evaluate a full-model policy on MJWarp and report chassis clearance.

Runs the policy for N control steps at several commands, then replays each
final qpos through CPU MuJoCo (same XML) to measure the world height of every
named chassis geom below the base origin.  Clearance = lowest chassis point
(base box or guide rollers) above the floor.

    python scripts/eval_full.py --ckpt runs/full_v19/model_400.pt \
        --vx 0.0 0.2 0.4 --height 0.23 --steps 1000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from wheelleg_rl.config import EnvCfg, PpoCfg
from wheelleg_rl.env import _body_linvel, _roll_pitch
from wheelleg_rl.full_env import FullWheelbipeEnv
from wheelleg_rl.ppo import ActorCritic

CHASSIS_GEOMS = [
    "base_collision",
    "base_roller_fl",
    "base_roller_fr",
    "base_roller_rl",
    "base_roller_rr",
]


def geom_bottoms(xml: str, qpos: np.ndarray) -> dict[str, float]:
    import mujoco

    model = mujoco.MjModel.from_xml_path(xml)
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    out = {}
    for name in CHASSIS_GEOMS:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid < 0:
            continue
        z = float(data.geom_xpos[gid, 2])
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
            z -= float(model.geom_size[gid, 2])
        elif model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_SPHERE:
            z -= float(model.geom_size[gid, 0])
        out[name] = z
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vx", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.4])
    ap.add_argument("--height", type=float, default=0.23)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--xml", default=str(REPO / "assets/wheelbipe/wheelbipe_full_train.xml"))
    ap.add_argument("--ref", default=str(REPO / "runs/lqr_ref/refs_h23.npz"))
    ap.add_argument("--device", default="musa:0")
    ap.add_argument("--height-ff", action="store_true")
    ap.add_argument("--height-lock", action="store_true")
    ap.add_argument("--height-kp", type=float, default=0.0)
    ap.add_argument("--gas-torque", type=float, default=0.0)
    ap.add_argument("--tau-leg-max", type=float, default=20.0)
    ap.add_argument("--wheel-ff", type=float, default=50.0)
    args = ap.parse_args()

    cfg = EnvCfg(nworld=len(args.vx), xml=args.xml, device=args.device)
    cfg.ref_path = args.ref
    cfg.height_ff = args.height_ff
    cfg.height_lock = args.height_lock
    cfg.height_kp = args.height_kp
    cfg.gas_torque = args.gas_torque
    cfg.tau_leg_max = args.tau_leg_max
    cfg.wheel_ff = args.wheel_ff
    env = FullWheelbipeEnv(cfg)
    ck = torch.load(args.ckpt, map_location=env.device)
    policy = ActorCritic(ck["obs_dim"], ck["act_dim"], PpoCfg()).to(env.device)
    policy.load_state_dict(ck["policy"])
    policy.eval()

    cmd = torch.tensor([[v, 0.0, args.height] for v in args.vx], device=env.device)
    obs = env.reset_all()
    env.cmd[:] = cmd
    env._pick_ref()
    obs = env._obs()

    n = len(args.vx)
    for _ in range(args.warmup):
        with torch.no_grad():
            action = policy(obs)[0]
        obs, rew, term, timeout = env.step(action)
        done = term | timeout
        if bool(done.any()):
            obs = env.reset_done(done)
            env.cmd[:] = cmd
            env._pick_ref()
            obs = env._obs()
    vv = []
    le = []
    pp = []
    rr = []
    hh = []
    terms = np.zeros(n, dtype=int)
    for t in range(args.steps):
        with torch.no_grad():
            action = policy(obs)[0]
        obs, rew, term, timeout = env.step(action)
        vx = _body_linvel(env.qpos[:, 3:7], env.qvel[:, 0:3])[:, 0].cpu().numpy()
        vv.append(vx)
        le.append((env.leg_ang - env.leg_trim).abs().mean(dim=1).cpu().numpy())
        roll, pitch = _roll_pitch(env.qpos[:, 3:7])
        pp.append(pitch.abs().cpu().numpy())
        rr.append(roll.abs().cpu().numpy())
        hh.append(env.qpos[:, 2].cpu().numpy())
        terms += term.cpu().numpy().astype(int)
        done = term | timeout
        if bool(done.any()):
            obs = env.reset_done(done)
            env.cmd[:] = cmd
            env._pick_ref()
            obs = env._obs()

    vv = np.array(vv)
    le = np.array(le)
    pp = np.array(pp)
    rr = np.array(rr)
    hh = np.array(hh)
    print(f"ckpt={args.ckpt} steps={args.steps} height_cmd={args.height}")
    tail = min(100, len(vv))
    for i, v in enumerate(args.vx):
        print(
            f"cmd={v:.2f} -> vx={vv[:, i].mean():+.3f}+-{vv[:, i].std():.2f} "
            f"last2s={vv[-tail:, i].mean():+.3f} "
            f"leg mean={le[:, i].mean():.3f} p95={np.percentile(le[:, i], 95):.3f} max={le[:, i].max():.3f} "
            f"pitch={pp[:, i].mean():.3f} roll={rr[:, i].mean():.3f} "
            f"base_z={hh[:, i].mean():.4f} min={hh[:, i].min():.4f} terms={terms[i]}"
        )
    qpos = env.qpos[-1].cpu().numpy()
    bottoms = geom_bottoms(args.xml, qpos)
    if bottoms:
        lowest = min(bottoms.values())
        print("chassis bottoms:", {k: round(v, 4) for k, v in bottoms.items()})
        print(f"clearance={lowest:.4f} m (lowest chassis point above floor)")


if __name__ == "__main__":
    main()
