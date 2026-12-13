#!/usr/bin/env python3
"""Grid-evaluate a full-model policy over vx / yaw / height commands.

    python scripts/eval_policy.py --ckpt runs/full_v31/model_100.pt \
        --vx 0.2 0.4 --yaw 0.0 -0.3 0.3 --height 0.23 0.21 0.25 \
        --steps 500 --wheel-ff 0 --height-ff --height-lock --height-kp 10 --gas-torque 15

Prints per-command vx / wz / base height / leg-swing / pitch / fall count.
"""

from __future__ import annotations

import argparse
import itertools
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vx", type=float, nargs="+", default=[0.2, 0.4])
    ap.add_argument("--yaw", type=float, nargs="+", default=[0.0, -0.3, 0.3])
    ap.add_argument("--height", type=float, nargs="+", default=[0.23, 0.21, 0.25])
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--wheel-ff", type=float, default=0.0)
    ap.add_argument("--wheel-scale", type=float, default=1.0)
    ap.add_argument("--pitch-ref", type=float, default=0.0)
    ap.add_argument("--pitch-damp-kp", type=float, default=0.0)
    ap.add_argument("--pitch-damp-kd", type=float, default=0.0)
    ap.add_argument("--leg-angle-ref-blend", type=float, default=0.0)
    ap.add_argument("--tau-leg-max", type=float, default=20.0)
    ap.add_argument("--tau-wheel-max", type=float, default=5.6)
    ap.add_argument("--gas-torque", type=float, default=15.0)
    ap.add_argument("--height-kp", type=float, default=10.0)
    ap.add_argument("--height-ki", type=float, default=0.0)
    ap.add_argument("--height-kd", type=float, default=0.0)
    ap.add_argument("--height-i-clamp", type=float, default=0.05)
    ap.add_argument("--leg-len-res", type=float, default=0.0)
    ap.add_argument("--mode-bit", action="store_true")
    ap.add_argument("--mode", type=int, default=-1)
    ap.add_argument("--wheel-speed-kp", type=float, default=0.0)
    ap.add_argument("--wheel-speed-ki", type=float, default=0.0)
    ap.add_argument("--wheel-speed-alpha", type=float, default=0.0)
    ap.add_argument("--wheel-yaw-kp", type=float, default=0.0)
    ap.add_argument("--wheel-yaw-ki", type=float, default=0.0)
    ap.add_argument("--height-ff", action="store_true")
    ap.add_argument("--height-lock", action="store_true")
    ap.add_argument("--ref", default=str(REPO / "runs/lqr_ref/refs_h23.npz"))
    ap.add_argument("--device", default="musa:0")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--pd-hz", type=float, default=0.0, help="800 for real-robot PD rate")
    ap.add_argument("--control-hz", type=float, default=50.0)
    args = ap.parse_args()

    combos = list(itertools.product(args.vx, args.yaw, args.height))
    cfg = EnvCfg(nworld=len(combos), xml=str(REPO / "assets/wheelbipe/wheelbipe_full_train.xml"), device=args.device)
    cfg.mode_bit = args.mode_bit
    cfg.wheel_speed_kp = args.wheel_speed_kp
    cfg.wheel_speed_ki = args.wheel_speed_ki
    cfg.wheel_speed_alpha = args.wheel_speed_alpha
    cfg.wheel_yaw_kp = args.wheel_yaw_kp
    cfg.wheel_yaw_ki = args.wheel_yaw_ki
    cfg.ref_path = args.ref
    cfg.height_ff = args.height_ff
    cfg.height_lock = args.height_lock
    cfg.height_kp = args.height_kp
    cfg.height_ki = args.height_ki
    cfg.height_kd = args.height_kd
    cfg.height_i_clamp = args.height_i_clamp
    cfg.leg_len_res = args.leg_len_res
    cfg.gas_torque = args.gas_torque
    cfg.wheel_ff = args.wheel_ff
    cfg.wheel_action_scale = args.wheel_scale
    cfg.pitch_ref = args.pitch_ref
    cfg.pitch_damp_kp = args.pitch_damp_kp
    cfg.pitch_damp_kd = args.pitch_damp_kd
    cfg.leg_angle_ref_blend = args.leg_angle_ref_blend
    cfg.tau_leg_max = args.tau_leg_max
    cfg.tau_wheel_max = args.tau_wheel_max
    if args.pd_hz > 0.0:
        cfg.sim_dt = 1.0 / args.pd_hz
        cfg.frame_skip = max(1, int(round(args.pd_hz / args.control_hz)))
        cfg.pd_every_substep = True
        print(
            f"PD={args.pd_hz:.0f} Hz policy={1.0 / (cfg.sim_dt * cfg.frame_skip):.1f} Hz",
            flush=True,
        )
    env = FullWheelbipeEnv(cfg)
    ck = torch.load(args.ckpt, map_location=env.device)
    policy = ActorCritic(ck["obs_dim"], ck["act_dim"], PpoCfg()).to(env.device)
    policy.load_state_dict(ck["policy"])
    policy.eval()

    cmd = torch.tensor(combos, dtype=torch.float32, device=env.device)
    obs = env.reset_all()
    env.cmd[:] = cmd
    env._pick_ref()
    if args.mode >= 0:
        env.mode[:] = args.mode
    obs = env._obs()

    n = len(combos)
    vv = [[] for _ in range(n)]
    wz = [[] for _ in range(n)]
    hh = [[] for _ in range(n)]
    le = [[] for _ in range(n)]
    pp = [[] for _ in range(n)]
    terms = [0] * n

    def rollout(steps: int):
        nonlocal obs
        for _ in range(steps):
            with torch.no_grad():
                a = policy(obs)[0]
            obs, rew, term, timeout = env.step(a)
            v = _body_linvel(env.qpos[:, 3:7], env.qvel[:, 0:3])[:, 0].cpu().numpy()
            roll, pitch = _roll_pitch(env.qpos[:, 3:7])
            e = (env.leg_ang - env.leg_trim).abs().mean(dim=1).cpu().numpy()
            w = env.qvel[:, 5].cpu().numpy()
            z = env.qpos[:, 2].cpu().numpy()
            for i in range(n):
                vv[i].append(float(v[i]))
                wz[i].append(float(w[i]))
                hh[i].append(float(z[i]))
                le[i].append(float(e[i]))
                pp[i].append(float(abs(pitch[i].item())))
                terms[i] += int(term[i].item())
            done = term | timeout
            if bool(done.any()):
                obs = env.reset_done(done)
                env.cmd[:] = cmd
                env._pick_ref()
                if args.mode >= 0:
                    env.mode[:] = args.mode
                obs = env._obs()

    rollout(args.warmup)
    for i in range(n):
        vv[i].clear(); wz[i].clear(); hh[i].clear(); le[i].clear(); pp[i].clear()
    terms = [0] * n
    rollout(args.steps)

    print(f"ckpt={args.ckpt} steps={args.steps} warmup={args.warmup}")
    tail = min(100, args.steps)
    for i, (v, y, h) in enumerate(combos):
        va = np.array(vv[i])
        la = np.array(le[i])
        if args.summary_only:
            continue
        print(
            f"vx={v:.2f} yaw={y:+.2f} h={h:.2f} -> vx={va.mean():+.2f}+-{va.std():.2f} "
            f"last2s={va[-tail:].mean():+.2f} wz={np.mean(wz[i]):+.2f} "
            f"z={np.mean(hh[i]):.3f} leg_mean={la.mean():.3f} p95={np.percentile(la, 95):.3f} "
            f"max={la.max():.2f} pitch={np.mean(pp[i]):.3f} terms={terms[i]}"
        )
    vmean = np.array([np.mean(vv[i]) for i in range(n)])
    vcmd = np.array([c[0] for c in combos])
    legp95 = np.array([np.percentile(le[i], 95) for i in range(n)])
    legmax = np.array([np.max(le[i]) for i in range(n)])
    wmean = np.array([np.mean(wz[i]) for i in range(n)])
    ycmd = np.array([c[1] for c in combos])
    print(
        f"SUMMARY speed_mae={np.mean(np.abs(vmean - vcmd)):.3f} "
        f"leg_p95_max={legp95.max():.3f} leg_max={legmax.max():.2f} "
        f"yaw_mae={np.mean(np.abs(wmean - ycmd)):.3f} falls={sum(terms)}"
    )


if __name__ == "__main__":
    main()
