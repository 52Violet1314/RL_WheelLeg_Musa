#!/usr/bin/env python3
"""Demonstrate the hierarchical speed/yaw governor on top of the v50 policy.

Records a multi-speed profile and a yaw profile and writes tracking plots.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wheelleg_rl.config import EnvCfg, PpoCfg
from wheelleg_rl.env import _body_linvel, _roll_pitch
from wheelleg_rl.full_env import FullWheelbipeEnv
from wheelleg_rl.governor import SpeedYawGovernor
from wheelleg_rl.ppo import ActorCritic


def run_profile(env, policy, governor, targets, yaw_mode: bool, vx_fixed: float, steps_per: int, height: float):
    n = 1
    obs = env.reset_all()
    governor.reset(n, env.device)
    cmd_hist, int_hist, vx_hist, yaw_hist, leg_hist, pitch_hist = [], [], [], [], [], []
    for target in targets:
        if yaw_mode:
            cmd = torch.tensor([[vx_fixed, target, height]], device=env.device)
        else:
            cmd = torch.tensor([[target, 0.0, height]], device=env.device)
        for _ in range(steps_per):
            vx = _body_linvel(env.qpos[:, 3:7], env.qvel[:, 0:3])[:, 0]
            wz = env.qvel[:, 5]
            internal = governor.step(cmd, vx, wz)
            env.cmd[:] = internal
            obs = env._obs()
            with torch.no_grad():
                a = policy(obs)[0]
            obs, rew, term, timeout = env.step(a)
            vx2 = _body_linvel(env.qpos[:, 3:7], env.qvel[:, 0:3])[:, 0]
            roll, pitch = _roll_pitch(env.qpos[:, 3:7])
            leg = (env.leg_ang - env.leg_trim).abs().mean(dim=1)
            cmd_hist.append(float(target))
            int_hist.append(float(internal[0, 1] if yaw_mode else internal[0, 0]))
            vx_hist.append(float(vx2[0]))
            yaw_hist.append(float(env.qvel[0, 5]))
            leg_hist.append(float(leg[0]))
            pitch_hist.append(float(pitch[0]))
            if bool((term | timeout)[0]):
                obs = env.reset_done(term | timeout)
                governor.reset(n, env.device)
    return {
        "cmd": np.array(cmd_hist),
        "internal": np.array(int_hist),
        "vx": np.array(vx_hist),
        "yaw": np.array(yaw_hist),
        "leg": np.array(leg_hist),
        "pitch": np.array(pitch_hist),
    }


def save_plot(data, yaw_mode: bool, out: Path):
    t = np.arange(len(data["cmd"])) * 0.02
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    cmd = data["cmd"]
    actual = data["yaw"] if yaw_mode else data["vx"]
    internal = data["internal"]
    label = "yaw rate [rad/s]" if yaw_mode else "speed [m/s]"
    ax1.plot(t, cmd, "k--", label="operator target")
    ax1.plot(t, internal, color="tab:blue", alpha=0.6, label="policy command")
    ax1.plot(t, actual, color="tab:green", linewidth=2, label="actual")
    ax1.set_ylabel(label)
    ax1.set_title(("Yaw tracking" if yaw_mode else "Speed tracking") + " with hierarchical governor")
    ax1.legend(loc="best")
    ax1.grid(alpha=0.3)
    ax2.plot(t, data["leg"], color="tab:red", label="leg swing error [rad]")
    ax2.plot(t, np.abs(data["pitch"]), color="tab:orange", label="|pitch| [rad]")
    ax2.set_ylabel("posture")
    ax2.set_xlabel("time [s]")
    ax2.legend(loc="best")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else str(REPO / "runs/full_v50/model_100.pt")
    out_dir = REPO / "release"
    out_dir.mkdir(exist_ok=True)
    cfg = EnvCfg(nworld=1, xml=str(REPO / "assets/wheelbipe/wheelbipe_full_train.xml"))
    cfg.height_ff = True
    cfg.height_lock = True
    cfg.height_kp = 5.0
    cfg.height_ki = 2.0
    cfg.height_kd = 1.0
    cfg.height_i_clamp = 0.08
    cfg.gas_torque = 15.0
    cfg.wheel_ff = 0.0
    env = FullWheelbipeEnv(cfg)
    ck = torch.load(ckpt, map_location=env.device)
    policy = ActorCritic(ck["obs_dim"], ck["act_dim"], PpoCfg()).to(env.device)
    policy.load_state_dict(ck["policy"])
    policy.eval()
    gov = SpeedYawGovernor()

    speed_targets = [0.10, 0.20, 0.30, 0.40, 0.05, 0.20]
    d = run_profile(env, policy, gov, speed_targets, yaw_mode=False, vx_fixed=0.0, steps_per=100, height=0.23)
    print("speed MAE", round(float(np.mean(np.abs(d["vx"] - d["cmd"]))), 4),
          "leg_p95", round(float(np.percentile(d["leg"], 95)), 3),
          "pitch_mean", round(float(np.mean(np.abs(d["pitch"]))), 3))
    save_plot(d, False, out_dir / "governor_speed.png")

    yaw_targets = [0.0, 0.3, -0.3, 0.5, 0.0, 0.4]
    d = run_profile(env, policy, gov, yaw_targets, yaw_mode=True, vx_fixed=0.2, steps_per=100, height=0.23)
    print("yaw MAE", round(float(np.mean(np.abs(d["yaw"] - d["cmd"]))), 4),
          "leg_p95", round(float(np.percentile(d["leg"], 95)), 3),
          "pitch_mean", round(float(np.mean(np.abs(d["pitch"]))), 3))
    save_plot(d, True, out_dir / "governor_yaw.png")
    print("saved", out_dir / "governor_speed.png", out_dir / "governor_yaw.png")


if __name__ == "__main__":
    main()
