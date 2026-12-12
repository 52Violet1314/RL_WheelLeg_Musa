from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from .config import ROOT, EnvCfg, PpoCfg, TrainCfg
from .env import WheelbipeEnv
from .ppo import ActorCritic, RolloutBuffer


def _apply_curriculum(env, it: int) -> None:
    """Widen command ranges as the policy learns to stay upright."""
    if it < 50:
        env.cfg.cmd_vx = (0.0, 0.15)
        env.cfg.cmd_yaw = (0.0, 0.05)
        env.cfg.cmd_height = (0.19, 0.205)
    elif it < 150:
        env.cfg.cmd_vx = (0.0, 0.25)
        env.cfg.cmd_yaw = (0.0, 0.15)
        env.cfg.cmd_height = (0.18, 0.21)
    else:
        env.cfg.cmd_vx = (-0.05, 0.3)
        env.cfg.cmd_yaw = (-0.1, 0.2)
        env.cfg.cmd_height = (0.18, 0.21)


def _apply_full_curriculum(env, it: int, total: int) -> None:
    """Stage the command range: low speeds first, widen once tracking works."""
    frac = it / max(total, 1)
    if frac < 1.0 / 3.0:
        env.cfg.cmd_vx = (0.1, 0.2)
        env.cfg.cmd_yaw = (-0.3, 0.3)
        env.cfg.cmd_height = (0.21, 0.25)
    elif frac < 2.0 / 3.0:
        env.cfg.cmd_vx = (0.1, 0.3)
        env.cfg.cmd_yaw = (-0.3, 0.3)
        env.cfg.cmd_height = (0.21, 0.25)
    else:
        env.cfg.cmd_vx = (0.1, 0.4)
        env.cfg.cmd_yaw = (-0.3, 0.3)
        env.cfg.cmd_height = (0.21, 0.25)


def train(cfg: TrainCfg):
    torch.manual_seed(cfg.seed)
    torch.musa.manual_seed(cfg.seed)

    if cfg.full:
        from .full_env import FullWheelbipeEnv

        cfg.env.xml = str(ROOT / "assets" / "wheelbipe" / "wheelbipe_full_train.xml")
        env = FullWheelbipeEnv(cfg.env)
    else:
        env = WheelbipeEnv(cfg.env)
    policy = ActorCritic(env.num_obs, env.num_act, cfg.ppo).to(env.device)
    optim = torch.optim.Adam(policy.parameters(), lr=cfg.ppo.learning_rate)

    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=env.device)
        if ckpt["obs_dim"] != env.num_obs:
            old = ckpt["policy"]
            new = policy.state_dict()
            for k in new:
                if k in old and old[k].shape == new[k].shape:
                    new[k].copy_(old[k])
                elif k in old and old[k].shape[0] == new[k].shape[0] and old[k].shape[1] == new[k].shape[1] - 1:
                    new[k][:, : old[k].shape[1]] = old[k]
                    new[k][:, -1] = 0.0
                else:
                    print("skip resume key", k)
            policy.load_state_dict(new)
            print(f"padded obs {ckpt['obs_dim']} -> {env.num_obs} (mode bit zero-init)")
        else:
            policy.load_state_dict(ckpt["policy"])
        if cfg.reset_std:
            policy.log_std.data.fill_(torch.log(torch.tensor(cfg.ppo.init_noise_std)).item())
        print(f"resumed policy from {cfg.resume} (iter={ckpt.get('iter')})", flush=True)

    n_steps = cfg.ppo.num_steps_per_env
    buf = RolloutBuffer(n_steps, env.n, env.num_obs, env.num_act, env.device)

    out = Path(cfg.out_dir) / cfg.experiment
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"env": cfg.env.__dict__, "ppo": cfg.ppo.__dict__, "seed": cfg.seed}, indent=2))

    writer = None
    if cfg.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(log_dir=str(out / "tb"))
            print(f"tensorboard logdir: {out / 'tb'}", flush=True)
        except ImportError:
            print("tensorboard is not installed; continue without it", flush=True)

    obs = env.reset_all()
    t0 = time.time()
    ep_rewards = torch.zeros(env.n, device=env.device)
    ep_lengths = torch.zeros(env.n, device=env.device)
    finished_rewards: list[float] = []
    finished_lengths: list[float] = []

    for it in range(1, cfg.max_iterations + 1):
        if cfg.curriculum:
            _apply_curriculum(env, it)
        if cfg.cmd_curriculum:
            _apply_full_curriculum(env, it, cfg.max_iterations)
        buf.step = 0
        for _ in range(n_steps):
            with torch.no_grad():
                action, logp, value = policy.act(obs)
            next_obs, rew, terminated, timeout = env.step(action)
            with torch.no_grad():
                next_value = policy.value(next_obs)
            buf.add(obs, action, logp, value, next_value, rew, terminated)
            ep_rewards += rew
            ep_lengths += 1
            done = terminated | timeout
            if bool(done.any()):
                finished_rewards.extend(ep_rewards[done].cpu().tolist())
                finished_lengths.extend(ep_lengths[done].cpu().tolist())
                ep_rewards[done] = 0
                ep_lengths[done] = 0
            obs = env.reset_done(done) if bool(done.any()) else next_obs

        adv, returns = buf.compute_gae(cfg.ppo.gamma, cfg.ppo.lam)
        obs_flat = buf.flatten(buf.obs)
        act_flat = buf.flatten(buf.actions)
        logp_flat = buf.logp.reshape(-1)
        adv_flat = adv.reshape(-1)
        ret_flat = returns.reshape(-1)
        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

        n = obs_flat.shape[0]
        mb_size = n // cfg.ppo.num_mini_batches
        idx = torch.randperm(n, device=env.device)
        policy.train()
        for _ in range(cfg.ppo.num_learning_epochs):
            for k in range(cfg.ppo.num_mini_batches):
                sl = idx[k * mb_size : (k + 1) * mb_size]
                new_logp, entropy, values = policy.evaluate(obs_flat[sl], act_flat[sl])
                ratio = torch.exp(new_logp - logp_flat[sl])
                a = adv_flat[sl]
                surr = torch.min(ratio * a, torch.clamp(ratio, 1 - cfg.ppo.clip_param, 1 + cfg.ppo.clip_param) * a)
                actor_loss = -surr.mean()
                value_loss = ((values - ret_flat[sl]) ** 2).mean()
                loss = actor_loss + cfg.ppo.value_loss_coef * value_loss - cfg.ppo.entropy_coef * entropy.mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.ppo.max_grad_norm)
                optim.step()
        policy.eval()

        if it % cfg.log_interval == 0:
            dt = time.time() - t0
            t0 = time.time()
            if finished_rewards:
                mean_r = sum(finished_rewards[-100:]) / len(finished_rewards[-100:])
                mean_l = sum(finished_lengths[-100:]) / len(finished_lengths[-100:])
            else:
                # no episode has finished yet (e.g. very stable full model)
                mean_r = ep_rewards.mean().item()
                mean_l = ep_lengths.mean().item()
            fps = n_steps * env.n / dt
            print(
                f"[{it:5d}] fps={fps:8.0f}  "
                f"rew={mean_r:7.2f}  len={mean_l:6.1f}  "
                f"vloss={value_loss.item():.3f}  ent={entropy.mean().item():.3f}",
                flush=True,
            )
            if writer is not None:
                writer.add_scalar("rollout/return", mean_r, it)
                writer.add_scalar("rollout/episode_length", mean_l, it)
                writer.add_scalar("rollout/fps", fps, it)
                writer.add_scalar("loss/value", value_loss.item(), it)
                writer.add_scalar("loss/entropy", entropy.mean().item(), it)
                writer.add_scalar("time/iter_seconds", dt, it)

        if it % cfg.save_interval == 0:
            torch.save(
                {"policy": policy.state_dict(), "obs_dim": env.num_obs, "act_dim": env.num_act, "iter": it},
                out / f"model_{it}.pt",
            )
            torch.save({"policy": policy.state_dict(), "obs_dim": env.num_obs, "act_dim": env.num_act, "iter": it}, out / "last.pt")

    torch.save({"policy": policy.state_dict(), "obs_dim": env.num_obs, "act_dim": env.num_act, "iter": cfg.max_iterations}, out / "last.pt")
    if writer is not None:
        writer.close()
    print("done ->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="wheelbipe_flat")
    ap.add_argument("--iterations", type=int, default=2000)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--save-interval", type=int, default=50)
    ap.add_argument("--device", default="musa:0")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--reset-std", action="store_true")
    ap.add_argument("--tb", action="store_true", help="write TensorBoard events to runs/<exp>/tb")
    ap.add_argument("--full", action="store_true", help="use the 37-body full model")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--entropy", type=float, default=None)
    ap.add_argument("--cmd-curriculum", action="store_true", help="stage full-model command range: 0.15 -> 0.25 -> 0.4")
    args = ap.parse_args()

    cfg = TrainCfg(experiment=args.exp, max_iterations=args.iterations, save_interval=args.save_interval)
    cfg.env.nworld = args.num_envs
    cfg.env.device = args.device
    cfg.resume = args.resume
    cfg.reset_std = args.reset_std
    cfg.tensorboard = args.tb
    cfg.full = args.full
    cfg.cmd_curriculum = args.cmd_curriculum
    if args.lr is not None:
        cfg.ppo.learning_rate = args.lr
    if args.entropy is not None:
        cfg.ppo.entropy_coef = args.entropy
    if cfg.full:
        cfg.curriculum = False
        cfg.env.cmd_vx = (0.1, 0.5)
        cfg.env.cmd_yaw = (-0.5, 0.5)
        cfg.env.cmd_resample_steps = 40
        cfg.env.cmd_ramp = 0.15
        cfg.env.yaw_sweep_amp = 0.0
        cfg.env.vx_sweep_amp = 0.0
        cfg.env.w_spin_drift = 1000.0
        cfg.env.w_spin_pos = 2000.0
        cfg.env.spin_prob = 0.0
        cfg.env.mode_bit = True
        cfg.env.mode_spin_prob = 0.2
        cfg.env.mode_precision_prob = 0.4
        cfg.env.wheel_speed_kp = 60.0
        cfg.env.wheel_speed_ki = 20.0
        cfg.env.wheel_speed_alpha = 0.05
        cfg.env.wheel_yaw_kp = 1.0
        cfg.env.wheel_yaw_ki = 10.0
        cfg.env.leg_len_res = 0.0
        cfg.env.cmd_yaw = (-0.5, 0.5)
        cfg.env.cmd_height = (0.21, 0.25)
        cfg.env.w_vx = 0.5
        cfg.env.vx_sigma = 0.15
        cfg.env.w_alive = 0.2
        cfg.env.w_upright = 0.2
        cfg.env.w_att = 3.0
        cfg.env.w_leg = 2.0
        cfg.env.leg_sigma = 0.1
        cfg.env.w_height = 0.2
        cfg.env.w_yaw = 10.0
        cfg.env.w_yaw_quad = 10.0
        cfg.env.w_speed_floor = 0.0
        cfg.env.w_diff_reg = 10.0
        cfg.env.wheel_ff = 0.0
        cfg.env.ref_path = str(ROOT / "runs" / "lqr_ref" / "refs_multi.npz")
        cfg.env.w_ref_vx = 15.0
        cfg.env.w_ref_h = 4.0
        cfg.env.w_ref_leg = 8.0
        cfg.env.w_ref_pitch = 50.0
        cfg.env.ref_pitch_sigma = 0.01
        cfg.env.ref_vx_sigma = 0.15
        cfg.env.ref_h_sigma = 0.01
        cfg.env.w_h_quad = 100.0
        cfg.env.w_height = 0.3
        cfg.env.w_att = 4.5
        cfg.env.height_ff = True
        cfg.env.height_lock = True
        cfg.env.height_kp = 5.0
        cfg.env.height_ki = 2.0
        cfg.env.height_kd = 1.0
        cfg.env.height_i_clamp = 0.08
        cfg.env.w_pitch_quad = 100.0
        cfg.env.gas_torque = 15.0
        cfg.env.tau_leg_max = 20.0
        cfg.env.w_action_rate = 0.15
        cfg.env.w_neg_vx = 50.0
        cfg.env.w_vx_over = 300.0
        cfg.env.w_vx_quad = 300.0
        cfg.env.w_over_turn = 300.0
        cfg.env.w_joint_vel = 0.01
        cfg.env.w_leg_quad = 3.0
        cfg.env.w_leg_rate = 1.0
        cfg.env.w_start_att = 0.0
    train(cfg)


if __name__ == "__main__":
    main()
