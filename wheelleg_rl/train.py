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


def _set_speed_terms(env, hi: float) -> None:
    """Relax only the speed terms as the envelope grows."""
    cfg = getattr(env, "cfg", env)
    if hi <= 1.0:
        cfg.ref_vx_sigma = 0.15
        cfg.w_ref_vx = 15.0
        cfg.w_vx_quad = 300.0
        cfg.w_vx_over = 300.0
        cfg.w_action_rate = 0.12
    elif hi <= 3.0:
        cfg.ref_vx_sigma = 0.25
        cfg.w_ref_vx = 12.0
        cfg.w_vx_quad = 150.0
        cfg.w_vx_over = 150.0
        cfg.w_action_rate = 0.10
    else:
        cfg.ref_vx_sigma = 0.30
        cfg.w_ref_vx = 10.0
        cfg.w_vx_quad = 100.0
        cfg.w_vx_over = 100.0
        cfg.w_action_rate = 0.08


def _apply_speed_curriculum(env, it: int, total: int, vmax: float) -> None:
    """Widen the speed envelope 0.6 -> 1 -> 2 -> 3 -> vmax m/s.

    The pose/reference rewards stay dominant; only the speed tracking terms
    are relaxed at high speed so their gradients do not saturate.
    """
    frac = it / max(total, 1)
    stages = [(0.16, 0.6), (0.32, 1.0), (0.52, 2.0), (0.76, 3.0), (1.01, vmax)]
    stage = 0
    for i, (edge, _) in enumerate(stages):
        if frac < edge:
            stage = i
            break
    hi = min(stages[stage][1], vmax)
    env.cfg.cmd_vx = (0.1, hi)
    env.cfg.cmd_yaw = (-0.15, 0.15) if hi <= 2.5 else (-0.25, 0.25)
    env.cfg.cmd_height = (0.21, 0.25)
    _set_speed_terms(env, hi)
    if getattr(env, "_speed_stage", -1) != stage:
        env._speed_stage = stage
        print(
            f"[speed curriculum] stage={stage} vx=0.1..{hi:.2f} "
            f"yaw=+-{env.cfg.cmd_yaw[1]:.2f} sigma={env.cfg.ref_vx_sigma:.2f}",
            flush=True,
        )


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
    if cfg.freeze_actor_hidden:
        for p in policy.actor[:-1].parameters():
            p.requires_grad = False
        policy.log_std.requires_grad = False
        print("frozen actor hidden layers + log_std; training last layer only", flush=True)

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
        if cfg.speed_curriculum:
            _apply_speed_curriculum(env, it, cfg.max_iterations, cfg.speed_max)
        buf.step = 0
        for _ in range(n_steps):
            with torch.no_grad():
                action, logp, value = policy.act(obs)
            next_obs, rew, terminated, timeout = env.step(action)
            if cfg.reward_scale != 1.0:
                rew = rew * cfg.reward_scale
            if cfg.reward_clip > 0.0:
                rew = rew.clamp(-cfg.reward_clip, cfg.reward_clip)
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
                if cfg.value_huber:
                    value_loss = torch.nn.functional.smooth_l1_loss(values, ret_flat[sl])
                else:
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
    ap.add_argument("--speed-curriculum", action="store_true", help="stage speed 0.6 -> 1 -> 2 -> 3 -> speed-max")
    ap.add_argument("--speed-max", type=float, default=4.0)
    ap.add_argument("--vx-min", type=float, default=0.1)
    ap.add_argument("--vx-max", type=float, default=None, help="fixed speed stage, e.g. 0.6 / 1 / 2 / 3 / 4")
    ap.add_argument("--yaw-max", type=float, default=None, help="fixed yaw range override")
    ap.add_argument("--reward-scale", type=float, default=1.0)
    ap.add_argument("--reward-clip", type=float, default=0.0)
    ap.add_argument("--value-coef", type=float, default=None)
    ap.add_argument("--value-huber", action="store_true")
    ap.add_argument("--speed-floor", type=float, default=None)
    ap.add_argument("--ref-vx-sigma", type=float, default=None)
    ap.add_argument("--w-ref-vx", type=float, default=None)
    ap.add_argument("--w-vx-quad", type=float, default=None)
    ap.add_argument("--w-vx-over", type=float, default=None)
    ap.add_argument("--wheel-scale", type=float, default=None)
    ap.add_argument("--wheel-ff", type=float, default=None)
    ap.add_argument("--init-vx-frac", type=float, default=None)
    ap.add_argument("--resample-steps", type=int, default=None)
    ap.add_argument("--cmd-ramp", type=float, default=None)
    ap.add_argument("--freeze-actor-hidden", action="store_true")
    ap.add_argument("--w-wheel-quad", type=float, default=None)
    ap.add_argument("--ref", default=None, help="override reference npz")
    ap.add_argument("--pd-hz", type=float, default=0.0, help="800 for real-robot PD rate; 0 keeps old behavior")
    ap.add_argument("--control-hz", type=float, default=50.0, help="policy / height loop rate")
    args = ap.parse_args()

    cfg = TrainCfg(experiment=args.exp, max_iterations=args.iterations, save_interval=args.save_interval)
    cfg.env.nworld = args.num_envs
    cfg.env.device = args.device
    cfg.resume = args.resume
    cfg.reset_std = args.reset_std
    cfg.tensorboard = args.tb
    cfg.full = args.full
    cfg.cmd_curriculum = args.cmd_curriculum
    cfg.reward_scale = args.reward_scale
    cfg.reward_clip = args.reward_clip
    if args.value_coef is not None:
        cfg.ppo.value_loss_coef = args.value_coef
    cfg.value_huber = args.value_huber
    cfg.freeze_actor_hidden = args.freeze_actor_hidden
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
        cfg.env.mode_spin_prob = 0.0
        cfg.env.mode_precision_prob = 0.0
        cfg.env.wheel_speed_kp = 0.0
        cfg.env.wheel_speed_ki = 0.0
        cfg.env.wheel_speed_alpha = 0.0
        cfg.env.wheel_yaw_kp = 0.0
        cfg.env.wheel_yaw_ki = 0.0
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
    if args.speed_curriculum:
        cfg.speed_curriculum = True
        cfg.speed_max = args.speed_max
        cfg.env.mode_bit = False
        cfg.env.mode_spin_prob = 0.0
        cfg.env.mode_precision_prob = 0.0
        cfg.env.spin_prob = 0.0
        cfg.env.cmd_resample_steps = 200
        cfg.env.cmd_ramp = 0.08
        cfg.env.cmd_vx = (0.1, min(0.6, args.speed_max))
        cfg.env.cmd_yaw = (-0.15, 0.15)
        cfg.env.cmd_height = (0.21, 0.25)
        cfg.env.w_action_rate = 0.12
        print(
            f"speed curriculum enabled: max={args.speed_max:.1f} m/s, "
            f"resample=200 steps, mode_bit=False",
            flush=True,
        )
    if args.vx_max is not None:
        cfg.speed_curriculum = False
        hi = float(args.vx_max)
        cfg.env.mode_bit = False
        cfg.env.mode_spin_prob = 0.0
        cfg.env.mode_precision_prob = 0.0
        cfg.env.spin_prob = 0.0
        cfg.env.cmd_resample_steps = 200
        cfg.env.cmd_ramp = 0.08
        cfg.env.cmd_vx = (float(args.vx_min), hi)
        if hi <= 0.3:
            cfg.env.cmd_yaw = (0.0, 0.0)
        elif hi <= 2.5:
            cfg.env.cmd_yaw = (-0.15, 0.15)
        else:
            cfg.env.cmd_yaw = (-0.25, 0.25)
        if args.yaw_max is not None:
            cfg.env.cmd_yaw = (-float(args.yaw_max), float(args.yaw_max))
        cfg.env.cmd_height = (0.21, 0.25)
        _set_speed_terms(cfg.env, hi)
        if args.speed_floor is not None:
            cfg.env.w_speed_floor = args.speed_floor
        if args.ref_vx_sigma is not None:
            cfg.env.ref_vx_sigma = args.ref_vx_sigma
        if args.w_ref_vx is not None:
            cfg.env.w_ref_vx = args.w_ref_vx
        if args.w_vx_quad is not None:
            cfg.env.w_vx_quad = args.w_vx_quad
        if args.w_vx_over is not None:
            cfg.env.w_vx_over = args.w_vx_over
        if args.w_wheel_quad is not None:
            cfg.env.w_wheel_quad = args.w_wheel_quad
        if args.wheel_scale is not None:
            cfg.env.wheel_action_scale = args.wheel_scale
        if args.wheel_ff is not None:
            cfg.env.wheel_ff = args.wheel_ff
        if args.init_vx_frac is not None:
            cfg.env.init_vx_frac = args.init_vx_frac
        if args.resample_steps is not None:
            cfg.env.cmd_resample_steps = args.resample_steps
        if args.cmd_ramp is not None:
            cfg.env.cmd_ramp = args.cmd_ramp
        print(
            f"fixed speed stage: vx={args.vx_min:.2f}..{hi:.2f} "
            f"yaw=+-{cfg.env.cmd_yaw[1]:.2f} sigma={cfg.env.ref_vx_sigma:.2f}",
            flush=True,
        )
    if args.ref:
        cfg.env.ref_path = args.ref
        print(f"ref override: {cfg.env.ref_path}", flush=True)
    if args.pd_hz > 0.0:
        if args.pd_hz < args.control_hz:
            raise SystemExit("--pd-hz must be >= --control-hz")
        cfg.env.sim_dt = 1.0 / args.pd_hz
        cfg.env.frame_skip = max(1, int(round(args.pd_hz / args.control_hz)))
        cfg.env.pd_every_substep = True
        actual_policy_hz = 1.0 / (cfg.env.sim_dt * cfg.env.frame_skip)
        print(
            f"PD={args.pd_hz:.0f} Hz  policy={actual_policy_hz:.1f} Hz  "
            f"sim_dt={cfg.env.sim_dt:.6f}  frame_skip={cfg.env.frame_skip}",
            flush=True,
        )
    train(cfg)


if __name__ == "__main__":
    main()
