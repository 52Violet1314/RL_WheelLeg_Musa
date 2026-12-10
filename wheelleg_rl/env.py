"""Vectorised wheel-legged environment on MuJoCo Warp / MUSA.

One environment step = ``frame_skip`` physics steps on all worlds in parallel.
The policy runs on torch-MUSA and shares memory with the Warp arrays through
DLPack, so no host round-trip is needed.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

try:  # register the MUSA device backend with torch
    import torch_musa  # noqa: F401
except ImportError:
    pass

from .config import EnvCfg

# qpos layout of the simplified MJCF
# 0:3 base xyz | 3:7 base quat (wxyz) | 7 left hip | 8 left slide | 9 left wheel
# 10 right hip | 11 right slide | 12 right wheel
BASE_QPOS = slice(0, 7)
JOINT_POS_IDX = [7, 8, 10, 11]
JOINT_VEL = slice(6, 12)
WHEEL_VEL_IDX = [8, 11]


def _quat_from_euler(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """ZYX Euler -> quaternion (w, x, y, z)."""
    cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)
    cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
    cy, sy = torch.cos(yaw * 0.5), torch.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return torch.stack([w, x, y, z], dim=-1)


def _projected_gravity(q: torch.Tensor) -> torch.Tensor:
    """q: (..., 4) wxyz -> gravity in body frame, (..., 3)."""
    w, x, y, z = q.unbind(-1)
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = -(1.0 - 2.0 * (x * x + y * y))
    return torch.stack([gx, gy, gz], dim=-1)


def _body_linvel(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate world linear velocity into body frame."""
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    # R^T @ v, row by row
    r00 = 1.0 - 2.0 * (yy + zz)
    r10 = 2.0 * (xy + wz)
    r20 = 2.0 * (xz - wy)
    r01 = 2.0 * (xy - wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r21 = 2.0 * (yz + wx)
    r02 = 2.0 * (xz + wy)
    r12 = 2.0 * (yz - wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    vx, vy, vz = v.unbind(-1)
    return torch.stack(
        [
            r00 * vx + r10 * vy + r20 * vz,
            r01 * vx + r11 * vy + r21 * vz,
            r02 * vx + r12 * vy + r22 * vz,
        ],
        dim=-1,
    )


def _roll_pitch(q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    w, x, y, z = q.unbind(-1)
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


class WheelbipeEnv:
    def __init__(self, cfg: EnvCfg):
        import mujoco
        import mujoco_warp as mjw
        import warp as wp

        self.cfg = cfg
        self.wp = wp
        self.mjw = mjw
        self.mujoco = mujoco

        wp.init()
        wp.set_device(cfg.device)

        self.mjm = mujoco.MjModel.from_xml_path(cfg.xml)
        self.mjm.opt.timestep = cfg.sim_dt
        self.m = mjw.put_model(self.mjm)
        self.d = mjw.make_data(self.mjm, nworld=cfg.nworld, nconmax=32, njmax=128)

        self.device = torch.device(cfg.device)
        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.time = wp.to_torch(self.d.time)
        self.qacc_warmstart = wp.to_torch(self.d.qacc_warmstart)
        self.qfrc_applied = wp.to_torch(self.d.qfrc_applied)

        self.n = cfg.nworld
        self.num_obs = 29 + (2 if cfg.obs_leg_angle else 0)
        self.num_act = 6
        self.use_graph = cfg.use_graph
        self.graph = None
        if self.use_graph:
            # compile/warm up all kernels before capture
            for _ in range(2):
                self.mjw.step(self.m, self.d)
            wp.synchronize()
            with wp.ScopedCapture() as capture:
                self.mjw.step(self.m, self.d)
            self.graph = capture.graph
            wp.synchronize()
        self.episode_steps = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.prev_action = torch.zeros(self.n, self.num_act, device=self.device)
        self.cmd = torch.zeros(self.n, 3, device=self.device)
        self._last_obs = torch.zeros(self.n, self.num_obs, device=self.device)

        scale = torch.tensor(
            [cfg.wheel_tau, cfg.hip_tau, cfg.leg_force_scale, cfg.wheel_tau, cfg.hip_tau, cfg.leg_force_scale],
            device=self.device,
        )
        nominal = torch.tensor(
            [0.0, 0.0, cfg.leg_force_nominal, 0.0, 0.0, cfg.leg_force_nominal],
            device=self.device,
        )
        self._act_scale = scale
        self._act_nominal = nominal
        self._res_scale = torch.tensor(
            [cfg.res_wheel, cfg.res_hip, cfg.res_leg, cfg.res_wheel, cfg.res_hip, cfg.res_leg],
            device=self.device,
        )
        self._lo = torch.tensor([-cfg.wheel_tau, -cfg.hip_tau, -200.0] * 2, device=self.device)
        self._hi = torch.tensor([cfg.wheel_tau, cfg.hip_tau, 300.0] * 2, device=self.device)

        # model body ids
        self.base_id = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.lwheel_id = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "left_wheel")
        self.rwheel_id = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "right_wheel")

        self.obs_leg_angle = cfg.obs_leg_angle
        self.leg_ang = torch.zeros(self.n, 2, device=self.device)
        if self.obs_leg_angle:
            self.xpos = wp.to_torch(self.d.xpos)
            self.lhip_id = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "left_leg")
            self.rhip_id = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "right_leg")
            if cfg.leg_trim is not None:
                trim = float(cfg.leg_trim)
                trims = [trim, trim]
            else:
                d0 = mujoco.MjData(self.mjm)
                mujoco.mj_forward(self.mjm, d0)
                trims = []
                for hip, wheel in ((self.lhip_id, self.lwheel_id), (self.rhip_id, self.rwheel_id)):
                    v = d0.xpos[wheel] - d0.xpos[hip]
                    trims.append(math.atan2(float(v[0]), -float(v[2])))
            self.leg_trim = torch.tensor(trims, dtype=torch.float32, device=self.device)
            self.leg_ang[:] = self.leg_trim

    # ------------------------------------------------------------------ reset
    def _sample_initial(self, n: int):
        c = self.cfg
        r = lambda lo, hi: torch.empty(n, device=self.device).uniform_(lo, hi)  # noqa: E731
        z = 0.18483 + r(-0.01, 0.02)
        yaw = r(-math.pi, math.pi)
        roll = 0.02 * torch.randn(n, device=self.device)
        pitch = 0.02 * torch.randn(n, device=self.device)
        quat = _quat_from_euler(roll, pitch, yaw)

        qpos = torch.zeros(n, 13, device=self.device)
        qpos[:, 0] = r(-0.3, 0.3)
        qpos[:, 1] = r(-0.3, 0.3)
        qpos[:, 2] = z
        qpos[:, 3:7] = quat
        hip = r(-0.12, 0.12)
        slide = (z - 0.18483) / 0.9986 + r(-0.004, 0.004)
        slide = slide.clamp(0.0, 0.30)
        qpos[:, 7] = hip
        qpos[:, 8] = slide
        qpos[:, 9] = 0.0
        qpos[:, 10] = hip
        qpos[:, 11] = slide
        qpos[:, 12] = 0.0

        qvel = 0.02 * torch.randn(n, 12, device=self.device)
        qvel[:, 0:3] *= 0.2
        qvel[:, 3:6] *= 0.2
        qvel[:, 8:9] *= 0.1
        qvel[:, 11:12] *= 0.1

        cmd = torch.stack(
            [
                r(*c.cmd_vx),
                r(*c.cmd_yaw),
                r(*c.cmd_height),
            ],
            dim=-1,
        )
        return qpos, qvel, cmd

    def _write_initial(self, idx: torch.Tensor):
        n = idx.numel()
        qpos, qvel, cmd = self._sample_initial(n)
        self.qpos[idx] = qpos
        self.qvel[idx] = qvel
        self.ctrl[idx] = 0.0
        self.qacc_warmstart[idx] = 0.0
        self.qfrc_applied[idx] = 0.0
        self.time[idx] = 0.0
        self.cmd[idx] = cmd
        self.prev_action[idx] = 0.0
        if self.obs_leg_angle:
            self.leg_ang[idx] = self.leg_trim
        self.episode_steps[idx] = 0

    def reset_all(self) -> torch.Tensor:
        idx = torch.arange(self.n, device=self.device)
        self._write_initial(idx)
        self._last_obs = self._obs()
        return self._last_obs

    def reset_done(self, done: torch.Tensor) -> torch.Tensor:
        if bool(done.any()):
            idx = done.nonzero(as_tuple=False).flatten()
            self._write_initial(idx)
        self._last_obs = self._obs()
        return self._last_obs

    # -------------------------------------------------------------- observation
    def _compute_leg_ang(self) -> None:
        for i, (hip, wheel) in enumerate(((self.lhip_id, self.lwheel_id), (self.rhip_id, self.rwheel_id))):
            v = self.xpos[:, wheel] - self.xpos[:, hip]
            self.leg_ang[:, i] = torch.atan2(v[:, 0], -v[:, 2])

    def _obs(self) -> torch.Tensor:
        c = self.cfg
        q = self.qpos
        v = self.qvel
        quat = q[:, 3:7]

        grav = _projected_gravity(quat)                       # 3
        angvel = v[:, 3:6] * 0.25                             # 3 (body frame)
        linvel = _body_linvel(quat, v[:, 0:3])                # 3
        joint_pos = q[:, JOINT_POS_IDX]                       # 4
        joint_vel = v[:, JOINT_VEL] * 0.05                    # 6
        joint_vel = joint_vel.clamp(-10.0, 10.0)
        height = q[:, 2:3]                                    # 1

        blocks = [grav, angvel, linvel, joint_pos, joint_vel, self.prev_action, self.cmd, height]
        if self.obs_leg_angle:
            blocks.append(self.leg_ang - self.leg_trim)
        obs = torch.cat(blocks, dim=-1)
        if c.obs_noise > 0.0:
            obs = obs + c.obs_noise * torch.randn_like(obs)
        return obs

    # ------------------------------------------------------------------- step
    def _base_action(self) -> torch.Tensor:
        """Hand-tuned balance prior: wheel PD + hip damping + leg-length PD."""
        q = self.qpos
        v = self.qvel
        quat = q[:, 3:7]
        w, x, y, z = quat.unbind(-1)
        pitch = torch.asin(torch.clamp(-2.0 * (x * z - w * y), -1.0, 1.0))
        roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        omega_x = v[:, 3]
        omega_y = v[:, 4]
        omega_z = v[:, 5]
        vx = _body_linvel(quat, v[:, 0:3])[:, 0]
        h = q[:, 2]
        vz = v[:, 2]

        cmd = self.cmd
        tw = 50.0 * pitch + 5.0 * omega_y - 2.0 * (vx - cmd[:, 0])
        yaw_err = omega_z - cmd[:, 1]
        tw_l = tw - 3.0 * yaw_err
        tw_r = tw + 3.0 * yaw_err

        hip_l, hip_r = q[:, 7], q[:, 10]
        # v3 base: independent hip damping (validated stable in training)
        tb_l = -50.0 * hip_l - 2.0 * v[:, 6]
        tb_r = -50.0 * hip_r - 2.0 * v[:, 9]

        f = 98.0 + 800.0 * (cmd[:, 2] - h) - 25.0 * vz
        roll_comp = torch.clamp(60.0 * roll + 3.0 * omega_x, -30.0, 30.0)
        f_l = f - roll_comp
        f_r = f + roll_comp

        return torch.stack([tw_l, tb_l, f_l, tw_r, tb_r, f_r], dim=-1)

    def _scale_action(self, action: torch.Tensor) -> torch.Tensor:
        a = action.clamp(-1.0, 1.0)
        if self.cfg.use_base:
            ctrl = self._base_action() + self._res_scale * a
        else:
            ctrl = self._act_nominal + self._act_scale * a
        return ctrl.clamp(self._lo, self._hi)

    def step(self, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.cfg
        prev_action = self.prev_action.clone()
        self.prev_action.copy_(action)
        self.ctrl.copy_(self._scale_action(action))

        # torch writes ctrl on its stream; make it visible to the Warp stream
        torch.musa.synchronize()
        if self.graph is not None:
            for _ in range(c.frame_skip):
                self.wp.capture_launch(self.graph)
        else:
            for _ in range(c.frame_skip):
                self.mjw.step(self.m, self.d)
        self.wp.synchronize()
        if self.obs_leg_angle:
            self._compute_leg_ang()

        obs = self._obs()
        quat = self.qpos[:, 3:7]
        roll, pitch = _roll_pitch(quat)
        grav = _projected_gravity(quat)
        linvel = _body_linvel(quat, self.qvel[:, 0:3])
        wz = self.qvel[:, 5]
        h = self.qpos[:, 2]
        vx = linvel[:, 0]

        rew = torch.full_like(h, c.w_alive)
        rew = rew + c.w_vx * torch.exp(-((vx - self.cmd[:, 0]) ** 2) / c.vx_sigma)
        rew = rew + c.w_yaw * torch.exp(-((wz - self.cmd[:, 1]) ** 2) / c.yaw_sigma)
        rew = rew + c.w_height * torch.exp(-((h - self.cmd[:, 2]) ** 2) / 0.0025)
        rew = rew + c.w_upright * torch.clamp(1.0 - (grav[:, 0] ** 2 + grav[:, 1] ** 2) / 0.2, 0.0, 1.0)
        rew = rew - 0.5 * (roll**2 + pitch**2)
        rew = rew - c.w_action_rate * ((action - prev_action) ** 2).mean(dim=-1)
        rew = rew - c.w_joint_vel * (self.qvel[:, 6:12] ** 2).mean(dim=-1)

        terminated = (h < c.min_height) | (roll.abs() > c.max_roll) | (pitch.abs() > c.max_pitch)
        terminated = terminated | torch.isnan(h)
        self.episode_steps += 1
        timeout = self.episode_steps >= c.max_episode_steps
        rew = rew - c.termination_penalty * terminated.float()

        self._last_obs = obs
        return obs, rew, terminated, timeout

    # ---------------------------------------------------------------- helpers
    def close(self):
        pass
