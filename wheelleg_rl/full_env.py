"""Full-fidelity 37-body wheel-leg environment on MuJoCo Warp / MUSA.

Model: assets/wheelbipe/wheelbipe_full_train.xml
  - 37 bodies, 43 qpos / 42 dof
  - six <connect> closed-chain constraints
  - 8 actuators: 2 wheels + 4 leg motors (rear1/front1) + 2 gimbal

Action (6), copied from the reference Wheelbipe_V14_2 CFG:
  - 4 leg joint position targets (rear1/front1), scale 0.5 rad
  - 2 wheel velocity targets, scale 10 rad/s, max 100 rad/s
  PD torques: legs kp=60 kd=2 effort=40; wheels kd=0.2 effort=5.

Observation (28), copied from the reference wheelbipe25_v3 env:
  command 3 | height_cmd 1 | root_ang_vel_b 3 | projected_gravity_b 3 |
  joint_pos 6 | joint_vel_leg 4 | joint_vel_wheel 2 | actions 6
"""

from __future__ import annotations

import math

import numpy as np
import torch

try:
    import torch_musa  # noqa: F401
except ImportError:
    pass

from .config import EnvCfg
from .env import _body_linvel, _projected_gravity, _quat_from_euler, _roll_pitch


def _ids(mujoco, mjm, name):
    return mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, name)


class FullWheelbipeEnv:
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
        self.xpos = wp.to_torch(self.d.xpos)
        self.xmat = wp.to_torch(self.d.xmat)

        self.n = cfg.nworld
        self.num_obs = 31 if cfg.mode_bit else 30
        self.num_act = 6
        self.use_graph = cfg.use_graph
        self.graph = None

        # joint order used by the reference actuator regexes
        names = {
            "l_rear": "left_rear1_joint",
            "r_rear": "right_rear1_joint",
            "l_front": "left_front1_joint",
            "r_front": "right_front1_joint",
            "l_wheel": "left_wheel_joint",
            "r_wheel": "right_wheel_joint",
        }
        self.leg_names = [names["l_rear"], names["r_rear"], names["l_front"], names["r_front"]]
        self.wheel_names = [names["l_wheel"], names["r_wheel"]]
        self.leg_qadr = [self.mjm.jnt_qposadr[_ids(mujoco, self.mjm, n)] for n in self.leg_names]
        self.leg_dadr = [self.mjm.jnt_dofadr[_ids(mujoco, self.mjm, n)] for n in self.leg_names]
        self.rear2_dadr = [
            self.mjm.jnt_dofadr[_ids(mujoco, self.mjm, n)]
            for n in ("left_rear2_joint", "right_rear2_joint")
        ]
        self.wheel_qadr = [self.mjm.jnt_qposadr[_ids(mujoco, self.mjm, n)] for n in self.wheel_names]
        self.wheel_dadr = [self.mjm.jnt_dofadr[_ids(mujoco, self.mjm, n)] for n in self.wheel_names]
        self.gimbal_yaw_qadr = self.mjm.jnt_qposadr[_ids(mujoco, self.mjm, "gimbal_yaw_joint")]
        self.gimbal_yaw_dadr = self.mjm.jnt_dofadr[_ids(mujoco, self.mjm, "gimbal_yaw_joint")]
        self.gimbal_pitch_qadr = self.mjm.jnt_qposadr[_ids(mujoco, self.mjm, "gimbal_pitch_joint")]
        self.gimbal_pitch_dadr = self.mjm.jnt_dofadr[_ids(mujoco, self.mjm, "gimbal_pitch_joint")]

        # actuator columns in wheelbipe_full_train.xml
        self.ctrl_leg_idx = [2, 3, 4, 5]
        self.ctrl_wheel_idx = [0, 1]
        self.ctrl_gimbal_yaw = 6
        self.ctrl_gimbal_pitch = 7
        self.base_id = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, 'base_link')
        self.lwheel_body = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, 'left_wheel_link')
        self.rwheel_body = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, 'right_wheel_link')
        self.leg_ang = torch.zeros(self.n, 2, device=self.device)
        # nominal leg angle at qpos0 (about -0.053 rad); goal is this trim, not raw 0
        d0 = mujoco.MjData(self.mjm)
        mujoco.mj_forward(self.mjm, d0)
        q0 = d0.qpos[3:7]
        yaw0 = math.atan2(2.0 * (q0[0] * q0[3] + q0[1] * q0[2]),
                          1.0 - 2.0 * (q0[2] ** 2 + q0[3] ** 2))
        c0, s0 = math.cos(yaw0), math.sin(yaw0)
        trims = []
        for wheel_name in ("left_wheel_link", "right_wheel_link"):
            wb = d0.xpos[mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, wheel_name)] - d0.xpos[self.base_id]
            vx = c0 * wb[0] + s0 * wb[1]
            vz = -s0 * wb[0] + c0 * wb[1]
            vz = wb[2]
            trims.append(math.atan2(-vx, -vz))
        self.leg_trim = torch.tensor(trims, dtype=torch.float32, device=self.device)

        self.prev_leg_ang = self.leg_trim.repeat(self.n, 1).clone()
        self.leg_target = torch.zeros(self.n, 4, device=self.device)
        self.wheel_target = torch.zeros(self.n, 2, device=self.device)
        self.height_i = torch.zeros(self.n, device=self.device)
        self.height_e_prev = torch.zeros(self.n, device=self.device)
        self.leg_target_ang_prev = torch.zeros(self.n, 2, device=self.device)
        self.height_s_prev = torch.zeros(self.n, device=self.device)
        self.cmd_timer = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.yaw_phase = torch.zeros(self.n, device=self.device)
        self.vx_phase = torch.zeros(self.n, device=self.device)
        self.cmd_vx_base = torch.zeros(self.n, device=self.device)
        self.cmd_target = torch.zeros(self.n, 3, device=self.device)
        self.spin_active = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.spin_anchor = torch.zeros(self.n, 2, device=self.device)
        self.mode = torch.zeros(self.n, device=self.device)
        self.speed_i = torch.zeros(self.n, device=self.device)
        self.speed_corr = torch.zeros(self.n, device=self.device)
        self.yaw_i = torch.zeros(self.n, device=self.device)
        self.qpos0 = torch.tensor(self.mjm.qpos0, dtype=torch.float32, device=self.device)
        # height -> (front1, rear1) joint-target feed-forward, from five-bar IK
        self._hff_h = torch.tensor(
            [0.16, 0.17, 0.18, 0.19, 0.20, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.30],
            device=self.device,
        )
        self._hff_front = torch.tensor(
            [-0.1495, -0.0838, -0.0256, 0.0270, 0.0754, 0.1206, 0.1632, 0.2037, 0.2426, 0.2802, 0.3168, 0.3526, 0.3877, 0.4223, 0.4567],
            device=self.device,
        )
        # full IK pose (8 joints) for resetting directly at the commanded stance
        self._pose_h = torch.tensor(
            [0.18, 0.19, 0.20, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26], device=self.device
        )
        self._pose_ang = torch.tensor(
            [
                [-0.0256, 0.0229, 0.0056, 0.0226, 0.0256, -0.0231, 0.0070, -0.0004],
                [0.0270, -0.0248, -0.0036, -0.0250, -0.0263, 0.0246, -0.0074, 0.0004],
                [0.0754, -0.0724, -0.0047, -0.0726, -0.0741, 0.0723, -0.0214, 0.0014],
                [0.1206, -0.1201, 0.0008, -0.1203, -0.1187, 0.1199, -0.0349, 0.0024],
                [0.1632, -0.1678, 0.0116, -0.1681, -0.1609, 0.1677, -0.0480, 0.0036],
                [0.2037, -0.2158, 0.0269, -0.2161, -0.2012, 0.2158, -0.0606, 0.0050],
                [0.2426, -0.2641, 0.0459, -0.2643, -0.2398, 0.2641, -0.0726, 0.0065],
                [0.2802, -0.3128, 0.0682, -0.3130, -0.2772, 0.3127, -0.0841, 0.0081],
                [0.3168, -0.3618, 0.0933, -0.3620, -0.3136, 0.3618, -0.0950, 0.0098],
            ],
            device=self.device,
        )
        self._pose_left = [
            self.mjm.jnt_qposadr[_ids(mujoco, self.mjm, n)]
            for n in ("left_front1_joint", "left_front2_joint", "left_front3_joint", "left_front4_joint",
                      "left_rear1_joint", "left_rear2_joint", "left_spring1_joint", "left_spring2_joint")
        ]
        self._pose_right = [
            self.mjm.jnt_qposadr[_ids(mujoco, self.mjm, n)]
            for n in ("right_front1_joint", "right_front2_joint", "right_front3_joint", "right_front4_joint",
                      "right_rear1_joint", "right_rear2_joint", "right_spring1_joint", "right_spring2_joint")
        ]
        self._hff_rear = torch.tensor(
            [0.1473, 0.0829, 0.0256, -0.0263, -0.0741, -0.1187, -0.1609, -0.2012, -0.2398, -0.2772, -0.3136, -0.3492, -0.3842, -0.4187, -0.4529],
            device=self.device,
        )
        self.episode_steps = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.prev_action = torch.zeros(self.n, self.num_act, device=self.device)
        self.cmd = torch.zeros(self.n, 3, device=self.device)

        self.ref = None
        if cfg.ref_path:
            d = np.load(cfg.ref_path)
            self.ref_cmd = torch.tensor(d["cmd"], dtype=torch.float32, device=self.device)
            self.ref_vx = torch.tensor(d["vx"], dtype=torch.float32, device=self.device)
            # teacher overshoots on flat ground; do not ask the student to
            # exceed the commanded speed
            self.ref_vx = torch.minimum(self.ref_vx, self.ref_cmd)
            self.ref_h = torch.tensor(d["height"], dtype=torch.float32, device=self.device)
            self.ref_height_cmd = torch.tensor(
                d["height_cmd"] if "height_cmd" in d else d["height"], dtype=torch.float32, device=self.device
            )
            self.ref_pitch = torch.tensor(
                d["pitch"] if "pitch" in d else np.zeros_like(d["height"]), dtype=torch.float32, device=self.device
            )
            # teacher theta uses atan2(x,-z); full env uses atan2(-x,-z)
            self.ref_theta = -torch.tensor(
                np.stack([d["theta_l"], d["theta_r"]], axis=1), dtype=torch.float32, device=self.device
            )
            self.ref_idx = torch.zeros(self.n, dtype=torch.long, device=self.device)
            self._pick_ref()

        self._lo = torch.tensor([-7.0, -20.0, -200.0] * 2, device=self.device)
        self._hi = torch.tensor([7.0, 20.0, 300.0] * 2, device=self.device)

        if self.use_graph:
            for _ in range(2):
                self.mjw.step(self.m, self.d)
            wp.synchronize()
            with wp.ScopedCapture() as capture:
                self.mjw.step(self.m, self.d)
            self.graph = capture.graph
            wp.synchronize()

    # ------------------------------------------------------------------ reset
    def _pick_ref(self, idx=None) -> None:
        if self.ref is None and not hasattr(self, "ref_cmd"):
            return
        dv = (self.cmd[:, 0:1] - self.ref_cmd.unsqueeze(0)).abs()
        dh = (self.cmd[:, 2:3] - self.ref_height_cmd.unsqueeze(0)).abs()
        dist = dv * 2.0 + dh * 10.0
        if idx is None:
            self.ref_idx[:] = dist.argmin(dim=1)
        else:
            self.ref_idx[idx] = dist[idx].argmin(dim=1)

    def _sample_initial(self, n: int):
        c = self.cfg
        r = lambda lo, hi: torch.empty(n, device=self.device).uniform_(lo, hi)  # noqa: E731
        cmd = torch.stack([r(*c.cmd_vx), r(*c.cmd_yaw), r(*c.cmd_height)], dim=-1)
        qpos = self.qpos0.unsqueeze(0).repeat(n, 1)
        # start directly in the IK stance for the commanded height: no squat
        # transient when the gas spring / height lock engage
        h = cmd[:, 2].clamp(float(self._pose_h[0]), float(self._pose_h[-1]))
        idx = torch.searchsorted(self._pose_h, h).clamp(1, self._pose_h.numel() - 1)
        h0 = self._pose_h[idx - 1]
        h1 = self._pose_h[idx]
        w = ((h - h0) / (h1 - h0)).unsqueeze(-1)
        ang = self._pose_ang[idx - 1] * (1 - w) + self._pose_ang[idx] * w
        qpos[:, self._pose_left] = ang
        qpos[:, self._pose_right] = ang
        # place the CoM over the wheel axle: required forward lean grows as
        # the stance gets lower (0.083 rad at 0.18 m, 0.069 rad at 0.26 m)
        pitch0 = 0.074 + (0.23 - h) * 0.18
        qpos[:, 2] = h - 0.0015 + r(-0.002, 0.003)
        yaw = r(-math.pi, math.pi)
        qpos[:, 3:7] = _quat_from_euler(
            0.01 * torch.randn(n, device=self.device),
            pitch0 + 0.005 * torch.randn(n, device=self.device),
            yaw,
        )
        qvel = 0.01 * torch.randn(n, self.mjm.nv, device=self.device)
        qvel[:, 0:3] *= 0.2
        qvel[:, 3:6] *= 0.2
        if self.cfg.init_vx_frac > 0.0:
            v0 = cmd[:, 0] * self.cfg.init_vx_frac
            qvel[:, 0] = v0 * torch.cos(yaw)
            qvel[:, 1] = v0 * torch.sin(yaw)
            qvel[:, self.wheel_dadr] = (v0 / 0.06).unsqueeze(-1)
        return qpos, qvel, cmd

    def _write_initial(self, idx: torch.Tensor):
        qpos, qvel, cmd = self._sample_initial(idx.numel())
        self.qpos[idx] = qpos
        self.qvel[idx] = qvel
        self.ctrl[idx] = 0.0
        self.qacc_warmstart[idx] = 0.0
        self.qfrc_applied[idx] = 0.0
        self.time[idx] = 0.0
        if self.cfg.mode_bit:
            u = torch.rand(idx.numel(), device=self.device)
            mode = torch.zeros(idx.numel(), device=self.device)
            spin = u < self.cfg.mode_spin_prob
            prec = (u >= self.cfg.mode_spin_prob) & (u < self.cfg.mode_spin_prob + self.cfg.mode_precision_prob)
            mode[spin] = 1.0
            mode[prec] = 2.0
            self.mode[idx] = mode
            if bool(spin.any()):
                cmd[spin, 0] = 0.0
                cmd[spin, 1] = torch.empty(int(spin.sum()), device=self.device).uniform_(
                    -self.cfg.spin_yaw_max, self.cfg.spin_yaw_max
                )
            if bool(prec.any()):
                cmd[prec, 0] = torch.empty(int(prec.sum()), device=self.device).uniform_(0.05, 0.30)
                cmd[prec, 1] = torch.empty(int(prec.sum()), device=self.device).uniform_(-0.30, 0.30)
        self.cmd[idx] = cmd
        if hasattr(self, "ref_cmd"):
            self._pick_ref(idx)
        self.prev_action[idx] = 0.0
        self.leg_ang[idx] = self.leg_trim
        self.prev_leg_ang[idx] = self.leg_trim
        self.height_i[idx] = 0.0
        self.height_e_prev[idx] = 0.0
        self.leg_target_ang_prev[idx] = 0.0
        self.yaw_phase[idx] = torch.empty(idx.numel(), device=self.device).uniform_(0.0, 2.0 * math.pi)
        self.vx_phase[idx] = torch.empty(idx.numel(), device=self.device).uniform_(0.0, 2.0 * math.pi)
        self.cmd_vx_base[idx] = self.cmd[idx, 0]
        self.cmd_target[idx] = self.cmd[idx]
        self.speed_i[idx] = 0.0
        self.speed_corr[idx] = 0.0
        self.yaw_i[idx] = 0.0
        self.spin_active[idx] = False
        self.spin_anchor[idx] = 0.0
        # start the length slew limiter at the IK pose length, not zero
        s0 = 0.5 * (self.qpos[idx][:, self.leg_qadr[2]] - self.qpos[idx][:, self.leg_qadr[0]])
        self.height_s_prev[idx] = s0
        if self.cfg.cmd_resample_steps > 0:
            self.cmd_timer[idx] = torch.randint(
                0, self.cfg.cmd_resample_steps, (idx.numel(),), device=self.device
            )
        self.episode_steps[idx] = 0

    def reset_all(self) -> torch.Tensor:
        self._write_initial(torch.arange(self.n, device=self.device))
        return self._obs()

    def reset_done(self, done: torch.Tensor) -> torch.Tensor:
        if bool(done.any()):
            self._write_initial(done.nonzero(as_tuple=False).flatten())
        return self._obs()

    def _compute_leg_ang(self) -> None:
        quat = self.qpos[:, 3:7]
        yaw = torch.atan2(
            2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
            1.0 - 2.0 * (quat[:, 2] ** 2 + quat[:, 3] ** 2),
        )
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        base_p = self.xpos[:, self.base_id]
        out = []
        for body_id in (self.lwheel_body, self.rwheel_body):
            v = self.xpos[:, body_id] - base_p
            vh = torch.stack([cy * v[:, 0] + sy * v[:, 1], -sy * v[:, 0] + cy * v[:, 1], v[:, 2]], dim=-1)
            out.append(torch.atan2(-vh[:, 0], -vh[:, 2]))
        self.leg_ang = torch.stack(out, dim=-1)

    # -------------------------------------------------------------- observation
    def _obs(self) -> torch.Tensor:
        q = self.qpos
        v = self.qvel
        quat = q[:, 3:7]
        grav = _projected_gravity(quat)
        angvel = v[:, 3:6]
        joint_pos = q[:, self.leg_qadr + self.wheel_qadr]
        joint_vel = v[:, self.leg_dadr + self.wheel_dadr] * 0.1
        # reference command block is [vx, vy, yaw]; height is a separate obs
        cmd_obs = torch.stack(
            [self.cmd[:, 0], torch.zeros_like(self.cmd[:, 0]), self.cmd[:, 1]], dim=-1
        )
        height = self.cmd[:, 2:3] * 5.0
        obs = torch.cat(
            [cmd_obs, height, angvel, grav, joint_pos, joint_vel[:, :4], joint_vel[:, 4:], self.prev_action, self.leg_ang - self.leg_trim],
            dim=-1,
        )
        if self.cfg.mode_bit:
            obs = torch.cat([obs, self.mode.unsqueeze(-1)], dim=-1)
        return obs

    # ------------------------------------------------------------------- step
    def _torques(self, action: torch.Tensor) -> torch.Tensor:
        a = action.clamp(-10.0, 10.0)
        q = self.qpos
        v = self.qvel
        raw = 0.5 * a[:, :4]
        leg_target = raw
        if self.cfg.height_ff:
            h = self.cmd[:, 2].clamp(float(self._hff_h[0]), float(self._hff_h[-1]))
            idx = torch.searchsorted(self._hff_h, h).clamp(1, self._hff_h.numel() - 1)
            h0 = self._hff_h[idx - 1]
            h1 = self._hff_h[idx]
            w = (h - h0) / (h1 - h0)
            front = self._hff_front[idx - 1] * (1 - w) + self._hff_front[idx] * w
            rear = self._hff_rear[idx - 1] * (1 - w) + self._hff_rear[idx] * w
            if self.cfg.height_lock:
                # five-bar decomposition: front+rear = leg angle, front-rear = leg length.
                # The height command owns the length; the policy only gets the angle.
                s = 0.5 * (front - rear)
                e = self.cmd[:, 2] - q[:, 2]
                if self.cfg.height_ki > 0.0 or self.cfg.height_kd > 0.0:
                    dt = self.cfg.control_dt
                    self.height_i.add_(e * dt).clamp_(-self.cfg.height_i_clamp, self.cfg.height_i_clamp)
                    de = (e - self.height_e_prev) / dt
                    self.height_e_prev.copy_(e)
                    s = s + self.cfg.height_kp * e + self.cfg.height_ki * self.height_i + self.cfg.height_kd * de
                else:
                    s = s + (self.cfg.height_kp * e).clamp(-0.3, 0.3)
                s = s.clamp(-0.6, 0.6)
                if self.cfg.leg_len_res > 0.0:
                    # use the leg-length component of the 4 leg actions as a
                    # bounded RL residual on top of the PID + feed-forward
                    s_res = (0.5 * (raw[:, 2:4] - raw[:, 0:2])).mean(dim=1)
                    s = s + s_res.clamp(-self.cfg.leg_len_res, self.cfg.leg_len_res)
                if self.cfg.height_slew > 0.0:
                    lim = self.cfg.height_slew
                    s = torch.maximum(torch.minimum(s, self.height_s_prev + lim), self.height_s_prev - lim)
                    self.height_s_prev.copy_(s)
                ang = 0.5 * (raw[:, 2:4] + raw[:, 0:2])
                if self.cfg.leg_angle_ref_blend > 0.0 and hasattr(self, "ref_theta"):
                    ang = (1.0 - self.cfg.leg_angle_ref_blend) * ang + self.cfg.leg_angle_ref_blend * self.ref_theta[self.ref_idx]
                if self.cfg.leg_angle_rate > 0.0:
                    lim = self.cfg.leg_angle_rate
                    ang = torch.maximum(torch.minimum(ang, self.leg_target_ang_prev + lim), self.leg_target_ang_prev - lim)
                    self.leg_target_ang_prev.copy_(ang)
                leg_target = torch.stack([-s + ang[:, 0], -s + ang[:, 1], s + ang[:, 0], s + ang[:, 1]], dim=-1)
            else:
                leg_target = raw + torch.stack([rear, rear, front, front], dim=-1)
                if self.cfg.height_kp > 0.0:
                    ext = (self.cfg.height_kp * (self.cmd[:, 2] - q[:, 2])).clamp(-0.6, 0.6)
                    leg_target = leg_target + torch.stack([-ext, -ext, ext, ext], dim=-1)
        self.leg_target.copy_(leg_target)
        wheel_target = 10.0 * self.cfg.wheel_action_scale * a[:, 4:6] + self.cfg.wheel_ff * self.cmd[:, 0:1]
        if self.cfg.wheel_speed_kp > 0.0 or self.cfg.wheel_speed_ki > 0.0:
            vx_b = _body_linvel(q[:, 3:7], v[:, 0:3])[:, 0]
            err = self.cmd[:, 0] - vx_b
            self.speed_i.add_(err * self.cfg.control_dt).clamp_(-0.3, 0.3)
            corr = self.cfg.wheel_speed_kp * err + self.cfg.wheel_speed_ki * self.speed_i
            if self.cfg.wheel_speed_alpha > 0.0:
                self.speed_corr.add_((corr - self.speed_corr) * self.cfg.wheel_speed_alpha)
                corr = self.speed_corr
            # only close the speed loop on straights; in turns the policy owns balance
            gate = 1.0 - (self.cmd[:, 1].abs() / 0.1).clamp(0.0, 1.0)
            wheel_target = wheel_target + (corr * gate).unsqueeze(-1)
        if self.cfg.wheel_yaw_kp > 0.0 or self.cfg.wheel_yaw_ki > 0.0:
            yerr = self.cmd[:, 1] - v[:, 5]
            self.yaw_i.add_(yerr * self.cfg.control_dt).clamp_(-0.5, 0.5)
            corr = self.cfg.wheel_yaw_kp * yerr + self.cfg.wheel_yaw_ki * self.yaw_i
            wheel_target = torch.stack(
                [wheel_target[:, 0] - corr, wheel_target[:, 1] + corr], dim=-1
            )
        wheel_target = wheel_target.clamp(-100.0, 100.0)
        self.wheel_target.copy_(wheel_target)
        return self._pd_ctrl()

    def _pd_ctrl(self) -> torch.Tensor:
        """800 Hz PD layer from the held 50 Hz targets."""
        q = self.qpos
        v = self.qvel
        tau_leg = self.cfg.leg_kp * (self.leg_target - q[:, self.leg_qadr]) - self.cfg.leg_kd * v[:, self.leg_dadr]
        tau_leg = tau_leg.clamp(-self.cfg.tau_leg_max, self.cfg.tau_leg_max)
        tau_wheel = 0.2 * (self.wheel_target - v[:, self.wheel_dadr])
        if self.cfg.pitch_damp_kp > 0.0 or self.cfg.pitch_damp_kd > 0.0:
            _, pitch = _roll_pitch(q[:, 3:7])
            corr = -self.cfg.pitch_damp_kp * (pitch - self.cfg.pitch_ref) - self.cfg.pitch_damp_kd * v[:, 4]
            tau_wheel = tau_wheel + corr.unsqueeze(-1)
        tau_wheel = tau_wheel.clamp(-self.cfg.tau_wheel_max, self.cfg.tau_wheel_max)
        ctrl = torch.zeros(self.n, 8, device=self.device)
        ctrl[:, self.ctrl_wheel_idx] = tau_wheel
        ctrl[:, self.ctrl_leg_idx] = tau_leg
        ctrl[:, self.ctrl_gimbal_yaw] = (-0.5 * v[:, self.gimbal_yaw_dadr]).clamp(-2.0, 2.0)
        ctrl[:, self.ctrl_gimbal_pitch] = (
            20.0 * (0.0 - q[:, self.gimbal_pitch_qadr]) - 0.5 * v[:, self.gimbal_pitch_dadr]
        ).clamp(-10.0, 10.0)
        return ctrl

    def step(self, action: torch.Tensor):
        c = self.cfg
        prev_action = self.prev_action.clone()
        self.prev_action.copy_(action)
        self.ctrl.copy_(self._torques(action))
        if self.cfg.gas_torque != 0.0:
            self.qfrc_applied[:, self.rear2_dadr] = self.cfg.gas_torque

        torch.musa.synchronize()
        if c.pd_every_substep:
            # 800 Hz PD layer, 50 Hz policy / height target.
            for _ in range(c.frame_skip):
                self.ctrl.copy_(self._pd_ctrl())
                if self.graph is not None:
                    self.wp.capture_launch(self.graph)
                else:
                    self.mjw.step(self.m, self.d)
        elif self.graph is not None:
            for _ in range(c.frame_skip):
                self.wp.capture_launch(self.graph)
        else:
            for _ in range(c.frame_skip):
                self.mjw.step(self.m, self.d)
        self.wp.synchronize()
        self._compute_leg_ang()

        obs = self._obs()
        quat = self.qpos[:, 3:7]
        roll, pitch = _roll_pitch(quat)
        grav = _projected_gravity(quat)
        linvel = _body_linvel(quat, self.qvel[:, 0:3])
        vx = linvel[:, 0]
        wz = self.qvel[:, 5]
        h = self.qpos[:, 2]

        att = torch.exp(-(roll ** 2 + pitch ** 2) / c.att_sigma)
        err = self.leg_ang - self.leg_trim
        leg = torch.exp(-(err[:, 0] ** 2 + err[:, 1] ** 2) / c.leg_sigma)

        rew = torch.full_like(h, c.w_alive)
        rew = rew + c.w_att * att + c.w_leg * leg
        rew = rew + c.w_vx * torch.exp(-((vx - self.cmd[:, 0]) ** 2) / 0.25)
        rew = rew + c.w_yaw * torch.exp(-((wz - self.cmd[:, 1]) ** 2) / 0.25)
        if c.w_yaw_quad > 0.0:
            rew = rew - c.w_yaw_quad * (wz - self.cmd[:, 1]) ** 2
        rew = rew + c.w_height * torch.exp(-((h - self.cmd[:, 2]) ** 2) / 0.0025)
        rew = rew + c.w_upright * torch.clamp(1.0 - (grav[:, 0] ** 2 + grav[:, 1] ** 2) / 0.2, 0.0, 1.0)
        if hasattr(self, "ref_cmd"):
            rv = torch.minimum(self.ref_vx[self.ref_idx], self.cmd[:, 0])
            rh = self.cmd[:, 2]
            rt = self.ref_theta[self.ref_idx]
            rew = rew + c.w_ref_vx * torch.exp(-((vx - rv) ** 2) / c.ref_vx_sigma)
            rew = rew + c.w_ref_h * torch.exp(-((h - rh) ** 2) / c.ref_h_sigma)
            rew = rew + c.w_ref_leg * torch.exp(
                -((self.leg_ang[:, 0] - rt[:, 0]) ** 2 + (self.leg_ang[:, 1] - rt[:, 1]) ** 2) / c.ref_leg_sigma
            )
            if c.w_ref_pitch > 0.0:
                rp = self.ref_pitch[self.ref_idx]
                rew = rew + c.w_ref_pitch * torch.exp(-((pitch - rp) ** 2) / c.ref_pitch_sigma)
        if c.w_h_quad > 0.0:
            rew = rew - c.w_h_quad * (h - self.cmd[:, 2]) ** 2
        if c.w_pitch_quad > 0.0:
            rew = rew - c.w_pitch_quad * pitch ** 2
        if c.w_over_turn > 0.0:
            over = torch.relu(vx - self.cmd[:, 0] - 0.03)
            turning = (self.cmd[:, 1].abs() > 0.1).float()
            rew = rew - c.w_over_turn * over ** 2 * turning
        if c.w_spin_pos > 0.0:
            mask = (self.cmd[:, 0] < 0.05) & (self.cmd[:, 1].abs() > 0.2)
            entering = mask & (~self.spin_active)
            if bool(entering.any()):
                self.spin_anchor[entering] = self.qpos[entering, 0:2]
            self.spin_active.copy_(mask)
            drift = (self.qpos[:, 0] - self.spin_anchor[:, 0]) ** 2 + (self.qpos[:, 1] - self.spin_anchor[:, 1]) ** 2
            rew = rew - c.w_spin_pos * mask.float() * drift
        if c.w_spin_drift > 0.0:
            spinning = ((self.cmd[:, 1].abs() > 0.2) & (self.cmd[:, 0] < 0.05)).float()
            rew = rew - c.w_spin_drift * spinning * (vx ** 2)
        if c.w_vx_quad > 0.0:
            rew = rew - c.w_vx_quad * (vx - self.cmd[:, 0]) ** 2
        if c.w_vx_over > 0.0:
            over = torch.relu(vx - self.cmd[:, 0] - 0.05)
            rew = rew - c.w_vx_over * over ** 2
        if c.w_neg_vx > 0.0:
            moving = (self.cmd[:, 0] > 0.05).float()
            rew = rew - c.w_neg_vx * torch.relu(-vx) * moving
        if c.w_diff_reg > 0.0:
            diff = action[:, 4] - action[:, 5]
            gate = 1.0 - (self.cmd[:, 1].abs() / 0.1).clamp(0.0, 1.0)
            rew = rew - c.w_diff_reg * (diff ** 2) * gate
        if c.w_wheel_quad > 0.0:
            rew = rew - c.w_wheel_quad * (action[:, 4:6] ** 2).mean(dim=-1)
        if c.w_speed_floor > 0.0:
            floor = 0.6 * self.cmd[:, 0].clamp(min=0.0)
            rew = rew - c.w_speed_floor * torch.relu(floor - vx) ** 2
        if c.w_start_att > 0.0:
            first = (self.episode_steps < 20).float()
            rew = rew - c.w_start_att * first * (roll ** 2 + pitch ** 2)
        if c.w_leg_quad > 0.0:
            rew = rew - c.w_leg_quad * (err ** 2).sum(dim=-1)
        if c.w_leg_rate > 0.0:
            rew = rew - c.w_leg_rate * ((self.leg_ang - self.prev_leg_ang) ** 2).sum(dim=-1)
        self.prev_leg_ang.copy_(self.leg_ang)
        rew = rew - c.w_action_rate * ((action - prev_action) ** 2).mean(dim=-1)
        rew = rew - c.w_joint_vel * (self.qvel[:, self.leg_dadr] ** 2).mean(dim=-1)

        terminated = (h < 0.12) | (roll.abs() > 0.6) | (pitch.abs() > 0.7) | torch.isnan(h)
        self.episode_steps += 1
        if c.cmd_resample_steps > 0:
            self.cmd_timer += 1
            resample = self.cmd_timer >= c.cmd_resample_steps
            if bool(resample.any()):
                idx = resample.nonzero(as_tuple=False).flatten()
                m = idx.numel()
                r = lambda lo, hi: torch.empty(m, device=self.device).uniform_(lo, hi)  # noqa: E731
                self.cmd_target[idx, 0] = r(*c.cmd_vx)
                self.cmd_target[idx, 1] = r(*c.cmd_yaw)
                self.cmd_target[idx, 2] = r(*c.cmd_height)
                if c.mode_bit:
                    spin = self.mode[idx] == 1.0
                    prec = self.mode[idx] == 2.0
                    if bool(spin.any()):
                        si = idx[spin]
                        self.cmd_target[si, 0] = 0.0
                        self.cmd_target[si, 1] = torch.empty(si.numel(), device=self.device).uniform_(
                            -c.spin_yaw_max, c.spin_yaw_max
                        )
                    if bool(prec.any()):
                        pi = idx[prec]
                        self.cmd_target[pi, 0] = torch.empty(pi.numel(), device=self.device).uniform_(0.05, 0.30)
                        self.cmd_target[pi, 1] = torch.empty(pi.numel(), device=self.device).uniform_(-0.30, 0.30)
                elif c.spin_prob > 0.0:
                    spinsel = torch.rand(m, device=self.device) < c.spin_prob
                    if bool(spinsel.any()):
                        si = idx[spinsel]
                        self.cmd_target[si, 0] = 0.0
                        self.cmd_target[si, 1] = torch.empty(si.numel(), device=self.device).uniform_(
                            -c.spin_yaw_max, c.spin_yaw_max
                        )
                self.cmd_timer[idx] = 0
            if c.cmd_ramp > 0.0:
                self.cmd += (self.cmd_target - self.cmd) * c.cmd_ramp
            else:
                self.cmd.copy_(self.cmd_target)
            self._pick_ref()
            obs = self._obs()
        if c.yaw_sweep_amp > 0.0 or c.vx_sweep_amp > 0.0:
            tt = self.episode_steps.float() * c.control_dt
            if c.yaw_sweep_amp > 0.0:
                self.cmd[:, 1] = c.yaw_sweep_amp * torch.sin(
                    2.0 * math.pi * tt / max(c.yaw_sweep_period, 1e-6) + self.yaw_phase
                )
            if c.vx_sweep_amp > 0.0:
                self.cmd[:, 0] = (self.cmd_vx_base + c.vx_sweep_amp * torch.sin(
                    2.0 * math.pi * tt / max(c.vx_sweep_period, 1e-6) + self.vx_phase
                )).clamp(0.05, 0.45)
                self._pick_ref()
            obs = self._obs()
        timeout = self.episode_steps >= c.max_episode_steps
        return obs, rew, terminated, timeout
