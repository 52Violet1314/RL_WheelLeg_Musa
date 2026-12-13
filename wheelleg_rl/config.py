from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class EnvCfg:
    xml: str = str(ROOT / "assets" / "wheelbipe" / "wheelbipe_train.xml")
    nworld: int = 1024
    device: str = "musa:0"
    sim_dt: float = 0.005
    frame_skip: int = 4           # 50 Hz control
    pd_every_substep: bool = False  # 800 Hz PD inside each policy step
    use_graph: bool = True        # capture one physics step as a MUSA graph
    episode_s: float = 20.0
    # observation noise (rad / m / m/s)
    obs_noise: float = 0.0
    obs_leg_angle: bool = False
    leg_trim: float | None = None

    # actuator mapping
    wheel_tau: float = 7.0        # N*m
    hip_tau: float = 20.0         # N*m
    leg_force_nominal: float = 98.0   # N per leg, supports ~20 kg
    leg_force_scale: float = 150.0
    # residual RL around a hand-tuned balance prior
    use_base: bool = True
    res_wheel: float = 7.0        # N*m
    res_hip: float = 15.0         # N*m
    res_leg: float = 100.0        # N
    wheel_ff: float = 50.0        # rad/s per m/s, full-model feed-forward
    wheel_action_scale: float = 1.0  # 800 Hz loop calibration
    init_vx_frac: float = 0.0        # start episodes at this fraction of cmd vx
    tau_wheel_max: float = 5.6
    pitch_ref: float = 0.0
    pitch_damp_kp: float = 0.0
    pitch_damp_kd: float = 0.0
    leg_angle_ref_blend: float = 0.0

    # command ranges
    cmd_vx: tuple[float, float] = (0.0, 0.3)
    cmd_yaw: tuple[float, float] = (0.0, 0.2)
    cmd_height: tuple[float, float] = (0.18, 0.22)

    # termination
    min_height: float = 0.15
    max_roll: float = 0.6
    max_pitch: float = 0.7

    # reward scales
    w_alive: float = 0.5
    w_vx: float = 3.0
    w_yaw: float = 0.5
    w_height: float = 0.3
    w_upright: float = 0.5
    w_att: float = 3.0
    w_leg: float = 3.0
    att_sigma: float = 0.01
    leg_sigma: float = 0.01
    w_action_rate: float = 0.01
    w_joint_vel: float = 0.0005
    termination_penalty: float = 0.0
    vx_sigma: float = 0.15
    yaw_sigma: float = 0.15
    ref_path: str | None = None
    w_ref_vx: float = 5.0
    w_ref_h: float = 1.0
    w_ref_leg: float = 3.0
    w_ref_pitch: float = 0.0
    ref_vx_sigma: float = 0.05
    ref_h_sigma: float = 0.0025
    ref_leg_sigma: float = 0.1
    ref_pitch_sigma: float = 0.01
    w_h_quad: float = 0.0
    height_ff: bool = False
    tau_leg_max: float = 20.0
    height_kp: float = 0.0
    height_ki: float = 0.0
    height_kd: float = 0.0
    height_i_clamp: float = 0.03
    leg_angle_rate: float = 0.0
    height_slew: float = 0.0
    cmd_resample_steps: int = 0
    cmd_ramp: float = 0.0
    w_spin_drift: float = 0.0
    w_spin_pos: float = 0.0
    spin_prob: float = 0.0
    mode_bit: bool = False
    mode_spin_prob: float = 0.5
    mode_precision_prob: float = 0.0
    wheel_speed_kp: float = 0.0
    wheel_speed_ki: float = 0.0
    wheel_speed_alpha: float = 0.0
    wheel_yaw_kp: float = 0.0
    wheel_yaw_ki: float = 0.0
    spin_yaw_max: float = 0.8
    leg_len_res: float = 0.0
    yaw_sweep_amp: float = 0.0
    yaw_sweep_period: float = 2.0
    vx_sweep_amp: float = 0.0
    vx_sweep_period: float = 3.0
    height_lock: bool = False
    leg_kp: float = 60.0
    leg_kd: float = 2.0
    gas_torque: float = 0.0
    w_leg_quad: float = 0.0
    w_leg_rate: float = 0.0
    w_start_att: float = 0.0
    w_yaw_quad: float = 0.0
    w_speed_floor: float = 0.0
    w_diff_reg: float = 0.0
    w_wheel_quad: float = 0.0
    w_neg_vx: float = 0.0
    w_vx_over: float = 0.0
    w_vx_quad: float = 0.0
    w_over_turn: float = 0.0
    w_pitch_quad: float = 0.0

    # convenience
    @property
    def control_dt(self) -> float:
        return self.sim_dt * self.frame_skip

    @property
    def max_episode_steps(self) -> int:
        return int(round(self.episode_s / self.control_dt))


@dataclass
class PpoCfg:
    num_steps_per_env: int = 24
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    clip_param: float = 0.2
    entropy_coef: float = 0.02
    value_loss_coef: float = 1.0
    max_grad_norm: float = 1.0
    learning_rate: float = 3.0e-4
    desired_kl: float = 0.01
    hidden_dims: tuple[int, ...] = (512, 256, 128)
    init_noise_std: float = 0.3


@dataclass
class TrainCfg:
    seed: int = 1
    max_iterations: int = 2000
    save_interval: int = 50
    curriculum: bool = True
    log_interval: int = 1
    out_dir: str = str(ROOT / "runs")
    experiment: str = "wheelbipe_flat"
    resume: str | None = None
    reset_std: bool = False
    tensorboard: bool = False
    full: bool = False
    cmd_curriculum: bool = False
    speed_curriculum: bool = False
    speed_max: float = 4.0
    reward_scale: float = 1.0
    reward_clip: float = 0.0
    value_huber: bool = False
    freeze_actor_hidden: bool = False
    env: EnvCfg = field(default_factory=EnvCfg)
    ppo: PpoCfg = field(default_factory=PpoCfg)
