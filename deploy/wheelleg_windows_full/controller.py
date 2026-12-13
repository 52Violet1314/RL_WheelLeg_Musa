"""Portable wheel-leg control stack (NumPy only).

This is the code that has to run on the robot.  It contains no MuJoCo and no
PyTorch: the policy is an ONNX model, everything around it is here.

Signal chain
------------
operator (vx, yaw, height)
  -> SpeedYawGovernor          high-level PI + feed-forward, outputs policy cmd
  -> ONNX policy               30 -> 6 action
  -> leg/wheel mapping         action -> joint targets -> PD torques
  -> HeightController          height PID + five-bar IK feed-forward
  -> motor drivers

The RL policy is the low-level posture/balance controller.  No LQR is needed.
"""

from __future__ import annotations

import math

import numpy as np

# height -> (front1, rear1) joint-target feed-forward, from five-bar IK
HFF_H = np.array(
    [0.16, 0.17, 0.18, 0.19, 0.20, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.30]
)
HFF_FRONT = np.array(
    [-0.1495, -0.0838, -0.0256, 0.0270, 0.0754, 0.1206, 0.1632, 0.2037, 0.2426,
     0.2802, 0.3168, 0.3526, 0.3877, 0.4223, 0.4567]
)
HFF_REAR = np.array(
    [0.1473, 0.0829, 0.0256, -0.0263, -0.0741, -0.1187, -0.1609, -0.2012, -0.2398,
     -0.2772, -0.3136, -0.3492, -0.3842, -0.4187, -0.4529]
)

LEG_NAMES = ("left_rear1_joint", "right_rear1_joint", "left_front1_joint", "right_front1_joint")
WHEEL_NAMES = ("left_wheel_joint", "right_wheel_joint")


def quat_to_mat(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def projected_gravity(q):
    w, x, y, z = q
    return np.array(
        [-2.0 * (x * z - w * y), -2.0 * (y * z + w * x), -(1.0 - 2.0 * (x * x + y * y))]
    )


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def body_vx(quat, vel):
    """Forward body velocity from world-frame linear velocity."""
    return float(quat_to_mat(quat)[:, 0] @ vel)


def leg_angle(quat, base_pos, wheel_pos):
    """Sagittal leg angle of each wheel relative to the base (2,)."""
    yaw = yaw_of(quat)
    cy, sy = math.cos(yaw), math.sin(yaw)
    out = []
    for pos in wheel_pos:
        v = np.asarray(pos) - np.asarray(base_pos)
        vx = cy * v[0] + sy * v[1]
        vz = v[2]
        out.append(math.atan2(-vx, -vz))
    return np.array(out, dtype=np.float32)


class SpeedYawGovernor:
    """High-level speed / yaw-rate loop around the RL policy.

    The policy's open-loop speed gain is roughly 1.45, so the feed-forward
    command is target / 1.45.  The PI terms remove the remaining error without
    fighting the policy's balance loop.
    """

    def __init__(
        self,
        kp_v=1.0,
        ki_v=1.0,
        kp_y=0.3,
        ki_y=5.0,
        dt=0.02,
        v_ff=1.0 / 1.45,
        yaw_ff=1.0,
        v_min=-0.1,
        v_max=0.5,
        yaw_max=0.9,
        i_v_clamp=0.2,
        i_y_clamp=0.3,
    ):
        self.kp_v, self.ki_v = kp_v, ki_v
        self.kp_y, self.ki_y = kp_y, ki_y
        self.dt, self.v_ff, self.yaw_ff = dt, v_ff, yaw_ff
        self.v_min, self.v_max, self.yaw_max = v_min, v_max, yaw_max
        self.i_v_clamp, self.i_y_clamp = i_v_clamp, i_y_clamp
        self.reset()

    def reset(self):
        self.iv = 0.0
        self.iy = 0.0

    def step(self, vx_target, yaw_target, vx, wz):
        ev = vx_target - vx
        ey = yaw_target - wz
        self.iv = float(np.clip(self.iv + ev * self.dt, -self.i_v_clamp, self.i_v_clamp))
        self.iy = float(np.clip(self.iy + ey * self.dt, -self.i_y_clamp, self.i_y_clamp))
        vx_cmd = float(
            np.clip(self.v_ff * vx_target + self.kp_v * ev + self.ki_v * self.iv,
                    self.v_min, self.v_max)
        )
        yaw_cmd = float(
            np.clip(self.yaw_ff * yaw_target + self.kp_y * ey + self.ki_y * self.iy,
                    -self.yaw_max, self.yaw_max)
        )
        return vx_cmd, yaw_cmd


class HeightController:
    """Height PID + IK feed-forward, outputs s = half(front - rear)."""

    def __init__(self, kp=5.0, ki=2.0, kd=1.0, i_clamp=0.08, s_min=-0.6, s_max=0.6):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.i_clamp, self.s_min, self.s_max = i_clamp, s_min, s_max
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0

    def step(self, height_cmd, height_meas, dt):
        h = float(np.clip(height_cmd, HFF_H[0], HFF_H[-1]))
        front = float(np.interp(h, HFF_H, HFF_FRONT))
        rear = float(np.interp(h, HFF_H, HFF_REAR))
        error = height_cmd - height_meas
        self.integral = float(np.clip(self.integral + error * dt, -self.i_clamp, self.i_clamp))
        deriv = (error - self.prev_error) / dt
        self.prev_error = error
        s = 0.5 * (front - rear) + self.kp * error + self.ki * self.integral + self.kd * deriv
        return float(np.clip(s, self.s_min, self.s_max))


def leg_targets(action, s):
    """Policy action (6,) + height s -> four leg position targets.

    Order matches LEG_NAMES: left_rear1, right_rear1, left_front1, right_front1.
    """
    raw = 0.5 * np.asarray(action[:4], dtype=np.float32)
    ang_l = 0.5 * (raw[2] + raw[0])
    ang_r = 0.5 * (raw[3] + raw[1])
    return np.array([-s + ang_l, -s + ang_r, s + ang_l, s + ang_r], dtype=np.float32)


def leg_torques(targets, q, dq, kp=60.0, kd=2.0, tau_max=20.0):
    tau = kp * (np.asarray(targets) - np.asarray(q)) - kd * np.asarray(dq)
    return np.clip(tau, -tau_max, tau_max).astype(np.float32)


def wheel_torques(action, wheel_vel, kd=0.2, tau_max=5.6, wheel_ff=0.0, cmd_vx=0.0,
                  action_scale=1.0):
    target = 10.0 * action_scale * np.asarray(action[4:6], dtype=np.float32) + wheel_ff * cmd_vx
    target = np.clip(target, -100.0, 100.0)
    tau = kd * (target - np.asarray(wheel_vel))
    return np.clip(tau, -tau_max, tau_max).astype(np.float32)


def build_observation(
    cmd_vx,
    cmd_yaw,
    height_cmd,
    quat,
    angvel,
    joint_pos,
    joint_vel,
    prev_action,
    leg_ang_error,
):
    """30-d observation, exactly the order used in wheelleg_rl/full_env.py.

    joint_pos / joint_vel: 6 values (4 leg + 2 wheel), raw joint velocity.
    leg_ang_error: 2 values, measured sagittal leg angle minus trim.
    """
    obs = np.concatenate(
        [
            np.array([cmd_vx, 0.0, cmd_yaw], dtype=np.float32),
            np.array([height_cmd * 5.0], dtype=np.float32),
            np.asarray(angvel, dtype=np.float32),
            projected_gravity(quat).astype(np.float32),
            np.asarray(joint_pos, dtype=np.float32),
            np.asarray(joint_vel[:4], dtype=np.float32) * 0.1,
            np.asarray(joint_vel[4:], dtype=np.float32) * 0.1,
            np.asarray(prev_action, dtype=np.float32),
            np.asarray(leg_ang_error, dtype=np.float32),
        ]
    )
    return obs.astype(np.float32)
