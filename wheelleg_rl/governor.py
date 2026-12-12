"""High-level speed / yaw-rate governor for the wheel-leg policy.

The RL policy is kept as the low-level posture/balance controller.  This
governor sits above it and adjusts the *commanded* speed and yaw rate so the
measured values track the operator target.  It removes the policy's learned
speed bias without fighting its leg/wheel balance loop.
"""

from __future__ import annotations

import torch


class SpeedYawGovernor:
    def __init__(
        self,
        kp_v: float = 1.0,
        ki_v: float = 1.0,
        kp_y: float = 0.3,
        ki_y: float = 5.0,
        dt: float = 0.02,
        v_ff: float = 1.0 / 1.45,
        yaw_ff: float = 1.0,
        v_min: float = -0.1,
        v_max: float = 0.5,
        yaw_max: float = 0.8,
        i_v_clamp: float = 0.2,
        i_y_clamp: float = 0.3,
    ):
        self.kp_v = kp_v
        self.ki_v = ki_v
        self.kp_y = kp_y
        self.ki_y = ki_y
        self.dt = dt
        self.v_ff = v_ff
        self.yaw_ff = yaw_ff
        self.v_min = v_min
        self.v_max = v_max
        self.yaw_max = yaw_max
        self.i_v_clamp = i_v_clamp
        self.i_y_clamp = i_y_clamp
        self.iv = None
        self.iy = None

    def reset(self, n: int, device):
        self.iv = torch.zeros(n, device=device)
        self.iy = torch.zeros(n, device=device)

    def step(self, cmd: torch.Tensor, vx: torch.Tensor, wz: torch.Tensor) -> torch.Tensor:
        if self.iv is None:
            self.reset(cmd.shape[0], cmd.device)
        ev = cmd[:, 0] - vx
        ey = cmd[:, 1] - wz
        self.iv = (self.iv + ev * self.dt).clamp(-self.i_v_clamp, self.i_v_clamp)
        self.iy = (self.iy + ey * self.dt).clamp(-self.i_y_clamp, self.i_y_clamp)
        out = cmd.clone()
        out[:, 0] = (self.v_ff * cmd[:, 0] + self.kp_v * ev + self.ki_v * self.iv).clamp(
            self.v_min, self.v_max
        )
        out[:, 1] = (
            self.yaw_ff * cmd[:, 1] + self.kp_y * ey + self.ki_y * self.iy
        ).clamp(-self.yaw_max, self.yaw_max)
        return out
