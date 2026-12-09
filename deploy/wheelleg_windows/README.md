# Wheel-Leg policy — Windows CPU replay

This folder runs the trained policy in a normal MuJoCo window on Windows.
It does **not** need MUSA, Warp, CUDA or PyTorch: the policy is a 29→6 MLP
exported to ONNX, and MuJoCo runs on the CPU.

## Files

```
policy.onnx              # actor network (input 29 obs, output 6 residual actions)
wheelbipe_render.xml     # 6-actuator simplified model + visual meshes
meshes_lqr/*.stl         # 37 visual meshes
play_cpu.py              # CPU sim + MuJoCo viewer + ONNX inference
requirements.txt
```

## Install (Windows)

Use Python 3.10 or 3.11:

```bat
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bat
python play_cpu.py --vx 0.2
```

- Mouse: rotate / pan / zoom the MuJoCo camera.
- Close the window to stop.
- Fixed commands:

```bat
python play_cpu.py --vx 0.0 --yaw 0.0 --height 0.20
python play_cpu.py --vx 0.15 --yaw 0.1
python play_cpu.py --headless --steps 500       # no window, terminal only
```

## Notes

- The policy is trained on `wheelbipe_lqr.xml` (2 wheels + 2 hips + 2 leg
  slides), not the full 37-body closed-chain model. It is a stable
  stand / low-speed policy; the simplified model's speed envelope is about
  0–0.3 m/s.
- The observation vector, hand-tuned balance prior and residual action
  scaling in `play_cpu.py` are copied from `wheelleg_rl/env.py`; keep them in
  sync if you retrain.
- This is a **simulation** player. Real-robot deployment still needs the
  5-bar VMC Jacobian mapping and the onboard ONNX/C++ runtime.

Model assets come from
[52Violet1314/RoboMaster_WheelLeg_Infantory](https://github.com/52Violet1314/RoboMaster_WheelLeg_Infantory)
and [scutrobotlab/wheeled-legged_RL](https://github.com/scutrobotlab/wheeled-legged_RL)
(MIT).
