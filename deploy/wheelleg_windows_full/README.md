# Full-fidelity wheel-leg policy — Windows CPU player

This is the **correct 37-body / five-bar** model, not the VMC single-link
simplification.

- Physics: `wheelbipe_full_train.xml` — 37 bodies, 6 `<connect>` closed chains,
  real STL collision meshes for rear1/rear2/front1–4/spring1–2.
- Display: `wheelbipeV14_2.xml` — full 37-link visual meshes, so the five-bar
  linkage is visible in the MuJoCo window.
- Policy: `policy.onnx` — 28-dim observation, 6-dim action:
  4 leg position targets (rear1/front1, scale 0.5) + 2 wheel velocity targets
  (scale 10 rad/s).
- PD: legs kp=60 / kd=2 / effort 40; wheels kd=0.2 / effort 5.

## Install (Windows)

```bat
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bat
python play_full_cpu.py --vx 0.3
```

- Mouse: rotate / pan / zoom the full 37-link five-bar model.
- Close the window to stop.
- Other commands:

```bat
python play_full_cpu.py --vx 0.2 --yaw 0.0 --height 0.20
python play_full_cpu.py --headless --steps 100
```

## Notes

- The policy is trained on MJWarp/MUSA with the same model and 28-dim obs;
  this player uses CPU MuJoCo + ONNX Runtime for the Windows GUI.
- The current policy is a first full-model result: it can drive around
  0.3–0.45 m/s, but command tracking/steering still needs tuning.
- Real-robot deployment still needs the onboard runtime and the five-bar VMC
  mapping; this package is for simulation visualization.
