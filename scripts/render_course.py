#!/usr/bin/env python3
"""Drive a planned course (straight / S-curve) with pure pursuit and render it.

The low-level policy tracks (vx, yaw_rate, height); this script supplies those
commands from a path follower and draws the route as floor markings plus a
top-down mini-map inset, so the tracking is easy to inspect.

    python scripts/render_course.py --ckpt runs/full_v37/model_100.pt \
        --course s --out release/course_s.mp4 --speed 0.15 --lookahead 0.5
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

import imageio.v2 as iio
import numpy as np
import torch
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from wheelleg_rl.config import EnvCfg, PpoCfg
from wheelleg_rl.env import _quat_from_euler
from wheelleg_rl.full_env import FullWheelbipeEnv
from wheelleg_rl.ppo import ActorCritic


def yaw_of(q) -> float:
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def build_path(course: str):
    if course == "straight":
        x = np.linspace(0.0, 2.4, 241)
        y = np.zeros_like(x)
    elif course == "s":
        x = np.linspace(0.0, 2.5, 251)
        y = 0.35 * np.sin(2.0 * math.pi * x / 2.5)
    else:  # mixed: short straight + S + straight
        x1 = np.linspace(0.0, 0.8, 81)
        x2 = np.linspace(0.8, 3.2, 241)
        x = np.concatenate([x1, x2])
        y = np.concatenate([np.zeros_like(x1), 0.35 * np.sin(2.0 * math.pi * (x2 - 0.8) / 2.4)])
    pts = np.stack([x, y], axis=1)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return pts, s


def route_xml(src: str, pts: np.ndarray, tmpdir: Path) -> str:
    """Copy the render XML and add floor markings along the route."""
    txt = Path(src).read_text()
    marks = []
    step = 4
    for i in range(0, len(pts) - step, step):
        p0 = pts[i]
        p1 = pts[min(i + step, len(pts) - 1)]
        mid = 0.5 * (p0 + p1)
        dx, dy = p1 - p0
        yaw = math.atan2(dy, dx)
        length = max(0.02, math.hypot(dx, dy))
        marks.append(
            f'    <geom type="box" size="{length/2:.4f} 0.012 0.001" '
            f'pos="{mid[0]:.4f} {mid[1]:.4f} 0.002" euler="0 0 {yaw:.4f}" '
            f'rgba="1.0 0.78 0.12 1" contype="0" conaffinity="0"/>\n'
        )
    marks.append(
        f'    <geom type="cylinder" size="0.06 0.002" pos="{pts[0,0]:.3f} {pts[0,1]:.3f} 0.003" '
        f'rgba="0.1 0.9 0.2 1" contype="0" conaffinity="0"/>\n'
    )
    marks.append(
        f'    <geom type="cylinder" size="0.07 0.002" pos="{pts[-1,0]:.3f} {pts[-1,1]:.3f} 0.003" '
        f'rgba="0.95 0.1 0.1 1" contype="0" conaffinity="0"/>\n'
    )
    txt = txt.replace("</worldbody>", "".join(marks) + "  </worldbody>")
    dst = tmpdir / ("course_" + Path(src).name)
    dst.write_text(txt)
    return str(dst)


def draw_map(frame: np.ndarray, pts: np.ndarray, s: np.ndarray, traj: list, pos, cerr: float, course: str) -> np.ndarray:
    h, w = frame.shape[:2]
    size = 200
    pad = 12
    x0, y0 = w - size - pad, h - size - pad
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im, "RGBA")
    d.rectangle([x0, y0, x0 + size, y0 + size], fill=(10, 14, 20, 210), outline=(200, 200, 200, 180))
    margin = 0.35
    minx, maxx = pts[:, 0].min() - margin, pts[:, 0].max() + margin
    miny = min(pts[:, 1].min(), -0.6) - margin
    maxy = max(pts[:, 1].max(), 0.6) + margin
    sx = (size - 16) / max(maxx - minx, 1e-6)
    sy = (size - 16) / max(maxy - miny, 1e-6)
    sc = min(sx, sy)

    def m(p):
        px = x0 + 8 + (p[0] - minx) * sc
        py = y0 + size - 8 - (p[1] - miny) * sc
        return px, py

    d.line([m(p) for p in pts[::3]], fill=(255, 200, 40, 230), width=3)
    if len(traj) > 1:
        d.line([m(p) for p in traj[::2]], fill=(80, 230, 120, 220), width=2)
    px, py = m(pos)
    d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 60, 60, 255))
    d.text((x0 + 8, y0 + 5), f"{course}  err {cerr:.2f} m", fill=(255, 255, 255, 230))
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(REPO / "runs/full_v37/model_100.pt"))
    ap.add_argument("--course", default="s", choices=["straight", "s", "mixed"])
    ap.add_argument("--speed", type=float, default=0.15)
    ap.add_argument("--lookahead", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=1100)
    ap.add_argument("--height", type=float, default=0.23)
    ap.add_argument("--height-sweep-amp", type=float, default=0.0)
    ap.add_argument("--height-sweep-period", type=float, default=4.0)
    ap.add_argument("--out", default=str(REPO / "runs/course.mp4"))
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height-px", type=int, default=360)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--wheel-ff", type=float, default=0.0)
    ap.add_argument("--gas-torque", type=float, default=15.0)
    ap.add_argument("--height-kp", type=float, default=10.0)
    ap.add_argument("--height-ki", type=float, default=3.0)
    ap.add_argument("--height-i-clamp", type=float, default=0.05)
    ap.add_argument("--leg-len-res", type=float, default=0.0)
    ap.add_argument("--device", default="musa:0")
    args = ap.parse_args()

    import mujoco

    pts, s = build_path(args.course)
    cfg = EnvCfg(nworld=1, xml=str(REPO / "assets/wheelbipe/wheelbipe_full_train.xml"), device=args.device)
    cfg.height_ff = True
    cfg.height_lock = True
    cfg.height_kp = args.height_kp
    cfg.height_ki = args.height_ki
    cfg.height_i_clamp = args.height_i_clamp
    cfg.leg_len_res = args.leg_len_res
    cfg.gas_torque = args.gas_torque
    cfg.wheel_ff = args.wheel_ff
    env = FullWheelbipeEnv(cfg)

    ck = torch.load(args.ckpt, map_location=env.device)
    policy = ActorCritic(ck["obs_dim"], ck["act_dim"], PpoCfg()).to(env.device)
    policy.load_state_dict(ck["policy"])
    policy.eval()

    obs = env.reset_all()
    # deterministic course start: IK pose for the commanded height, CoM-balanced
    h = max(float(env._pose_h[0]), min(float(env._pose_h[-1]), args.height))
    idx = int(torch.searchsorted(env._pose_h, torch.tensor(h, device=env.device)).clamp(1, env._pose_h.numel() - 1))
    h0, h1 = float(env._pose_h[idx - 1]), float(env._pose_h[idx])
    w = (h - h0) / (h1 - h0)
    ang = env._pose_ang[idx - 1] * (1 - w) + env._pose_ang[idx] * w
    env.qpos[0, env._pose_left] = ang
    env.qpos[0, env._pose_right] = ang
    env.qpos[0, 0] = 0.0
    env.qpos[0, 1] = 0.0
    env.qpos[0, 2] = h - 0.0015
    pitch0 = 0.074 + (0.23 - h) * 0.18
    env.qpos[0, 3:7] = _quat_from_euler(
        torch.tensor([0.0], device=env.device), torch.tensor([pitch0], device=env.device), torch.tensor([0.0], device=env.device)
    )[0]
    env.qvel[0] = 0.0
    env.height_i[0] = 0.0
    env.height_e_prev[0] = 0.0
    env.height_s_prev[0] = 0.5 * (env.qpos[0, env.leg_qadr[2]] - env.qpos[0, env.leg_qadr[0]])
    env.cmd[:] = torch.tensor([[args.speed, 0.0, args.height]], device=env.device)
    env._pick_ref()
    obs = env._obs()

    traj = []
    cerrs = []
    qpos_hist = []
    for _ in range(args.steps):
        x = float(env.qpos[0, 0])
        y = float(env.qpos[0, 1])
        yaw = yaw_of(env.qpos[0, 3:7].cpu().numpy())
        d = np.linalg.norm(pts - np.array([x, y]), axis=1)
        i = int(d.argmin())
        cerrs.append(float(d[i]))
        j = min(int(np.searchsorted(s, s[i] + args.lookahead)), len(pts) - 1)
        lx, ly = pts[j]
        alpha = math.atan2(ly - y, lx - x) - yaw
        alpha = (alpha + math.pi) % (2.0 * math.pi) - math.pi
        ycmd = max(-0.5, min(0.5, 2.0 * args.speed * math.sin(alpha) / args.lookahead))
        hcmd = args.height
        if args.height_sweep_amp > 0.0:
            hcmd += args.height_sweep_amp * math.sin(
                2.0 * math.pi * (_ * cfg.control_dt) / max(args.height_sweep_period, 1e-6)
            )
        env.cmd[:] = torch.tensor([[args.speed, ycmd, hcmd]], device=env.device)
        with torch.no_grad():
            action = policy(obs)[0]
        obs, rew, term, timeout = env.step(action)
        traj.append([float(env.qpos[0, 0]), float(env.qpos[0, 1])])
        qpos_hist.append(env.qpos[0].detach().cpu().numpy().copy())
        if bool(term[0]):
            break
        if np.linalg.norm(np.array([x, y]) - pts[-1]) < 0.12:
            break

    if args.no_render:
        print(f"course={args.course} speed={args.speed} steps={len(traj)} "
              f"cross-track mean={np.mean(cerrs):.3f} max={np.max(cerrs):.3f} "
              f"end=({traj[-1][0]:.2f},{traj[-1][1]:.2f}) final_dist={np.linalg.norm(np.array(traj[-1])-pts[-1]):.2f}")
        return
    render_xml = route_xml(str(REPO / "assets/wheelbipe/wheelbipeV14_2.xml"), pts, REPO / "assets" / "wheelbipe")
    render_model = mujoco.MjModel.from_xml_path(render_xml)
    try:
        os.remove(render_xml)
    except OSError:
        pass
    data = mujoco.MjData(render_model)
    if render_model.nq != env.mjm.nq:
        raise SystemExit(f"nq mismatch: render={render_model.nq} sim={env.mjm.nq}")
    renderer = mujoco.Renderer(render_model, args.height_px, args.width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.2]
    cam.distance = 1.7
    cam.azimuth = 120.0
    cam.elevation = -12.0

    frames = []
    stride = max(1, round((1.0 / args.fps) / cfg.control_dt))
    for k, q in enumerate(qpos_hist):
        if k % stride:
            continue
        data.qpos[:] = q
        mujoco.mj_forward(render_model, data)
        cam.lookat[:] = q[:3]
        renderer.update_scene(data, camera=cam)
        frame = renderer.render().copy()
        pos = (q[0], q[1])
        frame = draw_map(frame, pts, s, traj[: k + 1], pos, cerrs[min(k, len(cerrs) - 1)], args.course)
        frames.append(frame)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    iio.mimsave(out, frames, fps=args.fps, macro_block_size=1)
    print(f"saved {out} ({len(frames)} frames, course={args.course}, speed={args.speed})")
    print(f"cross-track mean={np.mean(cerrs):.3f} max={np.max(cerrs):.3f} end=({traj[-1][0]:.2f},{traj[-1][1]:.2f})")


if __name__ == "__main__":
    main()
