#!/usr/bin/env python3
"""Roll out a checkpoint and render it headlessly.

Works over plain SSH / JupyterLab: MuJoCo Warp simulates on MUSA, while the
recorded qpos trajectory is replayed on CPU MuJoCo with OSMesa, so no X server
or desktop is needed.

Examples
--------
Record an mp4 (view it in the JupyterLab file browser)::

    python scripts/render_play.py --ckpt runs/base_v2/last.pt --out play.mp4

Stream live into a notebook cell (select the venv kernel first)::

    %run scripts/render_play.py --ckpt runs/base_v2/last.pt --live --steps 0

``--steps 0`` keeps going until you press the stop button / Ctrl-C.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time

# Must be set before `import mujoco` (CPU renderer used only for replay).
os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def _overlay(img: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]]) -> np.ndarray:
    """Draw a small HUD on an RGB frame."""
    from PIL import Image, ImageDraw, ImageFont

    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im)
    size = max(12, im.width // 40)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    step = size + 8
    for i, (text, color) in enumerate(lines):
        xy = (10, 10 + i * step)
        draw.text(xy, text, fill=(0, 0, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        draw.text(xy, text, fill=color, font=font)
    return np.asarray(im)


def _png_bytes(img: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def _quat_from_z(vec: np.ndarray) -> np.ndarray:
    """Quaternion (w, x, y, z) rotating +Z onto ``vec``."""
    n = float(np.linalg.norm(vec))
    if n < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    v = vec / n
    c = float(v[2])
    if c > 1.0 - 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if c < -1.0 + 1e-9:
        return np.array([0.0, 1.0, 0.0, 0.0])
    axis = np.cross([0.0, 0.0, 1.0], v)
    s = np.sqrt(2.0 * (1.0 + c))
    return np.array([0.5 * s, axis[0] / s, axis[1] / s, axis[2] / s])


def _leg_capsules(model) -> list[tuple[int, int, int]]:
    import mujoco

    out = []
    for side in ("left", "right"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_leg_vis")
        hip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_leg")
        wheel = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wheel")
        if min(gid, hip, wheel) >= 0:
            out.append((gid, hip, wheel))
    return out


def _update_leg_capsules(model, data, legs: list[tuple[int, int, int]]) -> None:
    """Resize/move the visual leg capsules between each hip and wheel."""
    for gid, hip, wheel in legs:
        a = data.xpos[hip]
        b = data.xpos[wheel]
        vec = b - a
        length = float(np.linalg.norm(vec))
        if length < 1e-6:
            continue
        model.geom_pos[gid] = 0.5 * (a + b)
        model.geom_quat[gid] = _quat_from_z(vec)
        model.geom_size[gid, 0] = 0.018
        model.geom_size[gid, 1] = 0.5 * length


def _in_notebook() -> bool:
    try:
        get_ipython = sys.modules["IPython"].get_ipython  # type: ignore[attr-defined]
    except KeyError:
        return False
    return get_ipython() is not None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None, help="mp4/gif path; omit for live-only/no video")
    ap.add_argument("--live", action="store_true", help="stream frames into the current notebook cell")
    ap.add_argument("--steps", type=int, default=1000, help="control steps to simulate (50 Hz; 0 = infinite)")
    ap.add_argument("--vx", type=float, default=0.5, help="forward speed command, m/s")
    ap.add_argument("--yaw", type=float, default=0.0, help="yaw-rate command, rad/s")
    ap.add_argument("--height", type=float, default=0.185, help="leg-height command, m")
    ap.add_argument("--fps", type=float, default=25.0, help="output / live frame rate")
    ap.add_argument("--stride", type=int, default=None, help="control steps per rendered frame (default: real time)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height-px", type=int, default=360)
    ap.add_argument("--device", default="musa:0")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sim-xml", default=None, help="MJCF used for the Warp simulation (default: EnvCfg.xml)")
    ap.add_argument(
        "--render-xml",
        default=None,
        help="MJCF used for replay/rendering (default: assets/wheelbipe/wheelbipe_render.xml)",
    )
    ap.add_argument("--no-graph", action="store_true", help="disable the MUSA graph capture")
    ap.add_argument("--follow", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cam-distance", type=float, default=1.45)
    ap.add_argument("--cam-azimuth", type=float, default=120.0)
    ap.add_argument("--cam-elevation", type=float, default=-12.0)
    ap.add_argument("--stop-on-fall", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--hud", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--linkage",
        action="store_true",
        help="with --render-xml wheelbipe_lqr.xml, animate the six-bar visual linkage",
    )
    args = ap.parse_args()

    import mujoco
    import torch

    try:
        import torch_musa  # noqa: F401  (registers the MUSA backend)
    except ImportError:
        pass

    from wheelleg_rl.config import EnvCfg, PpoCfg
    from wheelleg_rl.env import WheelbipeEnv
    from wheelleg_rl.ppo import ActorCritic

    torch.manual_seed(args.seed)
    if hasattr(torch, "musa"):
        torch.musa.manual_seed(args.seed)

    width = max(2, args.width - args.width % 2)
    height = max(2, args.height_px - args.height_px % 2)
    if (width, height) != (args.width, args.height_px):
        print(f"[render] even-sized frames: {width}x{height}")

    cfg = EnvCfg(nworld=1, device=args.device)
    if args.sim_xml:
        cfg.xml = args.sim_xml
    cfg.cmd_vx = (args.vx, args.vx)
    cfg.cmd_yaw = (args.yaw, args.yaw)
    cfg.cmd_height = (args.height, args.height)
    cfg.use_graph = not args.no_graph
    env = WheelbipeEnv(cfg)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    policy = ActorCritic(ckpt["obs_dim"], ckpt["act_dim"], PpoCfg()).to(env.device)
    policy.load_state_dict(ckpt["policy"])
    policy.eval()

    control_dt = cfg.control_dt
    stride = args.stride or max(1, round((1.0 / args.fps) / control_dt))
    fps = 1.0 / (control_dt * stride)
    n_steps = args.steps if args.steps > 0 else 10**9

    # CPU model + renderer for replay.  The training XML has no visual meshes,
    # so prefer the visual lqr model when its STL files are available.
    render_xml = args.render_xml
    if render_xml is None:
        visual = os.path.join(REPO, "assets", "wheelbipe", "wheelbipe_render.xml")
        render_xml = visual if os.path.isfile(visual) else cfg.xml
    try:
        render_model = mujoco.MjModel.from_xml_path(render_xml)
    except Exception as exc:  # missing STL files, etc.
        print(f"[render] cannot load {render_xml}: {exc}\n[render] falling back to {cfg.xml}")
        render_xml = cfg.xml
        render_model = mujoco.MjModel.from_xml_path(render_xml)
    print(f"[render] sim={cfg.xml}\n[render] replay={render_xml}")
    if render_model.nq != env.mjm.nq:
        print(f"[render] warning: {render_xml} has nq={render_model.nq}, sim has nq={env.mjm.nq}")
    legs = _leg_capsules(render_model)
    linkage = None
    slide_joints = {}
    if args.linkage:
        try:
            src = os.path.join(REPO, "wheelleg_src", "MuJoCo_WheeledLeg")
            if src not in sys.path:
                sys.path.insert(0, src)
            from linkage_kinematics import LinkageVisuals

            linkage = LinkageVisuals(render_model)
            if not linkage.enabled:
                print("[render] linkage meshes not found in the render model; disabling --linkage")
                linkage = None
            else:
                slide_joints = {
                    side: mujoco.mj_name2id(render_model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_legslide_joint")
                    for side in ("left", "right")
                }
                print("[render] six-bar visual linkage enabled")
        except Exception as exc:
            print(f"[render] cannot enable --linkage: {exc}")
    replay = mujoco.MjData(render_model)
    cam = mujoco.MjvCamera()
    cam.distance = args.cam_distance
    cam.azimuth = args.cam_azimuth
    cam.elevation = args.cam_elevation
    renderer = mujoco.Renderer(render_model, height=height, width=width)

    live = args.live
    handle = None
    if live:
        if not _in_notebook():
            raise SystemExit("--live must be run inside a Jupyter/IPython cell")
        from IPython.display import Image as IPyImage
        from IPython.display import display

        handle = display(IPyImage(data=_png_bytes(np.zeros((height, width, 3), np.uint8))), display_id=True)

    writer = None
    frames: list[np.ndarray] = []
    if args.out:
        import imageio.v2 as iio

        out_dir = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(out_dir, exist_ok=True)
        if args.out.lower().endswith(".gif"):
            pass  # collected below and written with mimsave
        else:
            writer = iio.get_writer(args.out, fps=fps, codec="libx264", quality=8, macro_block_size=None)

    obs = env.reset_all()
    t0 = time.time()
    rendered = 0
    falls = 0
    try:
        for t in range(n_steps):
            with torch.no_grad():
                mean, _, _ = policy(obs)
            obs, rew, term, timeout = env.step(mean.clamp(-1, 1))

            if t % stride == 0:
                qpos = env.qpos[0].detach().cpu().numpy().copy()
                vx = float(env.qvel[0, 0].item())
                h = float(qpos[2])
                r = float(rew[0].item())

                if render_model.nq == len(qpos):
                    replay.qpos[:] = qpos
                    mujoco.mj_forward(render_model, replay)
                    if linkage is not None:
                        linkage.update(replay, slide_joints)
                        mujoco.mj_forward(render_model, replay)
                    elif legs:
                        _update_leg_capsules(render_model, replay, legs)
                        mujoco.mj_forward(render_model, replay)
                if args.follow:
                    cam.lookat[:] = qpos[:3] + np.array([0.0, 0.0, -0.05])
                else:
                    cam.lookat[:] = [0.1, 0.0, 0.18]
                renderer.update_scene(replay, cam)
                img = renderer.render()

                if args.hud:
                    t_sec = t * control_dt
                    img = _overlay(
                        img,
                        [
                            (f"t={t_sec:5.2f}s  step {t}/{args.steps or 'inf'}", (255, 255, 255)),
                            (f"vx cmd {args.vx:+.2f}   act {vx:+.2f} m/s", (120, 220, 255)),
                            (f"height {h:.3f} m   rew {r:+.2f}", (180, 255, 180)),
                        ],
                    )

                if live and handle is not None:
                    handle.update(IPyImage(data=_png_bytes(img)))
                if writer is not None:
                    writer.append_data(img)
                elif args.out and args.out.lower().endswith(".gif"):
                    frames.append(img)
                rendered += 1

            done = term | timeout
            if bool(term[0]):
                falls += 1
                if args.stop_on_fall:
                    print(f"[render] fall detected at step {t} ({t * control_dt:.2f}s), stopping")
                    break
                obs = env.reset_done(done)
            elif bool(timeout[0]):
                obs = env.reset_done(done)

            if t % 100 == 0:
                print(
                    f"[render] t={t:4d} h={float(env.qpos[0, 2]):.3f} "
                    f"vx={float(env.qvel[0, 0]):+.2f} rew={float(rew[0]):+.2f}"
                )
    except KeyboardInterrupt:
        print("\n[render] interrupted")
    finally:
        if writer is not None:
            writer.close()
        renderer.close()
        dt = time.time() - t0
        print(f"[render] {rendered} frames in {dt:.1f}s ({rendered / max(dt, 1e-6):.1f} fps render), falls={falls}")

    if frames:
        import imageio.v2 as iio

        print(f"[render] writing {len(frames)} frames to {args.out} ...")
        iio.mimsave(args.out, frames, duration=1.0 / fps, loop=0)
        print(f"[render] gif size {os.path.getsize(args.out) / 1e6:.1f} MB")

    if args.out:
        print(f"[render] saved {args.out}")
        if _in_notebook():
            from IPython.display import Video, display

            if args.out.lower().endswith(".mp4"):
                display(Video(args.out, embed=True, width=width))


if __name__ == "__main__":
    main()
