#!/usr/bin/env python3
"""Measure raw MJWarp throughput on the wheelbipe model for several world counts."""

import argparse
import time

import mujoco
import mujoco_warp as mjw
import warp as wp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", default="assets/wheelbipe/wheelbipe_train.xml")
    ap.add_argument("--device", default="musa:0")
    ap.add_argument("--worlds", type=int, nargs="+", default=[256, 1024, 2048, 4096])
    ap.add_argument("--steps", type=int, default=100)
    args = ap.parse_args()

    wp.init()
    wp.set_device(args.device)

    mjm = mujoco.MjModel.from_xml_path(args.xml)
    for nworld in args.worlds:
        m = mjw.put_model(mjm)
        d = mjw.make_data(mjm, nworld=nworld, nconmax=32, njmax=128)
        # warmup
        for _ in range(5):
            mjw.step(m, d)
        wp.synchronize()
        t0 = time.time()
        for _ in range(args.steps):
            mjw.step(m, d)
        wp.synchronize()
        dt = time.time() - t0
        print(
            f"{nworld:5d} worlds: {dt / args.steps * 1e3:7.3f} ms/step  "
            f"{nworld * args.steps / dt / 1e6:6.2f} M world-steps/s"
        )


if __name__ == "__main__":
    main()
