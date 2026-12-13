#!/usr/bin/env python3
"""Robust high-speed LQR reference collector.

Each (speed, height) case runs in its own subprocess so MuJoCo model memory
cannot accumulate.  The resulting rows are merged with the existing low-speed
reference table.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLLECT = ROOT / "scripts" / "collect_lqr_refs_multi.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "lqr_ref" / "refs_highspeed.npz"))
    ap.add_argument("--low", default=str(ROOT / "runs" / "lqr_ref" / "refs_multi.npz"))
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5])
    ap.add_argument("--heights", type=float, nargs="+", default=[0.21, 0.23, 0.25])
    ap.add_argument("--seconds", type=float, default=4.0)
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="lqr_refs_", dir="/tmp/opencode"))
    rows = []
    for height in args.heights:
        for speed in args.speeds:
            case = tmp / f"ref_{speed:.3f}_{height:.3f}.npz"
            cmd = [
                sys.executable,
                "-u",
                str(COLLECT),
                "--out",
                str(case),
                "--command-speeds",
                str(speed),
                "--base-heights",
                str(height),
                "--seconds",
                str(args.seconds),
            ]
            last = None
            for attempt in range(2):
                try:
                    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True, timeout=180)
                    last = np.load(case)
                    break
                except subprocess.CalledProcessError as exc:
                    print(f"retry {speed:.1f}/{height:.2f}: {exc.stderr[-300:]}", flush=True)
            if last is None:
                raise RuntimeError(f"failed {speed}/{height}")
            rows.append({k: last[k].copy() for k in last.files})
            print(
                f"cmd={speed:.2f} h={height:.2f} -> "
                f"vx={float(last['vx'][0]):+.3f} pitch={float(last['pitch'][0]):+.3f}",
                flush=True,
            )

    keys = ["cmd", "height_cmd", "vx", "height", "theta_l", "theta_r", "pitch", "roll"]
    merged = {k: np.concatenate([np.asarray(r[k]) for r in rows]) for k in keys}
    if Path(args.low).exists():
        low = np.load(args.low)
        for k in keys:
            merged[k] = np.concatenate([np.asarray(low[k]), merged[k]])
    # Reject obviously bad teacher rows before they enter the reward.
    good = np.isfinite(merged["vx"]) & (np.abs(merged["pitch"]) < 0.2)
    if not bool(good.all()):
        print("dropping", int((~good).sum()), "bad rows", flush=True)
        for k in keys:
            merged[k] = merged[k][good]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **merged)
    copy = ROOT / "release" / "lqr_refs_highspeed.npz"
    np.savez(copy, **merged)
    print(f"saved {out} rows={len(merged['cmd'])} copy={copy}", flush=True)


if __name__ == "__main__":
    main()
