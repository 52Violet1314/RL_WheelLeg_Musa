#!/usr/bin/env python3
"""Parse a training log and plot reward / episode length."""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAT = re.compile(r"\[\s*(\d+)\]\s+fps=\s*([\d.]+)\s+rew=\s*([-\d.]+)\s+len=\s*([\d.]+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows = []
    for line in args.log.read_text(errors="ignore").splitlines():
        m = PAT.search(line)
        if m:
            rows.append([float(x) for x in m.groups()])
    if not rows:
        raise SystemExit(f"no training rows in {args.log}")

    it, fps, rew, length = zip(*rows)
    out = args.out or args.log.with_suffix(".png")
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.plot(it, rew, color="tab:blue", label="episode return")
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("return", color="tab:blue")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(it, length, color="tab:orange", label="episode length")
    ax2.set_ylabel("control steps", color="tab:orange")
    ax1.set_title(f"{args.log.name}: last rew={rew[-1]:.0f}, len={length[-1]:.0f}, fps={fps[-1]:.0f}")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print(f"saved {out} ({len(rows)} points)")


if __name__ == "__main__":
    main()
