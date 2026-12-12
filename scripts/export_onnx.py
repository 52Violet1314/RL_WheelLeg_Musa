#!/usr/bin/env python3
"""Export an ActorCritic checkpoint to ONNX (deterministic actor mean).

Example:
    PYTHONPATH=. .venv/bin/python scripts/export_onnx.py \
        runs/full_v50/model_100.pt deploy/wheelleg_windows_full/policy_v50.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from wheelleg_rl.config import PpoCfg
from wheelleg_rl.ppo import ActorCritic


class MeanActor(nn.Module):
    def __init__(self, policy: ActorCritic):
        super().__init__()
        self.policy = policy

    def forward(self, obs):
        return self.policy.actor(obs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    policy = ActorCritic(ck["obs_dim"], ck["act_dim"], PpoCfg())
    policy.load_state_dict(ck["policy"])
    policy.eval()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = MeanActor(policy).eval()
    dummy = torch.zeros(1, ck["obs_dim"])
    torch.onnx.export(
        model,
        dummy,
        str(out),
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(
        f"exported {out} obs={ck['obs_dim']} act={ck['act_dim']} "
        f"iter={ck.get('iter')} size={out.stat().st_size}"
    )


if __name__ == "__main__":
    main()
