#!/usr/bin/env python3
"""Behavior cloning of the LQR teacher into a 29->6 actor."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]


def mlp(in_dim, hidden, out_dim):
    layers = []
    last = in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ELU()]
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "runs" / "bc_lqr" / "demos.npz"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "bc_lqr" / "actor.pt"))
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    d = np.load(args.data)
    obs = torch.from_numpy(d["obs"]).float()
    act = torch.from_numpy(d["act"]).float()
    in_dim = int(obs.shape[1])
    episode = d["episode"]
    print("samples", len(obs), "obs", obs.shape, "act", act.shape)

    # split by episode to avoid leakage
    val_eps = set(np.unique(episode)[::5].tolist())
    val_mask = np.isin(episode, list(val_eps))
    train_mask = ~val_mask
    train_ds = TensorDataset(obs[train_mask], act[train_mask])
    val_x, val_y = obs[val_mask].to(args.device), act[val_mask].to(args.device)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=False)

    actor = mlp(in_dim, (512, 256, 128), 6).to(args.device)
    opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.MSELoss()

    best = 1e9
    for epoch in range(1, args.epochs + 1):
        actor.train()
        total = 0.0
        n = 0
        for x, y in loader:
            x, y = x.to(args.device), y.to(args.device)
            pred = actor(x)
            loss = loss_fn(pred, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
            n += len(x)
        sched.step()
        actor.eval()
        with torch.no_grad():
            val = loss_fn(actor(val_x), val_y).item()
        if val < best:
            best = val
            torch.save(
                {"actor": actor.state_dict(), "obs_dim": in_dim, "act_dim": 6, "val_mse": val},
                args.out,
            )
        if epoch % 20 == 0 or epoch == 1:
            print(f"epoch {epoch:4d} train={total / max(1, n):.5f} val={val:.5f} best={best:.5f}")
    print("saved", args.out, "best val", best)


if __name__ == "__main__":
    main()
