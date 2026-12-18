"""Train and compare the original and improved car-following models.

Usage (from the repository root):

    python -m src.train --data data/paired_cf_processed.csv --model both

Writes ``metrics.json`` (per-feature MAE/RMSE/R^2 on the held-out test
pairs, physical units), ``comparison.md`` and best checkpoints into
``--out-dir`` (default ``outputs/``, git-ignored). Training settings
mirror the original notebook: Adam lr 0.001, MSE loss, batch 64,
early stopping (patience 15) on validation loss, gradient clipping 1.0.

Note on ``--stride``: the original notebook used stride 1 (fully
overlapping windows). The default here is 5, which keeps CPU training
tractable while still using every car-following pair; pass ``--stride 1``
to reproduce the original sampling exactly.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import normalize_targets, prepare
from .metrics import (comparison_markdown, constant_velocity_baseline,
                      per_feature_metrics)
from .models import (AttentionBiLSTMCarFollowing, OriginalLSTMCarFollowing,
                     predict_physical)


def train_one(name, model, splits, scaler_y, displacement, args, device):
    def loader(split, shuffle):
        x = torch.tensor(splits[split]["X"], dtype=torch.float32)
        y = torch.tensor(normalize_targets(
            splits[split]["y"], splits[split]["last_position"],
            scaler_y, displacement), dtype=torch.float32)
        return DataLoader(TensorDataset(x, y), batch_size=args.batch_size,
                          shuffle=shuffle)

    train_dl, val_dl = loader("train", True), loader("val", False)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=5)
    criterion = nn.MSELoss()
    best_val, best_state, bad_epochs = float("inf"), None, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_dl:
                val_losses.append(
                    criterion(model(x.to(device)), y.to(device)).item())
        val_loss = float(np.mean(val_losses))
        sched.step(val_loss)
        print(f"[{name}] epoch {epoch}/{args.epochs} "
              f"val_loss={val_loss:.6f}", flush=True)
        if val_loss < best_val - 1e-6:
            best_val, bad_epochs = val_loss, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"[{name}] early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = os.path.join(args.out_dir, f"best_{name}.pth")
    torch.save(model.state_dict(), ckpt)

    test = splits["test"]
    preds = []
    with torch.no_grad():
        for i in range(0, len(test["X"]), 512):
            x = torch.tensor(test["X"][i:i + 512], dtype=torch.float32,
                             device=device)
            preds.append(predict_physical(
                model, x, test["last_position"][i:i + 512],
                scaler_y.mean_, scaler_y.scale_,
                displacement=displacement).cpu().numpy())
    y_pred = np.concatenate(preds)
    return {"best_val_loss": best_val, "checkpoint": ckpt,
            "test_metrics": per_feature_metrics(test["y"], y_pred)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/paired_cf_processed.csv",
                   help="paired car-following CSV path")
    p.add_argument("--model", choices=["original", "improved", "both"],
                   default="both")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--stride", type=int, default=5,
                   help="window stride (1 = original notebook sampling)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available()
                   else "cpu")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not os.path.exists(args.data) or os.path.getsize(args.data) == 0:
        raise SystemExit(f"Dataset not found or empty: {args.data}\n"
                         "Download the paired car-following CSV from "
                         "Mendeley Data DOI 10.17632/wfn2c3437n.3 first.")
    device = torch.device(args.device)
    splits, scalers = prepare(args.data, stride=args.stride, seed=args.seed)
    for k, s in splits.items():
        print(f"{k}: {len(s['X']):,} sequences")

    results = {}
    started = time.time()
    if args.model in ("original", "both"):
        results["original_bilstm"] = train_one(
            "original_bilstm",
            OriginalLSTMCarFollowing(hidden_size=args.hidden_size,
                                     dropout=args.dropout),
            splits, scalers["scaler_y_abs"], False, args, device)
    if args.model in ("improved", "both"):
        results["attention_bilstm_displacement"] = train_one(
            "attention_bilstm_displacement",
            AttentionBiLSTMCarFollowing(hidden_size=args.hidden_size,
                                        dropout=args.dropout),
            splits, scalers["scaler_y_disp"], True, args, device)

    test = splits["test"]
    baseline_pred = constant_velocity_baseline(
        test["last_position"], test["last_speed"],
        pred_horizon=test["y"].shape[1])
    results["constant_velocity_baseline"] = {
        "test_metrics": per_feature_metrics(test["y"], baseline_pred)}

    os.makedirs(args.out_dir, exist_ok=True)
    payload = {"config": vars(args), "runtime_seconds": time.time() - started,
               "results": results}
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(payload, f, indent=2)
    table = comparison_markdown(
        {k: v["test_metrics"] for k, v in results.items()})
    with open(os.path.join(args.out_dir, "comparison.md"), "w") as f:
        f.write("# Test-set comparison (physical units)\n\n" + table)
    print(table)
    print(f"Wrote {args.out_dir}/metrics.json and comparison.md")


if __name__ == "__main__":
    main()
