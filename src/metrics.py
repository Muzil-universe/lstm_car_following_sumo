"""Per-feature evaluation metrics and simple baselines (physical units)."""

from __future__ import annotations

import numpy as np

TARGET_NAMES = ["position_m", "speed_mps", "accel_mps2", "jerk_mps3"]


def per_feature_metrics(y_true, y_pred, names=TARGET_NAMES):
    """MAE / RMSE / R^2 per target channel.

    ``y_true`` and ``y_pred``: (n, horizon, n_targets) arrays in physical
    units. Returns {name: {"mae":…, "rmse":…, "r2":…}}.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch {y_true.shape} vs {y_pred.shape}")
    out = {}
    for j, name in enumerate(names):
        t = y_true[:, :, j].ravel()
        p = y_pred[:, :, j].ravel()
        err = p - t
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((t - t.mean()) ** 2))
        out[name] = {
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        }
    return out


def constant_velocity_baseline(last_position, last_speed, pred_horizon=10,
                               dt=0.1):
    """Naive physics baseline: keep last speed, zero accel/jerk.

    Position advances linearly from the last known position. This is the
    sanity bar any learned model must clear, especially for position.
    """
    last_position = np.asarray(last_position, dtype=np.float64)
    last_speed = np.asarray(last_speed, dtype=np.float64)
    steps = np.arange(1, pred_horizon + 1) * dt          # (horizon,)
    pos = last_position[:, None] + last_speed[:, None] * steps[None, :]
    speed = np.repeat(last_speed[:, None], pred_horizon, axis=1)
    zeros = np.zeros_like(pos)
    return np.stack([pos, speed, zeros, zeros], axis=-1)


def comparison_markdown(results, names=TARGET_NAMES):
    """Render {model_name: per_feature_metrics} as a Markdown table."""
    header = "| Model | " + " | ".join(
        f"{n} MAE | {n} RMSE" for n in names) + " |"
    sep = "|" + "---|" * (1 + 2 * len(names))
    lines = [header, sep]
    for model, metrics in results.items():
        cells = [model]
        for n in names:
            cells.append(f"{metrics[n]['mae']:.4f}")
            cells.append(f"{metrics[n]['rmse']:.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
