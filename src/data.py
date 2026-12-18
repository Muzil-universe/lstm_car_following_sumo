"""Dataset loading and sequence creation.

Dataset: paired car-following trajectories processed from the Waymo Open
Dataset (Hu et al., Mendeley Data, DOI 10.17632/wfn2c3437n.3), file
``all_segment_paired_car_following_trajectory(position-based, speed-based,
processed).csv``. Expected columns include ``segment_id``,
``follower_id``, ``leader_id``, ``local_time``, ``length`` and the
``processed_*`` trajectory columns used by the original notebook.

Method follows the original training notebook (pair-based 70/15/15 split
so no car-following pair leaks across splits, StandardScaler
normalization, 0.1/99.9 percentile outlier clipping), with two hygiene
fixes: clipping bounds and scalers are fitted on the training split only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = ["processed_position", "processed_speed", "processed_accer",
                "processed_jerk", "length", "local_time"]
TARGET_COLS = ["processed_position", "processed_speed",
               "processed_accer", "processed_jerk"]
ID_COLS = ["segment_id", "follower_id", "leader_id"]


def load_dataset(path):
    """Read the paired car-following CSV and add a ``cf_pair`` id column."""
    df = pd.read_csv(path)
    missing = [c for c in ID_COLS + FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset {path} is missing columns: {missing}")
    df["cf_pair"] = (df["segment_id"].astype(str) + "_" +
                     df["follower_id"].astype(str) + "_" +
                     df["leader_id"].astype(str))
    return df


def split_pairs(df, seed=42, fractions=(0.70, 0.15, 0.15)):
    """Split car-following pairs (not rows) into train/val/test frames."""
    pairs = np.array(sorted(df["cf_pair"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(pairs)
    n = len(pairs)
    n_train = int(n * fractions[0])
    n_val = int(n * fractions[1])
    groups = {"train": set(pairs[:n_train]),
              "val": set(pairs[n_train:n_train + n_val]),
              "test": set(pairs[n_train + n_val:])}
    return {k: df[df["cf_pair"].isin(v)] for k, v in groups.items()}, groups


def fit_clip_bounds(train_df, cols, lo=0.001, hi=0.999):
    return {c: (train_df[c].quantile(lo), train_df[c].quantile(hi))
            for c in cols}


def apply_clip(df, bounds):
    df = df.copy()
    for c, (lo, hi) in bounds.items():
        df[c] = df[c].clip(lo, hi)
    return df


def create_sequences(df, seq_length=50, pred_horizon=10, stride=1):
    """Overlapping input/target windows per car-following pair.

    Returns dict with ``X`` (n, seq, 6) physical inputs, ``y`` (n, horizon,
    4) physical targets, and ``last_position`` / ``last_speed`` (n,) taken
    from the final input step (needed for displacement reconstruction and
    the constant-velocity baseline).
    """
    xs, ys, last_pos, last_speed = [], [], [], []
    for _, pair in df.groupby("cf_pair", sort=False):
        pair = pair.sort_values("local_time")
        feats = pair[FEATURE_COLS].to_numpy(dtype=np.float64)
        targs = pair[TARGET_COLS].to_numpy(dtype=np.float64)
        span = seq_length + pred_horizon
        for i in range(0, len(pair) - span + 1, stride):
            xs.append(feats[i:i + seq_length])
            ys.append(targs[i + seq_length:i + span])
            last_pos.append(feats[i + seq_length - 1, 0])
            last_speed.append(feats[i + seq_length - 1, 1])
    if not xs:
        raise ValueError("No sequences could be created; pairs shorter "
                         f"than {seq_length + pred_horizon} steps?")
    return {"X": np.asarray(xs), "y": np.asarray(ys),
            "last_position": np.asarray(last_pos),
            "last_speed": np.asarray(last_speed)}


def to_displacement_targets(y, last_position):
    """Replace absolute-position channel with per-step displacement."""
    y = y.copy()
    prev = np.concatenate([last_position[:, None], y[:, :-1, 0]], axis=1)
    y[:, :, 0] = y[:, :, 0] - prev
    return y


def prepare(path, seq_length=50, pred_horizon=10, stride=1, seed=42):
    """Full pipeline: load, split, clip, sequence, scale.

    Returns (splits, scalers) where each split dict holds normalized
    ``X`` plus physical ``y``, ``last_position`` and ``last_speed``;
    scalers holds the fitted ``scaler_X`` and both target scalers
    (``scaler_y_abs`` for the original model, ``scaler_y_disp`` for the
    improved displacement model), all fitted on the training split only.
    """
    df = load_dataset(path)
    frames, _ = split_pairs(df, seed=seed)
    bounds = fit_clip_bounds(frames["train"], FEATURE_COLS)
    frames = {k: apply_clip(v, bounds) for k, v in frames.items()}
    splits = {k: create_sequences(v, seq_length, pred_horizon, stride)
              for k, v in frames.items()}

    scaler_x = StandardScaler().fit(
        splits["train"]["X"].reshape(-1, len(FEATURE_COLS)))
    y_train = splits["train"]["y"]
    scaler_y_abs = StandardScaler().fit(y_train.reshape(-1, len(TARGET_COLS)))
    y_train_disp = to_displacement_targets(
        y_train, splits["train"]["last_position"])
    scaler_y_disp = StandardScaler().fit(
        y_train_disp.reshape(-1, len(TARGET_COLS)))

    for s in splits.values():
        s["X"] = scaler_x.transform(
            s["X"].reshape(-1, len(FEATURE_COLS))).reshape(s["X"].shape)
    scalers = {"scaler_X": scaler_x, "scaler_y_abs": scaler_y_abs,
               "scaler_y_disp": scaler_y_disp, "clip_bounds": bounds}
    return splits, scalers


def normalize_targets(y, last_position, scaler, displacement=False):
    if displacement:
        y = to_displacement_targets(y, last_position)
    return scaler.transform(y.reshape(-1, y.shape[-1])).reshape(y.shape)
