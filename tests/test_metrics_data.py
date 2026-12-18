"""Metrics, baseline and data-pipeline tests on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from src.data import (FEATURE_COLS, create_sequences, split_pairs,
                      to_displacement_targets)
from src.metrics import (comparison_markdown, constant_velocity_baseline,
                         per_feature_metrics)


def test_per_feature_metrics_perfect_prediction():
    y = np.random.default_rng(0).normal(size=(20, 10, 4))
    m = per_feature_metrics(y, y.copy())
    for v in m.values():
        assert v["mae"] == 0.0 and v["rmse"] == 0.0 and v["r2"] == 1.0


def test_per_feature_metrics_known_error():
    y = np.zeros((4, 10, 4))
    m = per_feature_metrics(y, y + 2.0)
    assert m["position_m"]["mae"] == 2.0
    assert m["position_m"]["rmse"] == 2.0


def test_constant_velocity_baseline():
    pred = constant_velocity_baseline([100.0], [10.0], pred_horizon=10)
    assert pred.shape == (1, 10, 4)
    assert pred[0, 0, 0] == pytest.approx(101.0)   # 10 m/s * 0.1 s
    assert pred[0, -1, 0] == pytest.approx(110.0)
    assert (pred[0, :, 1] == 10.0).all()
    assert (pred[0, :, 2:] == 0.0).all()


def test_comparison_markdown_renders():
    y = np.zeros((2, 10, 4))
    table = comparison_markdown({"m": per_feature_metrics(y, y)})
    assert "| m |" in table and "position_m MAE" in table


def _synthetic_df(n_pairs=10, steps=80):
    rows = []
    for p in range(n_pairs):
        for t in range(steps):
            rows.append({
                "segment_id": p, "follower_id": 1, "leader_id": 2,
                "cf_pair": f"{p}_1_2", "local_time": t * 0.1,
                "processed_position": p * 1000.0 + t * 1.0,
                "processed_speed": 10.0, "processed_accer": 0.0,
                "processed_jerk": 0.0, "length": 4.7,
            })
    return pd.DataFrame(rows)


def test_pair_split_has_no_leakage():
    frames, groups = split_pairs(_synthetic_df(), seed=1)
    assert groups["train"].isdisjoint(groups["val"])
    assert groups["train"].isdisjoint(groups["test"])
    assert sum(len(g) for g in groups.values()) == 10
    for name, frame in frames.items():
        assert set(frame["cf_pair"]) == groups[name]


def test_create_sequences_and_displacement_targets():
    df = _synthetic_df(n_pairs=2, steps=70)
    seq = create_sequences(df, seq_length=50, pred_horizon=10, stride=5)
    assert seq["X"].shape[1:] == (50, len(FEATURE_COLS))
    assert seq["y"].shape[1:] == (10, 4)
    # constant 1 m/step motion -> every displacement is exactly 1 m,
    # and cumsum reconstruction reproduces the absolute targets.
    y_disp = to_displacement_targets(seq["y"], seq["last_position"])
    assert np.allclose(y_disp[:, :, 0], 1.0)
    recon = seq["last_position"][:, None] + np.cumsum(y_disp[:, :, 0], axis=1)
    assert np.allclose(recon, seq["y"][:, :, 0])
