"""Model shape / displacement-reconstruction tests (no dataset or GPU)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.models import (AttentionBiLSTMCarFollowing,
                        OriginalLSTMCarFollowing, predict_physical,
                        reconstruct_positions)


def test_original_output_shape():
    model = OriginalLSTMCarFollowing().eval()
    x = torch.randn(3, 50, 6)
    with torch.no_grad():
        assert model(x).shape == (3, 10, 4)


def test_improved_output_and_attention_shapes():
    model = AttentionBiLSTMCarFollowing().eval()
    x = torch.randn(3, 50, 6)
    with torch.no_grad():
        y, weights = model(x, return_attention=True)
    assert y.shape == (3, 10, 4)
    assert weights.shape == (3, 50)
    # attention weights are a distribution over timesteps
    assert torch.allclose(weights.sum(dim=1), torch.ones(3), atol=1e-5)
    assert (weights >= 0).all()


def test_reconstruct_positions_monotonic_for_positive_displacement():
    last = torch.tensor([100.0, 250.0])
    disp = torch.full((2, 10), 1.2)          # ~12 m/s at 10 Hz
    pos = reconstruct_positions(last, disp)
    assert pos.shape == (2, 10)
    assert torch.allclose(pos[:, 0], last + 1.2)
    assert (pos[:, 1:] > pos[:, :-1]).all()  # strictly increasing
    assert torch.allclose(pos[:, -1], last + 12.0)


def test_displacement_prediction_starts_at_last_known_position():
    """Regression test for the ~15 m absolute-position offset flaw."""
    model = AttentionBiLSTMCarFollowing().eval()
    x = torch.randn(2, 50, 6)
    last_position = np.array([500.0, 40.0])
    y_mean = np.array([1.0, 10.0, 0.0, 0.0])   # mean displacement 1 m/step
    y_std = np.array([0.5, 2.0, 0.5, 0.5])
    pred = predict_physical(model, x, last_position, y_mean, y_std,
                            displacement=True).numpy()
    # First predicted position must be within a few metres of the last
    # known position (one 0.1 s step of travel), not ~15 m behind it.
    assert np.all(np.abs(pred[:, 0, 0] - last_position) < 5.0)


def test_original_predict_physical_no_reconstruction():
    model = OriginalLSTMCarFollowing().eval()
    x = torch.randn(2, 50, 6)
    pred = predict_physical(model, x, np.array([0.0, 0.0]),
                            np.zeros(4), np.ones(4), displacement=False)
    assert pred.shape == (2, 10, 4)
