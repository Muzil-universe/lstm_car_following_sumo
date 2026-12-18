"""Car-following sequence models.

Original model
--------------
``OriginalLSTMCarFollowing`` is a faithful re-implementation of the
architecture from ``LSTM_Car_Following_Training.ipynb`` by the original
author, Faizan Rasool (MIT License; see ../LICENSE). It is kept unchanged
in structure so the improved model can be compared against it fairly.
It predicts *absolute* position/speed/acceleration/jerk for the next
``pred_horizon`` steps.

Improved model (this fork)
--------------------------
``AttentionBiLSTMCarFollowing`` adds two changes:

1. **Attention over timesteps.** Instead of using only the last Bi-LSTM
   output, an additive (Bahdanau-style) attention layer learns a weight
   for every input timestep and forms a context vector. This follows the
   direction of recent spatio-temporal attention work on car-following
   and trajectory prediction.
2. **Displacement-based position prediction.** Verification of the
   original ONNX model (19 Dec 2026) showed predicted absolute positions
   sitting ~15 m behind the last known position and zig-zagging
   non-monotonically, while speed/acceleration predictions were sane.
   Absolute position varies widely across trajectories, so it is a hard
   regression target. The improved model therefore predicts the
   *per-step displacement* (position change in each 0.1 s step) in
   channel 0, and absolute position is reconstructed as
   ``last_known_position + cumsum(displacements)``. With positive
   displacements the reconstructed trajectory is monotonic by
   construction and always starts from the vehicle's actual position.

Both models consume normalized inputs of shape
``(batch, seq_length, n_features)`` and emit normalized outputs of shape
``(batch, pred_horizon, n_targets)``. For the improved model, channel 0
of the output is normalized displacement; use :func:`predict_physical`
to convert either model's output back to physical units.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = [
    "OriginalLSTMCarFollowing",
    "LSTMCarFollowing",
    "AttentionBiLSTMCarFollowing",
    "reconstruct_positions",
    "predict_physical",
]


class OriginalLSTMCarFollowing(nn.Module):
    """Original two-layer Bi-LSTM (Faizan Rasool), absolute-position head."""

    def __init__(self, n_features=6, seq_length=50, pred_horizon=10,
                 n_targets=4, hidden_size=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.pred_horizon = pred_horizon
        self.n_targets = n_targets

        self.lstm1 = nn.LSTM(input_size=n_features, hidden_size=hidden_size,
                             num_layers=1, batch_first=True,
                             bidirectional=True, dropout=0)
        self.dropout1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(input_size=hidden_size * 2,
                             hidden_size=hidden_size // 2,
                             num_layers=1, batch_first=True,
                             bidirectional=True, dropout=0)
        self.dropout2 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.dropout3 = nn.Dropout(dropout * 0.7)
        self.fc2 = nn.Linear(64, pred_horizon * n_targets)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        out, _ = self.lstm2(out)
        out = self.dropout2(out)
        out = out[:, -1, :]                      # last timestep only
        out = self.dropout3(self.relu(self.fc1(out)))
        out = self.fc2(out)
        return out.view(-1, self.pred_horizon, self.n_targets)


# Backwards-compatible name matching the original notebook.
LSTMCarFollowing = OriginalLSTMCarFollowing


class AdditiveAttention(nn.Module):
    """Bahdanau-style attention pooling over the time axis."""

    def __init__(self, hidden_dim, attn_dim=64):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h):
        """h: (batch, seq, hidden_dim) -> (context, weights)."""
        scores = self.score(torch.tanh(self.proj(h))).squeeze(-1)
        weights = torch.softmax(scores, dim=1)          # (batch, seq)
        context = torch.bmm(weights.unsqueeze(1), h).squeeze(1)
        return context, weights


class AttentionBiLSTMCarFollowing(nn.Module):
    """Bi-LSTM + timestep attention + displacement position head.

    Channel 0 of the output is the (normalized) per-step displacement;
    channels 1..3 are normalized speed, acceleration and jerk, exactly
    as in the original target layout.
    """

    def __init__(self, n_features=6, seq_length=50, pred_horizon=10,
                 n_targets=4, hidden_size=128, dropout=0.3, attn_dim=64):
        super().__init__()
        self.hidden_size = hidden_size
        self.pred_horizon = pred_horizon
        self.n_targets = n_targets

        self.lstm1 = nn.LSTM(input_size=n_features, hidden_size=hidden_size,
                             num_layers=1, batch_first=True,
                             bidirectional=True, dropout=0)
        self.dropout1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(input_size=hidden_size * 2,
                             hidden_size=hidden_size // 2,
                             num_layers=1, batch_first=True,
                             bidirectional=True, dropout=0)
        self.dropout2 = nn.Dropout(dropout)
        # lstm2 output dim = (hidden_size // 2) * 2 = hidden_size
        self.attention = AdditiveAttention(hidden_size, attn_dim)
        # context (attention) + last hidden state
        self.fc1 = nn.Linear(hidden_size * 2, 64)
        self.relu = nn.ReLU()
        self.dropout3 = nn.Dropout(dropout * 0.7)
        self.fc2 = nn.Linear(64, pred_horizon * n_targets)

    def forward(self, x, return_attention=False):
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        out, _ = self.lstm2(out)
        out = self.dropout2(out)
        context, weights = self.attention(out)
        combined = torch.cat([context, out[:, -1, :]], dim=-1)
        y = self.dropout3(self.relu(self.fc1(combined)))
        y = self.fc2(y).view(-1, self.pred_horizon, self.n_targets)
        if return_attention:
            return y, weights
        return y


def reconstruct_positions(last_position, displacements):
    """Absolute positions from per-step displacements.

    ``last_position``: (batch,) tensor of last known positions (metres).
    ``displacements``: (batch, horizon) per-step position changes.
    Returns (batch, horizon) positions, monotonic wherever the
    displacements are positive.
    """
    return last_position.unsqueeze(1) + torch.cumsum(displacements, dim=1)


@torch.no_grad()
def predict_physical(model, x_norm, last_position, y_mean, y_std,
                     displacement=False):
    """Run a model and return predictions in physical units.

    ``y_mean`` / ``y_std`` are the target scaler statistics used in
    training (for the improved model, channel 0 statistics describe
    displacement, not absolute position). ``last_position`` is the last
    known position per sequence, in metres. Returns a
    (batch, horizon, 4) tensor [position, speed, accel, jerk].
    """
    model.eval()
    y = model(x_norm)
    mean = torch.as_tensor(y_mean, dtype=y.dtype, device=y.device)
    std = torch.as_tensor(y_std, dtype=y.dtype, device=y.device)
    y = y * std + mean
    if displacement:
        y = y.clone()
        y[:, :, 0] = reconstruct_positions(
            torch.as_tensor(last_position, dtype=y.dtype, device=y.device),
            y[:, :, 0])
    return y
