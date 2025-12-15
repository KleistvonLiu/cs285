import itertools
from torch import nn
from torch.nn import functional as F
from torch import optim

import numpy as np
import torch
from torch import distributions

from cs285.infrastructure import pytorch_util as ptu


class ValueCritic(nn.Module):
    """Value network, which takes an observation and outputs a value for that observation."""

    def __init__(
        self,
        ob_dim: int,
        n_layers: int,
        layer_size: int,
        learning_rate: float,
    ):
        super().__init__()

        self.network = ptu.build_mlp(
            input_size=ob_dim,
            output_size=1,
            n_layers=n_layers,
            size=layer_size,
        ).to(ptu.device)

        self.optimizer = optim.Adam(
            self.network.parameters(),
            learning_rate,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the critic.
        Returns a flat tensor of shape (batch_size,) for convenience.
        """
        values = self.network(obs)          # (B, 1)
        return values.squeeze(-1)           # (B,)

    def update(self, obs: np.ndarray, q_values: np.ndarray) -> dict:
        obs_t = ptu.from_numpy(obs)
        q_t = ptu.from_numpy(q_values)

        # Make sure target is shape (B,)
        if q_t.ndim > 1:
            q_t = q_t.squeeze(-1)

        # Predicted values: (B,)
        v_t = self.forward(obs_t)

        # MSE loss between baseline and Monte Carlo returns
        loss = F.mse_loss(v_t, q_t)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {
            "Baseline Loss": ptu.to_numpy(loss),
        }
