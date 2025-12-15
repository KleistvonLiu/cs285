import itertools
from torch import nn
from torch.nn import functional as F
from torch import optim

import numpy as np
import torch
from torch import distributions

from cs285.infrastructure import pytorch_util as ptu


class MLPPolicy(nn.Module):
    """Base MLP policy, which can take an observation and output a distribution over actions.

    This class implements `forward` and `get_action`.
    The `update` method should be implemented in subclasses.
    """

    def __init__(
        self,
        ac_dim: int,
        ob_dim: int,
        discrete: bool,
        n_layers: int,
        layer_size: int,
        learning_rate: float,
    ):
        super().__init__()

        if discrete:
            self.logits_net = ptu.build_mlp(
                input_size=ob_dim,
                output_size=ac_dim,
                n_layers=n_layers,
                size=layer_size,
            ).to(ptu.device)
            parameters = self.logits_net.parameters()
        else:
            self.mean_net = ptu.build_mlp(
                input_size=ob_dim,
                output_size=ac_dim,
                n_layers=n_layers,
                size=layer_size,
            ).to(ptu.device)
            # log std is state-independent (common in CS285)
            self.logstd = nn.Parameter(
                torch.zeros(ac_dim, dtype=torch.float32, device=ptu.device)
            )
            parameters = itertools.chain([self.logstd], self.mean_net.parameters())

        self.optimizer = optim.Adam(parameters, learning_rate)
        self.discrete = discrete

    @torch.no_grad()
    def get_action(self, obs: np.ndarray) -> np.ndarray:
        """Takes a single observation (numpy) and returns a single action (numpy)."""
        # Ensure obs has batch dimension
        if obs.ndim == 1:
            obs_b = obs[None, :]
        else:
            obs_b = obs

        obs_t = ptu.from_numpy(obs_b)
        dist = self.forward(obs_t)

        action_t = dist.sample()  # shape: (B,) for discrete, (B, ac_dim) for continuous

        action_np = ptu.to_numpy(action_t)
        # Return a single action (remove batch dim if present)
        if action_np.shape[0] == 1:
            action_np = action_np[0]

        return action_np

    def forward(self, obs: torch.FloatTensor):
        """
        Forward pass: returns a torch.distributions.Distribution over actions.
        obs is expected to have shape (batch_size, ob_dim).
        """
        if self.discrete:
            # Policy for discrete action spaces: Categorical(logits)
            logits = self.logits_net(obs)  # (B, ac_dim)
            dist = distributions.Categorical(logits=logits)
            return dist
        else:
            # Policy for continuous action spaces: diagonal Gaussian
            mean = self.mean_net(obs)  # (B, ac_dim)
            std = torch.exp(self.logstd)  # (ac_dim,)
            std = std.expand_as(mean)      # (B, ac_dim)

            # Independent makes log_prob sum across action dims -> (B,)
            dist = distributions.Independent(distributions.Normal(loc=mean, scale=std), 1)
            return dist

    def update(self, obs: np.ndarray, actions: np.ndarray, *args, **kwargs) -> dict:
        """Performs one iteration of gradient descent on the provided batch of data."""
        raise NotImplementedError


class MLPPolicyPG(MLPPolicy):
    """Policy subclass for the policy gradient algorithm."""

    def update(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        advantages: np.ndarray,
    ) -> dict:
        """Implements the policy gradient actor update."""
        obs_t = ptu.from_numpy(obs)
        adv_t = ptu.from_numpy(advantages)

        # Build distribution
        dist = self.forward(obs_t)

        # Actions must be the right dtype/shape for log_prob
        if self.discrete:
            # Many pipelines store discrete actions as float; convert to long indices
            act_t = ptu.from_numpy(actions).long()
            # Categorical expects shape (B,) of integer actions
            if act_t.ndim > 1:
                act_t = act_t.squeeze(-1)
        else:
            act_t = ptu.from_numpy(actions).float()

        logp = dist.log_prob(act_t)  # (B,)

        # Policy gradient loss: maximize E[log pi(a|s) * A] => minimize negative
        loss = -(logp * adv_t).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {
            "Actor Loss": ptu.to_numpy(loss),
        }
