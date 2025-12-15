from typing import Optional, Sequence
import numpy as np
import torch

from cs285.networks.policies import MLPPolicyPG
from cs285.networks.critics import ValueCritic
from cs285.infrastructure import pytorch_util as ptu
from torch import nn


class PGAgent(nn.Module):
    def __init__(
        self,
        ob_dim: int,
        ac_dim: int,
        discrete: bool,
        n_layers: int,
        layer_size: int,
        gamma: float,
        learning_rate: float,
        use_baseline: bool,
        use_reward_to_go: bool,
        baseline_learning_rate: Optional[float],
        baseline_gradient_steps: Optional[int],
        gae_lambda: Optional[float],
        normalize_advantages: bool,
    ):
        super().__init__()

        self.actor = MLPPolicyPG(
            ac_dim, ob_dim, discrete, n_layers, layer_size, learning_rate
        )

        if use_baseline:
            self.critic = ValueCritic(
                ob_dim, n_layers, layer_size, baseline_learning_rate
            )
            self.baseline_gradient_steps = baseline_gradient_steps
        else:
            self.critic = None

        self.gamma = gamma
        self.use_reward_to_go = use_reward_to_go
        self.gae_lambda = gae_lambda
        self.normalize_advantages = normalize_advantages

    def update(
        self,
        obs: Sequence[np.ndarray],
        actions: Sequence[np.ndarray],
        rewards: Sequence[np.ndarray],
        terminals: Sequence[np.ndarray],
    ) -> dict:
        # step 1
        q_values: Sequence[np.ndarray] = self._calculate_q_vals(rewards)

        # TODO: flatten
        obs = np.concatenate(obs, axis=0)
        actions = np.concatenate(actions, axis=0)
        rewards = np.concatenate(rewards, axis=0)
        terminals = np.concatenate(terminals, axis=0)
        q_values = np.concatenate(q_values, axis=0)

        # step 2
        advantages: np.ndarray = self._estimate_advantage(
            obs, rewards, q_values, terminals
        )

        # step 3: policy update
        # TODO
        info: dict = self.actor.update(obs, actions, advantages)
        if info is None:
            info = {}

        # step 4: baseline update
        if self.critic is not None:
            # TODO
            critic_infos = []
            for _ in range(int(self.baseline_gradient_steps)): #在同一批数据上多走几次，比直接提高lr更稳定
                step_info = self.critic.update(obs, q_values)
                if step_info is not None:
                    critic_infos.append(step_info)

            critic_info: dict = {}
            if len(critic_infos) > 0:
                # average numeric entries if possible, otherwise keep last
                keys = critic_infos[-1].keys()
                for k in keys:
                    vals = [ci[k] for ci in critic_infos if k in ci]
                    try:
                        critic_info[k] = float(np.mean(vals))
                    except Exception:
                        critic_info[k] = vals[-1]

            info.update(critic_info)

        return info

    def _calculate_q_vals(self, rewards: Sequence[np.ndarray]) -> Sequence[np.ndarray]:
        if not self.use_reward_to_go:
            q_values = [self._discounted_return(r) for r in rewards]
        else:
            # TODO
            q_values = [self._discounted_reward_to_go(r) for r in rewards]

        return q_values

    def _estimate_advantage(
        self,
        obs: np.ndarray,
        rewards: np.ndarray,
        q_values: np.ndarray,
        terminals: np.ndarray,
    ) -> np.ndarray:
        if self.critic is None:
            # TODO
            advantages = q_values.copy()
        else:
            # TODO: baseline values
            with torch.no_grad():
                values_t = self.critic(ptu.from_numpy(obs))
            values = ptu.to_numpy(values_t).reshape(-1)
            assert values.shape == q_values.shape

            if self.gae_lambda is None:
                # TODO
                advantages = q_values - values
            else:
                # TODO: GAE
                batch_size = obs.shape[0]

                values = np.append(values, [0.0]) #先补一个dummy的V_T+1
                advantages = np.zeros(batch_size + 1, dtype=np.float64)

                for i in reversed(range(batch_size)):
                    nonterminal = 1.0 - float(terminals[i]) # terminals标志位1代表终结
                    delta = rewards[i] + self.gamma * values[i + 1] * nonterminal - values[i]
                    advantages[i] = delta + self.gamma * self.gae_lambda * advantages[i + 1] * nonterminal

                advantages = advantages[:-1].astype(np.float32)

        # TODO: normalize advantages
        if self.normalize_advantages:
            adv_mean = np.mean(advantages)
            adv_std = np.std(advantages)
            advantages = (advantages - adv_mean) / (adv_std + 1e-8)

        return advantages

    def _discounted_return(self, rewards: Sequence[float]) -> Sequence[float]:
        r = np.asarray(rewards)
        if r.size == 0:
            return r

        discounts = np.power(self.gamma, np.arange(r.shape[0], dtype=np.float64))
        discounted_sum = float(np.dot(r.astype(np.float64, copy=False), discounts))
        return np.full(r.shape, discounted_sum, dtype=r.dtype)

    def _discounted_reward_to_go(self, rewards: Sequence[float]) -> Sequence[float]:
        # TODO
        r = np.asarray(rewards)
        if r.size == 0:
            return r

        rtg = np.zeros_like(r, dtype=np.float64)
        running = 0.0
        for t in reversed(range(r.shape[0])):
            running = float(r[t]) + self.gamma * running
            rtg[t] = running
        return rtg.astype(r.dtype, copy=False)
    # def _discounted_reward_to_go(self, rewards: Sequence[float]) -> Sequence[float]:
    #     """
    #     Helper function which takes a list of rewards {r_0, r_1, ..., r_t', ... r_T} and returns a list where the entry
    #     in each index t' is sum_{t'=t}^T gamma^(t'-t) * r_{t'}.
    #     """
    #     n = len(rewards)
    #     discounted_rewards_to_go = [0] * n

    #     for t in range(n):
    #         reward_to_go = 0
    #         for t_prime in range(t, n):
    #             reward_to_go += self.gamma ** (t_prime - t) * rewards[t_prime]
    #         discounted_rewards_to_go[t] = reward_to_go

    #     return discounted_rewards_to_go