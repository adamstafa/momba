from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from momba.normalization import RewardNormalizer, ObservationNormalizer, DummyNormalizer
from copy import deepcopy
import gymnasium as gym

@dataclass
class AgentConfig:
    obs_dim: int
    action_dim: int
    reward_dim: int
    action_space: gym.Space
    observation_space: gym.Space
    num_envs: int
    tau: float
    gamma: float
    best_return_scale: float
    normalize_observations: bool
    normalize_rewards: bool
    alpha: float
    target_entropy: float
    preference_alignment_regularization: bool
    envelope: bool
    envelope_samples: int
    envelope_concentration: float

@dataclass
class BinsConfig:
    num_bins: int = 101
    min_v: float = -5.0
    max_v: float = 5.0

@dataclass
class AgentNets:
    policy: nn.Module
    qf1: nn.Module
    qf2: nn.Module
    q_dim: int
    vector_values: bool
    distributional: bool


class MombaAgent(nn.Module):
    def __init__(self, nets: AgentNets, agent_config: AgentConfig, bins_config: BinsConfig):
        super().__init__()
        self.obs_dim = agent_config.obs_dim
        self.action_dim = agent_config.action_dim
        self.reward_dim = agent_config.reward_dim
        self.q_dim = nets.q_dim
        self.vector_values = nets.vector_values
        self.distributional = nets.distributional
        self.tau = agent_config.tau
        self.gamma = agent_config.gamma
        self.num_bins = bins_config.num_bins
        self.min_v = bins_config.min_v
        self.max_v = bins_config.max_v
        self.register_buffer("bin_values", torch.linspace(start=self.min_v, end=self.max_v, steps=self.num_bins).reshape(1, -1))

        self.register_buffer("action_scale", torch.tensor((agent_config.action_space.high - agent_config.action_space.low) / 2.0, dtype=torch.float32))
        self.register_buffer("action_bias", torch.tensor((agent_config.action_space.high + agent_config.action_space.low) / 2.0, dtype=torch.float32))

        self.policy = nets.policy
        self.qf1 = nets.qf1
        self.qf2 = nets.qf2
        self.qf1_target = deepcopy(self.qf1)
        self.qf2_target = deepcopy(self.qf2)

        best_return_scale = torch.full((agent_config.reward_dim,), agent_config.best_return_scale)
        self.reward_normalizer = RewardNormalizer(agent_config.gamma, best_return_scale, agent_config.num_envs, agent_config.reward_dim) if agent_config.normalize_rewards else DummyNormalizer()
        self.observation_normalizer = ObservationNormalizer(agent_config.observation_space.shape) if agent_config.normalize_observations else DummyNormalizer()

        self.target_entropy = agent_config.target_entropy
        self.log_alpha = nn.Parameter(torch.tensor(math.log(agent_config.alpha), requires_grad=True))

        self.preference_alignment_regularization = agent_config.preference_alignment_regularization
        self.envelope = agent_config.envelope
        self.envelope_samples = agent_config.envelope_samples
        self.envelope_concentration = agent_config.envelope_concentration
        if self.envelope or self.preference_alignment_regularization:
            assert self.vector_values, "preference alignment regularization and envelope updates require vector Q-values"

    def get_action(self, x, w):
        mean, log_std = self.policy(x, w)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()  # for reparameterization trick (mean + std * N(0,1))
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        # Enforcing Action Bound
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean

    @torch.no_grad()
    def soft_update_params(self):
        for param, target_param in zip(self.qf1.parameters(), self.qf1_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        for param, target_param in zip(self.qf2.parameters(), self.qf2_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    @torch.no_grad()
    def normalize_weights(self):
        self.policy.normalize_weights()
        self.qf1.normalize_weights()
        self.qf2.normalize_weights()

    # Helpers for implementing the scalarized and vectorized critic.
    # The scalarized critic scalarizes the rewards first and then predicts scalarized reward.
    # The vector critic predicts vector values and scalarizes them afterwards.
    def transform_rewards(self, rewards, preferences):
        if self.vector_values:
            return rewards
        else:
            return (rewards * preferences).sum(dim=-1, keepdim=True)
    
    def transform_q_values(self, q_values, preferences):
        if self.vector_values:
            return (q_values * preferences).sum(dim=-1, keepdim=True)
        else:
            return q_values

    def get_q_values(self, observations, actions, preferences):
        q1, _ = self.qf1(observations, actions, preferences)
        q2, _ = self.qf2(observations, actions, preferences)
        q1_sc = self.transform_q_values(q1, preferences)
        q2_sc = self.transform_q_values(q2, preferences)
        min_idx = torch.argmin(torch.stack([q1_sc, q2_sc], dim=0), dim=0).squeeze()
        min_q = torch.gather(torch.stack([q1, q2], dim=0), 0, min_idx.unsqueeze(0).unsqueeze(-1).expand(1, -1, self.q_dim)).squeeze(0)
        return min_q

    def _get_envelope_preferences(self, observations, preferences):
        batch_size = observations.shape[0]
        observations = observations.unsqueeze(1).expand(-1, self.envelope_samples, -1).reshape(batch_size * self.envelope_samples, -1)
        preferences = preferences.unsqueeze(1).expand(-1, self.envelope_samples, -1).reshape(batch_size * self.envelope_samples, -1)
        new_preferences = torch.distributions.Dirichlet(preferences * self.envelope_concentration).sample()
        _, _, mean_actions = self.get_action(observations, new_preferences)
        q_values = self.get_q_values(observations, mean_actions, new_preferences)
        scalarized_q_values = self.transform_q_values(q_values, preferences)
        if self.preference_alignment_regularization:
            similarity = torch.cosine_similarity(q_values, preferences, dim=-1).clamp_min(0.5)
            scalarized_q_values = scalarized_q_values * similarity.unsqueeze(1)
        scalarized_q_values = scalarized_q_values.reshape(batch_size, self.envelope_samples)
        best_indices = scalarized_q_values.argmax(dim=1).view(-1, 1, 1).expand(-1, 1, self.q_dim)
        best_preferences = new_preferences.reshape(batch_size, self.envelope_samples, -1).gather(1, best_indices).squeeze(1)
        return best_preferences

    def actor_loss(self, observations, preferences):
        critic_preferences = self._get_envelope_preferences(observations,preferences) if self.envelope else preferences
        actions, log_probs, _ = self.get_action(observations, preferences)
        q_values = self.get_q_values(observations, actions, critic_preferences)
        scalarized_q_values = self.transform_q_values(q_values, preferences)
        if self.preference_alignment_regularization:
            similarity = torch.cosine_similarity(q_values, preferences, dim=-1).clamp_min(0.5)
            scalarized_q_values = scalarized_q_values * similarity.unsqueeze(1)
        loss = ((self.alpha() * log_probs) - scalarized_q_values).mean()
        return loss
    
    def mse_critic_loss(self, observations, actions, next_observations, rewards, dones, preferences):
        with torch.no_grad():
            rewards = self.transform_rewards(rewards, preferences)
            next_actions, next_state_log_pi, _ = self.get_action(next_observations, preferences)
            q_stack = torch.stack([self.qf1_target(next_observations, next_actions, preferences)[0], self.qf2_target(next_observations, next_actions, preferences)[0]], dim=0)
            scalarized_q_stack = (q_stack * preferences.unsqueeze(0)).sum(dim=-1)
            idx = torch.argmin(scalarized_q_stack, dim=0, keepdim=True)
            idx = idx.unsqueeze(-1).expand(1, q_stack.size(1), self.q_dim)
            next_state_q = q_stack.gather(0, idx).squeeze(0) - self.alpha() * next_state_log_pi
            qf_target = rewards + ~dones.unsqueeze(-1) * self.gamma * next_state_q

        qf1_a_values, _ = self.qf1(observations, actions, preferences)
        qf2_a_values, _ = self.qf2(observations, actions, preferences)

        qf1_loss = F.mse_loss(qf1_a_values, qf_target)
        qf2_loss = F.mse_loss(qf2_a_values, qf_target)
        qf_loss = qf1_loss + qf2_loss

        return qf_loss
    
    def _project_distribution(self, log_probs, bin_values):
        b = (bin_values - self.min_v) / ((self.max_v - self.min_v) / (self.num_bins - 1))
        l = torch.floor(b).long()
        l_mask = F.one_hot(l, self.num_bins)
        u = torch.ceil(b).long()
        u_mask = F.one_hot(u, self.num_bins)

        _target_probs = torch.exp(log_probs)
        m_l = (_target_probs * (u + (l == u) - b)).unsqueeze(-1)
        m_u = (_target_probs * (b - l)).unsqueeze(-1)

        target_probs = torch.sum(m_l * l_mask + m_u * u_mask, dim=2)
        return target_probs

    @torch.no_grad()
    def _compute_targets_distribution(self, next_observations, rewards, dones, preferences):
        rewards = self.transform_rewards(rewards, preferences)
        next_state_actions, next_state_log_pi, _ = self.get_action(next_observations, preferences)
        qf1_next_target, qf1_target_log_prob = self.qf1_target(next_observations, next_state_actions, preferences)
        qf2_next_target, qf2_target_log_prob = self.qf2_target(next_observations, next_state_actions, preferences)
        qf1_next_target_sc = self.transform_q_values(qf1_next_target, preferences)
        qf2_next_target_sc = self.transform_q_values(qf2_next_target, preferences)

        q_stack = torch.stack([qf1_next_target_sc, qf2_next_target_sc], dim=0)
        log_prob_stack = torch.stack([qf1_target_log_prob, qf2_target_log_prob], dim=0)
        idx_shape = (1, log_prob_stack.size(1), log_prob_stack.size(2), log_prob_stack.size(3))
        idx = q_stack.argmin(0).unsqueeze(0).unsqueeze(-1).expand(*idx_shape)
        target_log_probs = log_prob_stack.gather(0, idx).squeeze(0)

        next_state_values = self.bin_values - self.alpha() * next_state_log_pi
        target_bin_values = rewards.unsqueeze(-1) + self.gamma * next_state_values.unsqueeze(1) * ~dones.reshape((-1, 1, 1))
        target_bin_values.clip_(self.min_v, self.max_v)
        target_probs = self._project_distribution(target_log_probs, target_bin_values)
        return target_probs

    def distributional_critic_loss(self, observations, actions, next_observations, rewards, dones, preferences):
        target_probs = self._compute_targets_distribution(next_observations, rewards, dones, preferences)

        qf1_a_values, qf1_log_probs = self.qf1(observations, actions, preferences)
        qf2_a_values, qf2_log_probs = self.qf2(observations, actions, preferences)

        # cross-entropy loss
        qf1_loss = -torch.mean(torch.sum(target_probs * qf1_log_probs, dim=(1, 2)))
        qf2_loss = -torch.mean(torch.sum(target_probs * qf2_log_probs, dim=(1, 2)))
        qf_loss = qf1_loss + qf2_loss

        return qf_loss

    def critic_loss(self, observations, actions, next_observations, rewards, dones, preferences):
        if self.distributional:
            return self.distributional_critic_loss(observations, actions, next_observations, rewards, dones, preferences)
        else:
            return self.mse_critic_loss(observations, actions, next_observations, rewards, dones, preferences)

    def alpha_loss(self, observations, preferences):
        with torch.no_grad():
            _, log_pi, _ = self.get_action(observations, preferences)
        alpha_loss = (-self.log_alpha.exp() * (log_pi + self.target_entropy)).mean()
        actor_entropy = -log_pi.mean()
        return alpha_loss, actor_entropy
    
    def alpha(self):
        return self.reward_normalizer(self.log_alpha.detach().exp()).mean()
