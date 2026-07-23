import math
from architectures.simba_v2 import SimbaV2Actor, SimbaV2Critic
from architectures.mlp import MLPActor, MLPCritic
from momba.agent import AgentNets, AgentConfig, BinsConfig

class SimbaBuilder():
    def __init__(
            self,
            agent_config: AgentConfig,
            distributional: bool,
            vectorized: bool,
            bins_config: BinsConfig,
            concat_embedder: bool,
            concat_hidden: bool,
            film_embedder: bool,
            film_hidden: bool,
            normalize_features: bool,
            actor_hidden_dim: int,
            actor_blocks: int,
            critic_hidden_dim: int,
            critic_blocks: int):
        self.distributional = distributional
        self.vectorized = vectorized
        self.q_dim = agent_config.reward_dim if self.vectorized else 1
        self.agent_config = agent_config
        self.concat_embedder = concat_embedder
        self.concat_hidden = concat_hidden
        self.film_embedder = film_embedder
        self.film_hidden = film_hidden
        self.normalize_features = normalize_features
        self.actor_hidden_dim = actor_hidden_dim
        self.actor_blocks = actor_blocks
        self.critic_hidden_dim = critic_hidden_dim
        self.critic_blocks = critic_blocks
        self.bins_config = bins_config

    def _make_policy_net(self):
        net = SimbaV2Actor(
            num_blocks = self.actor_blocks,
            hidden_dim = self.actor_hidden_dim,
            obs_dim = self.agent_config.obs_dim,
            action_dim = self.agent_config.action_dim,
            reward_dim = self.agent_config.reward_dim,
            scaler_init = math.sqrt(2 / self.actor_hidden_dim),
            scaler_scale = math.sqrt(2 / self.actor_hidden_dim),
            alpha_init = 1 / (self.actor_blocks + 1),
            alpha_scale = 1 / math.sqrt(self.actor_hidden_dim),
            c_shift = 3.0,
            concat_embedder = self.concat_embedder,
            concat_hidden = self.concat_hidden,
            film_embedder = self.film_embedder,
            film_hidden = self.film_hidden,
            normalize_features = self.normalize_features,
        )
        net.normalize_weights()
        return net

    def _make_q_net(self):
        net = SimbaV2Critic(
            obs_dim = self.agent_config.obs_dim,
            action_dim = self.agent_config.action_dim,
            reward_dim = self.agent_config.reward_dim,
            output_dim = self.q_dim,
            hidden_dim = self.critic_hidden_dim,
            num_blocks = self.critic_blocks,
            scaler_init = math.sqrt(2 / self.critic_hidden_dim),
            scaler_scale = math.sqrt(2 / self.critic_hidden_dim),
            alpha_init = 1 / (self.critic_blocks + 1),
            alpha_scale = 1 / math.sqrt(self.critic_hidden_dim),
            c_shift = 3.0,
            num_bins = self.bins_config.num_bins,
            min_v = self.bins_config.min_v,
            max_v = self.bins_config.max_v,
            concat_embedder = self.concat_embedder,
            concat_hidden = self.concat_hidden,
            film_embedder = self.film_embedder,
            film_hidden = self.film_hidden,
            normalize_features = self.normalize_features,
            distributional = self.distributional
        )
        net.normalize_weights()
        return net

    def build(self):
        nets = AgentNets(self._make_policy_net(), self._make_q_net(), self._make_q_net(), self.q_dim, vector_values = self.vectorized, distributional = self.distributional)
        return nets
    

class MLPBuilder():
    def __init__(
            self,
            agent_config: AgentConfig,
            distributional: bool,
            vectorized: bool,
            bins_config: BinsConfig,
            actor_hidden_dim: int = 256,
            actor_layers: int = 2,
            critic_hidden_dim: int = 256,
            critic_layers: int = 2):
        self.distributional = distributional
        self.vectorized = vectorized
        self.q_dim = agent_config.reward_dim if self.vectorized else 1
        self.agent_config = agent_config
        self.bins_config = bins_config
        self.actor_hidden_dim = actor_hidden_dim
        self.actor_layers = actor_layers
        self.critic_hidden_dim = critic_hidden_dim
        self.critic_layers = critic_layers

    def _make_policy_net(self):
        return MLPActor(
            obs_dim = self.agent_config.obs_dim,
            action_dim = self.agent_config.action_dim,
            reward_dim = self.agent_config.reward_dim,
            hidden_dim = self.actor_hidden_dim,
            hidden_layers= self.actor_layers
        )

    def _make_q_net(self):
        return MLPCritic(
            obs_dim = self.agent_config.obs_dim,
            action_dim = self.agent_config.action_dim,
            reward_dim = self.agent_config.reward_dim,
            output_dim = self.q_dim,
            num_bins = self.bins_config.num_bins,
            min_v = self.bins_config.min_v,
            max_v = self.bins_config.max_v,
            distributional = self.distributional,
            hidden_dim = self.critic_hidden_dim,
            hidden_layers = self.critic_layers
        )

    def build(self):
        nets = AgentNets(self._make_policy_net(), self._make_q_net(), self._make_q_net(), self.q_dim, vector_values = self.vectorized, distributional = self.distributional)
        return nets
