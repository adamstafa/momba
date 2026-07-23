# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/sac/#sac_continuous_actionpy
import datetime
import os
from pathlib import Path
import json

os.environ["TORCHDYNAMO_INLINE_INBUILT_NN_MODULES"] = "1"

import math
import os
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Literal, List

import gymnasium as gym
import numpy as np
import torch
import torch.optim as optim
import tqdm
import tyro
import wandb
from tensordict import TensorDict
from tensordict.nn import CudaGraphModule
from torchrl.data import LazyTensorStorage, ReplayBuffer

from momba.net_builder import SimbaBuilder, MLPBuilder
from momba.agent import AgentConfig, BinsConfig, MombaAgent
from momba.preference_sampling import CAPQLPreferenceSampler, EpisodicPreferenceSampler, ExponentialPreferenceSampler, FixedPreferenceSampler
from momba.eval_utils import Evaluator

import environments


@dataclass
class Args:
    wandb_project: str = "momba"
    """the name of W&B project"""
    experiment: str = ""
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    compile: bool = True
    """whether to use torch.compile"""
    cudagraphs: bool = True
    """whether to use cudagraphs on top of compile"""

    env_id: str = "mo-walker2d-v4"
    """the environment id of the task"""
    total_timesteps: int = 1_000_000
    """total timesteps of the experiments"""
    buffer_size: int = 1_000_000
    """the replay memory buffer size"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 0.005
    """target smoothing coefficient (default: 0.005)"""
    batch_size: int = 256
    """the batch size of sample from the reply memory"""
    learning_starts: int = 5000
    """timestep to start learning"""
    policy_lr_init: float = 1e-4
    """the initial learning rate of the policy network optimizer"""
    policy_lr_final: float = 1e-4
    """the final learning rate of the policy network optimizer"""
    q_lr_init: float = 1e-4
    """the initial learning rate of the Q network network optimizer"""
    q_lr_final: float = 1e-4
    """the final learning rate of the Q network network optimizer"""
    alpha: float = 0.2
    """Entropy regularization coefficient."""
    autotune: bool = True
    """automatic tuning of the entropy coefficient"""
    alpha_lr: float = 1e-4
    """the learning rate for entropy autotuning"""
    utd: int = 1
    """update to data ratio"""

    measure_burnin: int = 3
    """number of burn-in iterations for speed measure"""
    results_dir: str = "results"
    """directory to save results"""
    capture_videos: bool = False
    """whether to capture videos of the agent performances"""
    upload_videos: bool = True
    """whether to upload videos to wandb"""
    video_episodes: int = 1
    """number of episodes to record for each preference"""
    video_preferences: int = 11
    """number of preferences to record videos for (evenly spaced)"""
    eval_period: int = 100_000
    """number of steps between policy evaluations"""
    eval_num_episodes: int = 5
    """number of episodes to average over during evaluation"""
    eval_num_preferences: int = 100
    """number of preference weights to evaluate during evaluation"""
    eval_at_start: bool = True
    """whether to evaluate policy at the start of training"""
    save_agent: bool = True
    """whether to save the final agent after training"""

    preference_sampler: Literal["episodic", "capql", "exponential", "fixed"] = "episodic"
    """method for sampling preferences during training"""
    exponential_sampler_half_time: float = 250.0
    """half time for exponential preference sampler (in number of steps)"""
    fixed_preference: List[float] | None = None
    """fixed preference vector to use when preference_sampler is set to 'fixed'"""

    architecture: Literal["simba", "mlp"] = "simba"
    """agent network architecture"""
    critic_loss: Literal["mse", "ce"] = "ce"
    """critic loss function, (ce is distributional critic)"""
    vector_values: bool = False
    """whether to train vector Q-values for each reward dimension"""
    preference_alignment_regularization: bool = False
    """whether to include PD-MORL-style cosine-similarity term to the actor loss"""
    envelope: bool = False
    """whether to use envelope-style updates"""
    envelope_samples: int = 32
    """number of samples for envelope updates"""
    envelope_concentration: float = 5.0
    """concentration parameter for envelope sampling (higher means closer to the original preference)"""

    her: bool = False
    """hindsight experience replay by preference resampling"""
    her_ratio: float = 0.8
    """ratio of HER transitions in each batch"""
    her_concentration: float = 5.0
    """concentration parameter for HER preference resampling (higher means closer to the original preference)"""

    actor_depth: int | None = None
    """number of hidden layers in actor network (auto-set to 1 for simba, 2 for mlp)"""
    actor_hidden_dim: int | None = None
    """hidden dimension of actor network (auto-set to 128 for simba, 256 for mlp)"""
    critic_depth: int = 2
    """number of hidden layers in critic network"""
    critic_hidden_dim: int = 256
    """hidden dimension of critic network"""

    normalize_weights: bool = True
    """whether to normalize network weights (Simba only)"""
    normalize_features: bool = True
    """whether to normalize feature (Simba only)"""
    normalize_observations: bool = True
    """whether to normalize observations using running statistics"""
    normalize_rewards: bool = True
    """whether to normalize rewards using running statistics"""

    concat_embedder: bool = True
    """whether to use concatenatenation conditioning in the embedder (Simba only)"""
    concat_hidden: bool = False
    """whether to use concatenatenation conditioning in the hidden layers (Simba only)"""
    film_embedder: bool = False
    """whether to use FiLM conditioning in the embedder (Simba only)"""
    film_hidden: bool = False
    """whether to use FiLM conditioning in the hidden layers (Simba only)"""

    min_v: float = -5.0
    """minimum value for distributional critic output bins"""
    max_v: float = 5.0
    """maximum value for distributional critic output bins"""
    num_bins: int = 101
    """number of bins for distributional critic"""
    best_return_scale: float = 3.0
    """target for discounted returns after normalization"""

class Trainer:
    def __init__(self, agent: MombaAgent, args: Args, device: torch.device):
        self.agent = agent
        self.args = args
        self.device = device
        self.reward_dim = agent.reward_dim

        self.rb = ReplayBuffer(storage=LazyTensorStorage(args.buffer_size, device=device))
        self.q_optimizer = optim.Adam(list(self.agent.qf1.parameters()) + list(self.agent.qf2.parameters()), lr=self.args.q_lr_init, capturable=True)
        self.policy_optimizer = optim.Adam(list(self.agent.policy.parameters()), lr=self.args.policy_lr_init, capturable=True)
        self.alpha_optimizer = optim.Adam([self.agent.log_alpha], lr=self.args.alpha_lr, capturable=True)        
        self.q_scheduler = optim.lr_scheduler.LinearLR(self.q_optimizer, 1.0, self.args.q_lr_final / self.args.q_lr_init, self.args.total_timesteps)        
        self.policy_scheduler = optim.lr_scheduler.LinearLR(self.policy_optimizer, 1.0, self.args.policy_lr_final / self.args.policy_lr_init, self.args.total_timesteps)

        self._compile()

    def _compile(self):
        if args.compile:
            self.update = torch.compile(self.update)
            self.policy = torch.compile(self.policy)
        if args.cudagraphs:
            self.update = CudaGraphModule(self.update)
            self.policy = CudaGraphModule(self.policy)

    def update_qnets(self, batch):
        qf_loss = self.agent.critic_loss(batch["observations"], batch["actions"], batch["next_observations"], batch["rewards"], batch["dones"], batch["preferences"])
        self.q_optimizer.zero_grad()
        qf_loss.backward()
        self.q_optimizer.step()
        return TensorDict(qf_loss=qf_loss.detach())

    def update_policy(self, batch):
        actor_loss = self.agent.actor_loss(batch["observations"], batch["preferences"])
        self.policy_optimizer.zero_grad()
        actor_loss.backward()
        self.policy_optimizer.step()
        return TensorDict(actor_loss=actor_loss.detach())

    def update_alpha(self, batch):
        alpha_loss, actor_entropy = self.agent.alpha_loss(batch["observations"], batch["preferences"])
        if self.args.autotune:
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
        return TensorDict(alpha_loss=alpha_loss.detach(), actor_entropy=actor_entropy.detach(), alpha=self.agent.log_alpha.detach().exp())

    @torch.no_grad()
    def update_params(self):
        if self.args.normalize_weights and self.args.architecture == "simba":
            self.agent.normalize_weights()
        self.agent.soft_update_params()

    @torch.no_grad()
    def policy(self, obs, w):
        obs = self.agent.observation_normalizer(obs)
        action, _, _ = self.agent.get_action(obs, w)
        return action

    def update(self, batch):
        out = self.update_qnets(batch)
        out.update(self.update_policy(batch))
        out.update(self.update_alpha(batch))
        self.update_params()
        return out

    def sample_batch(self) -> TensorDict:
        batch = self.rb.sample(self.args.batch_size)
        self.agent.observation_normalizer.apply_(batch["observations"])
        self.agent.observation_normalizer.apply_(batch["next_observations"])
        self.agent.reward_normalizer.apply_(batch["rewards"])
        
        if self.args.her:
            mask = torch.rand(self.args.batch_size, device=self.device) < self.args.her_ratio
            new_preferences = torch.distributions.Dirichlet(batch["preferences"] * self.args.her_concentration).sample()
            batch["preferences"] = torch.where(mask.unsqueeze(1), new_preferences, batch["preferences"])
        
        return batch

    def add_transition(self, transition: TensorDict):
        self.agent.reward_normalizer.update(transition["rewards"], transition["truncations"] | transition["dones"])
        self.agent.observation_normalizer.update(transition["observations"])
        self.rb.extend(transition)

    def train_step(self) -> TensorDict:
        for _ in range(self.args.utd):
            batch = self.sample_batch()
            out = self.update(batch)

        self.policy_scheduler.step()
        self.q_scheduler.step()

        return out

if __name__ == "__main__":
    args = tyro.cli(Args)

    if args.actor_depth is None:
        args.actor_depth = 1 if args.architecture == "simba" else 2
    if args.actor_hidden_dim is None:
        args.actor_hidden_dim = 128 if args.architecture == "simba" else 256

    run_name = f"{args.env_id}__{args.experiment}__{args.seed}"
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # WARNING: Seeding can break wandb logging! https://github.com/wandb/wandb/issues/11112
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    env = gym.make(args.env_id, render_mode=None, disable_env_checker=True)
    env.action_space.seed(args.seed)
    assert isinstance(env.action_space, gym.spaces.Box), "only continuous action space is supported"

    agent_config = AgentConfig(
        obs_dim=math.prod(env.observation_space.shape),
        action_dim=math.prod(env.action_space.shape),
        reward_dim=env.unwrapped.reward_dim,
        action_space=env.action_space,
        observation_space=env.observation_space,
        num_envs=1,
        tau=args.tau,
        gamma=args.gamma,
        best_return_scale=args.best_return_scale,
        normalize_observations=args.normalize_observations,
        normalize_rewards=args.normalize_rewards, 
        alpha=args.alpha,
        target_entropy=-math.prod(env.action_space.shape),
        preference_alignment_regularization=args.preference_alignment_regularization,
        envelope=args.envelope,
        envelope_samples=args.envelope_samples,
        envelope_concentration=args.envelope_concentration,)
    bins_config = BinsConfig(args.num_bins, args.min_v, args.max_v)

    if args.architecture == "simba":
        nets = SimbaBuilder(
            agent_config=agent_config,
            distributional=args.critic_loss == "ce",
            vectorized=args.vector_values,
            bins_config=bins_config,
            concat_embedder=args.concat_embedder,
            concat_hidden=args.concat_hidden,
            film_embedder=args.film_embedder,
            film_hidden=args.film_hidden,
            normalize_features=args.normalize_features,
            actor_hidden_dim=args.actor_hidden_dim,
            actor_blocks=args.actor_depth,
            critic_hidden_dim=args.critic_hidden_dim,
            critic_blocks=args.critic_depth).build()
    elif args.architecture == "mlp":
        nets = MLPBuilder(
            agent_config=agent_config,
            distributional=args.critic_loss == "ce",
            vectorized=args.vector_values,
            bins_config=bins_config,
            actor_hidden_dim=args.actor_hidden_dim,
            actor_layers=args.actor_depth,
            critic_hidden_dim=args.critic_hidden_dim,
            critic_layers=args.critic_depth).build()
        
    if args.preference_sampler == "episodic":
        preference_sampler = EpisodicPreferenceSampler(agent_config.reward_dim, device)
    elif args.preference_sampler == "capql":
        preference_sampler = CAPQLPreferenceSampler(agent_config.reward_dim, device)
    elif args.preference_sampler == "exponential":
        preference_sampler = ExponentialPreferenceSampler(agent_config.reward_dim, device, args.exponential_sampler_half_time)
    elif args.preference_sampler == "fixed":
        preference_sampler = FixedPreferenceSampler(agent_config.reward_dim, device, args.fixed_preference)

    agent = MombaAgent(nets, agent_config, bins_config).to(device)
    trainer = Trainer(agent, args, device)

    ref_point = np.full(agent_config.reward_dim, 0.0)
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    config=vars(args)
    config.update({
        "ref_point": ref_point.tolist(),
        "critic_params": count_parameters(agent.qf1),
        "actor_params": count_parameters(agent.policy) })

    wandb.init(
        project=args.wandb_project,
        name=f"{os.path.splitext(os.path.basename(__file__))[0]}-{run_name}",
        config=config,
        save_code=True,
    )

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = Path(args.results_dir) / args.experiment / args.env_id / f"{args.seed}_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)
    evaluator = Evaluator(
        agent,
        args.env_id,
        ref_point,
        output_dir,
        device,
        args.compile,
        args.cudagraphs,
        num_eval_episodes=args.eval_num_episodes,
        num_eval_preferences=args.eval_num_preferences,
        eval_preferences=[np.array(args.fixed_preference)] if args.fixed_preference is not None else None)

    # training loop
    obs, _ = env.reset(seed=args.seed)
    obs = torch.as_tensor(obs, device=device, dtype=torch.float).unsqueeze(0)
    pbar = tqdm.tqdm(range(args.total_timesteps))
    start_time = None
    max_ep_ret = -float("inf")
    ret = 0.0
    avg_returns = deque(maxlen=20)
    desc = ""

    for global_step in pbar:
        if global_step == args.measure_burnin + args.learning_starts:
            start_time = time.time()
            measure_burnin = global_step

        if global_step < args.learning_starts:
            action = np.array([env.action_space.sample()])
        else:
            action = trainer.policy(obs, preference_sampler.preference.unsqueeze(0)).cpu().numpy()

        next_obs, reward, terminated, truncated, info = env.step(action.squeeze(0))

        ret += np.dot(reward, preference_sampler.preference.cpu().numpy())
        if terminated or truncated:
            max_ep_ret = max(max_ep_ret, ret)
            avg_returns.append(ret)
            ret = 0
            desc = f"global_step={global_step}, episodic_return={torch.tensor(avg_returns).mean(): 4.2f} (max={max_ep_ret: 4.2f})"

        next_obs = torch.as_tensor(next_obs, device=device, dtype=torch.float).unsqueeze(0)
        transition = TensorDict(
            observations=obs,
            next_observations=next_obs,
            actions=torch.as_tensor(action, device=device, dtype=torch.float),
            rewards=torch.as_tensor(reward, device=device, dtype=torch.float).unsqueeze(0),
            truncations=torch.as_tensor(truncated, device=device, dtype=torch.bool).unsqueeze(0),
            dones=torch.as_tensor(terminated, device=device, dtype=torch.bool).unsqueeze(0),
            batch_size=1,
            preferences=preference_sampler.preference.unsqueeze(0),
            device=device,
        )
        trainer.add_transition(transition)
        preference_sampler.step(terminated or truncated)

        obs = next_obs

        if terminated or truncated:
            obs, info = env.reset()
            obs = torch.as_tensor(obs, device=device, dtype=torch.float).unsqueeze(0)

        if global_step % args.eval_period == 0 and (global_step > 0 or args.eval_at_start):
            evaluator.eval(global_step)

        if global_step > args.learning_starts:
            out = trainer.train_step()

            if global_step % 100 == 0 and start_time is not None:
                speed = (global_step - measure_burnin) / (time.time() - start_time)
                pbar.set_description(f"{speed: 4.4f} sps, " + desc)
                wandb.log(
                    {
                        "losses/actor_loss": out["actor_loss"],
                        "losses/critic_loss": out["qf_loss"],
                        "losses/alpha_loss": out["alpha_loss"],
                        "alpha": out["alpha"],
                        "episode_return": torch.tensor(avg_returns).mean(),
                        "speed": speed,
                        "actor_entropy": out["actor_entropy"],
                        "reward_scale": agent.reward_normalizer(torch.ones(agent.reward_dim, device=device)).cpu().mean(),
                    },
                    step=global_step,
                )

    # Final evaluation
    evaluator.eval(global_step + 1)
    env.close()

    if args.save_agent:
        torch.save(agent.state_dict(), output_dir / "agent.pth")
    if args.capture_videos:
        evaluator.record_videos(num_episodes=args.video_episodes, num_preferences=args.video_preferences)

        videos_dir = evaluator.output_dir / "videos"
        for video_file in sorted(videos_dir.glob("*.mp4")):
            wandb.log({f"videos/{video_file.stem}": wandb.Video(str(video_file), caption=video_file.stem, format="mp4")})

    wandb.finish()
