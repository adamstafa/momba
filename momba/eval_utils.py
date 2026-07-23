
from typing import List
import numpy as np
import torch
import gymnasium as gym
from tensordict.nn import CudaGraphModule
import wandb
import pandas as pd
import os
from copy import deepcopy

from pymoo.util.ref_dirs import get_reference_directions
from pymoo.indicators.hv import Hypervolume
from gymnasium.wrappers import RecordVideo


def equally_spaced_preferences(dim: int, n: int, seed: int = 42) -> List[np.ndarray]:
    return list(get_reference_directions("energy", dim, n, seed=seed))


def filter_pareto_dominated(points: List[np.ndarray]) -> List[np.ndarray]:
    points_array = np.array(points)
    n = len(points_array)
    dominated = np.zeros(n, dtype=bool)
    
    for i in range(n):
        ge = np.all(points_array >= points_array[i], axis=1)
        gt = np.any(points_array > points_array[i], axis=1)
        dominated[i] = np.any(ge & gt & (np.arange(n) != i))
    
    return [points[i] for i in range(n) if not dominated[i]]


def hypervolume(ref_point: np.ndarray, points: List[np.ndarray]) -> float:
    return Hypervolume(ref_point=ref_point * -1)(np.array(points) * -1)


def expected_utility(front: List[np.ndarray], preferences: List[np.ndarray]) -> float:
    maxs = []
    for preference in preferences:
        scalarized_front = np.array([np.dot(preference, point) for point in front])
        maxs.append(np.max(scalarized_front))

    return np.mean(np.array(maxs), axis=0)


def sparsity(front: List[np.ndarray]) -> float:
    if len(front) < 2:
        return 0.0

    sparsity_value = 0.0
    m = len(front[0])
    front = np.array(front)
    for dim in range(m):
        objs_i = np.sort(deepcopy(front.T[dim]))
        for i in range(1, len(objs_i)):
            sparsity_value += np.square(objs_i[i] - objs_i[i - 1])
    sparsity_value /= len(front) - 1

    return sparsity_value


class Evaluator:
    def __init__(self, agent, env_id, ref_point, output_dir, device, compile, cudagraphs, num_eval_episodes=5, num_eval_preferences=100, eval_preferences = None):
        self.agent = agent
        self.env_id = env_id
        self.device = device
        self.reward_dim = agent.reward_dim
        self.num_eval_episodes = num_eval_episodes
        self.ref_point = ref_point
        if eval_preferences is None:
            self.num_eval_preferences = num_eval_preferences
            self.eval_preferences = equally_spaced_preferences(self.reward_dim, n=num_eval_preferences)
        else:
            self.eval_preferences = eval_preferences
            self.num_eval_preferences = len(eval_preferences)
        self.eval_env = gym.make(env_id, render_mode=None, disable_env_checker=True)
        self.output_dir = output_dir
        self.fronts_dir = output_dir / "fronts"
        self.metrics = []
        os.makedirs(self.fronts_dir, exist_ok=True)
        np.save(self.fronts_dir / "eval_preferences.npy", np.array(self.eval_preferences))

        if compile:
            self.policy = torch.compile(self.policy)
        if cudagraphs:
            self.policy = CudaGraphModule(self.policy)

    @torch.no_grad()
    def policy(self, obs, preference):
        self.agent.observation_normalizer.apply_(obs)
        action, log_prob, mean = self.agent.get_action(obs, preference)
        return action.squeeze(), log_prob.squeeze(), mean.squeeze()

    def _sample_episode_deterministic(self, preference):
        preference_tensor = torch.tensor(preference, device=self.device, dtype=torch.float32).unsqueeze(0)
        obs, _ = self.eval_env.reset()
        done = False
        vec_return, disc_vec_return = np.zeros_like(preference), np.zeros_like(preference)
        discount = 1.0
        while not done:
            obs_tensor = torch.tensor(obs, device=self.device, dtype=torch.float32).unsqueeze(0)
            _, log_prob, action = self.policy(obs_tensor, preference_tensor)
            obs, r, terminated, truncated, info = self.eval_env.step(action.cpu().numpy())
            done = terminated or truncated
            vec_return += r
            disc_vec_return += discount * r
            discount *= self.agent.gamma
        return vec_return, disc_vec_return

    def _eval_preference(self, preference):
        evals = [self._sample_episode_deterministic(preference) for _ in range(self.num_eval_episodes)]
        vec_returns = [eval[0] for eval in evals]
        disc_vec_returns = [eval[1] for eval in evals]

        avg_return = np.mean(vec_returns, axis=0)
        avg_disc_return = np.mean(disc_vec_returns, axis=0)

        return avg_return, avg_disc_return


    def _log_metrics(self, eval_result: List[np.ndarray], discounting: str, step: int):
        filtered_front = list(filter_pareto_dominated(eval_result))
        front_table = wandb.Table(
            columns=[f"objective_{i}" for i in range(1, self.reward_dim + 1)],
            data=[p.tolist() for p in filtered_front],
        )
        unfiltered_front_table = wandb.Table(
            columns=[f"objective_{i}" for i in range(1, self.reward_dim + 1)] + [f"w_{i}" for i in range(1, self.reward_dim + 1)],
            data=[res.tolist() + pref.tolist() for res, pref in zip(eval_result, self.eval_preferences)],
        )
        wandb.log(
            {
                f"{discounting}/hypervolume": hypervolume(self.ref_point, filtered_front),
                f"{discounting}/eum": expected_utility(filtered_front, self.eval_preferences),
                f"{discounting}/sparsity": sparsity(filtered_front),
                f"{discounting}/front": front_table,
                f"{discounting}/unfiltered_front": unfiltered_front_table,
            },
            step = step
        )

        self.metrics[-1][f"{discounting}/hypervolume"] = hypervolume(self.ref_point, filtered_front)
        self.metrics[-1][f"{discounting}/eum"] = expected_utility(filtered_front, self.eval_preferences)
        self.metrics[-1][f"{discounting}/sparsity"] = sparsity(filtered_front)
        np.save(f"{self.fronts_dir}/{discounting}_step_{step}.npy", np.array(eval_result))
        np.save(f"{self.fronts_dir}/{discounting}_filtered_step_{step}.npy", np.array(filtered_front))

    def eval(self, step):
        eval_result = [self._eval_preference(ep) for ep in self.eval_preferences]
        vec_returns = [r[0] for r in eval_result]
        disc_vec_returns = [r[1] for r in eval_result]

        self.metrics.append({ "step": step })
        self._log_metrics(vec_returns, "eval_undiscounted", step)
        self._log_metrics(disc_vec_returns, "eval_discounted", step)
        pd.DataFrame(self.metrics).to_csv(f"{self.output_dir}/metrics.csv", index=False)

    def _record_preference(self, preference, num_episodes):
        preference_str = "_".join([f"{x:.3f}" for x in preference])
        preference_tensor = torch.tensor(preference, device=self.device, dtype=torch.float32).unsqueeze(0)
        env = gym.make(self.env_id, render_mode="rgb_array", disable_env_checker=True)
        env = RecordVideo(
            env, 
            video_folder=self.output_dir/"videos", 
            name_prefix=f"pref_{preference_str}",
            episode_trigger=lambda _: True
        )
        for _ in range(num_episodes):
            obs, _ = env.reset()
            done = False
            while not done:
                obs_tensor = torch.tensor(obs, device=self.device, dtype=torch.float32).unsqueeze(0)
                _, _, action = self.policy(obs_tensor, preference_tensor)
                obs, r, terminated, truncated, info = env.step(action.cpu().numpy())
                done = terminated or truncated
        
        env.close()

    def record_videos(self, num_episodes, num_preferences):
        video_preferences = equally_spaced_preferences(self.reward_dim, num_preferences)
        videos_dir = self.output_dir / "videos"
        os.makedirs(videos_dir, exist_ok=True)
        
        for preference in video_preferences:
            self._record_preference(preference, num_episodes)
