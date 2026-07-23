import math
from typing import List

import torch

class EpisodicPreferenceSampler:
    def __init__(self, preference_dim: int, device: torch.device):
        self.preference_dim = preference_dim
        self.device = device
        self.distribution = torch.distributions.Dirichlet(torch.ones(preference_dim))
        self.preference = self.distribution.sample().to(self.device)

    def step(self, terminal: bool):
        if terminal:
            self.preference = self.distribution.sample().to(self.device)


class CAPQLPreferenceSampler:
    def __init__(self, preference_dim: int, device: torch.device, angle: float = math.pi * 22.5 / 180):
        self.preference_dim = preference_dim
        self.device = device
        self.angle = angle
        self.base_preference = torch.ones(preference_dim, device=device)
        self.base_preference = self.base_preference / self.base_preference.norm()
        self.preference = self.sample()

    def sample(self):
        direction = torch.randn(self.preference_dim, device=self.device)
        direction = direction - direction.dot(self.base_preference) * self.base_preference
        direction = direction / direction.norm().clamp_min(1e-8)
        angle = torch.rand((), device=self.device) * self.angle
        preference = torch.tan(angle) * direction + self.base_preference
        return (preference / preference.norm(p=1)).float()

    def step(self, terminal: bool):
        self.preference = self.sample()


class ExponentialPreferenceSampler:
    def __init__(self, preference_dim: int, device: torch.device, half_time: float = 250):
        self.preference_dim = preference_dim
        self.device = device
        self.half_time = half_time
        self.change_prob = 1.0 / self.half_time
        self.distribution = torch.distributions.Dirichlet(torch.ones(preference_dim))
        self.preference = self.distribution.sample().to(self.device)

    def step(self, terminal: bool):
        if torch.rand(1).item() < self.change_prob:
            self.preference = self.distribution.sample().to(self.device)


class FixedPreferenceSampler:
    def __init__(self, preference_dim: int, device: torch.device, preference: List[float]):
        self.preference_dim = preference_dim
        self.device = device
        assert preference_dim == len(preference)
        self.preference = torch.tensor(preference, device=self.device, dtype=torch.float32)

    def step(self, terminal: bool):
        return self.preference
