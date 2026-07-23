import torch
import torch.nn as nn
import torch.nn.functional as F

class MLPActor(nn.Module):
    def __init__(self,
                 obs_dim: int,
                 action_dim: int,
                 reward_dim: int,
                 hidden_dim: int = 256,
                 hidden_layers: int = 2,
                 log_std_min: float = -10.0,
                 log_std_max: float = 2.0):
        super().__init__()

        self.register_buffer("log_std_min", torch.tensor(log_std_min))
        self.register_buffer("log_std_max", torch.tensor(log_std_max))

        self.fc1 = nn.Linear(obs_dim + reward_dim, hidden_dim)
        self.hiddens = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim) for _ in range(hidden_layers - 1))
        self.fc_mean = nn.Linear(hidden_dim, action_dim)
        self.fc_logstd = nn.Linear(hidden_dim, action_dim)


    def forward(self, x, w):
        x = torch.cat([x, w], dim=-1)
        x = F.relu(self.fc1(x))

        for hidden in self.hiddens:
            x = F.relu(hidden(x))

        mean = self.fc_mean(x)
        log_std = self.fc_logstd(x)
        log_std = self.log_std_min + (self.log_std_max - self.log_std_min) * 0.5 * (
            1 + torch.tanh(log_std)
        )

        return mean, log_std


class MLPCritic(nn.Module):
    def __init__(self,
                 obs_dim: int,
                 action_dim: int,
                 reward_dim: int,
                 output_dim: int,
                 num_bins: int,
                 min_v: float,
                 max_v: float,
                 distributional: bool,
                 hidden_dim: int = 256,
                 hidden_layers: int = 2):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim + action_dim + reward_dim, hidden_dim)
        self.hiddens = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim) for _ in range(hidden_layers - 1))
        if distributional:
            self.predictor = CategoricalValue(hidden_dim, output_dim, num_bins, min_v, max_v)
        else:
            self.predictor = ScalarValue(hidden_dim, output_dim)

    def forward(self, observations: torch.tensor, actions: torch.tensor, w: torch.tensor):
        x = torch.cat([observations, actions, w], dim=-1)
        x = F.relu(self.fc1(x))

        for hidden in self.hiddens:
            x = F.relu(hidden(x))

        return self.predictor(x)


class SOCategoricalValue(nn.Module):
    def __init__(self, input_dim: int, num_bins: int, min_v: float, max_v: float):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, num_bins)
        self.register_buffer("bin_values", torch.linspace(start=min_v, end=max_v, steps=num_bins).reshape(1, -1))
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(self, x: torch.tensor):
        x = self.fc1(x)
        log_prob = self.log_softmax(x)
        value = torch.sum(torch.exp(log_prob) * self.bin_values, dim=-1)
        return value, log_prob
    

class CategoricalValue(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, num_bins: int, min_v: float, max_v: float):
        super().__init__()
        self.predictors = nn.ModuleList([
            SOCategoricalValue(
                input_dim=input_dim,
                num_bins=num_bins,
                min_v=min_v,
                max_v=max_v)
            for _ in range(output_dim) ])

    def forward(self, x: torch.tensor):
        qs = []
        log_probs = []
        for predictor in self.predictors:
            q, log_prob = predictor(x)
            qs.append(q)
            log_probs.append(log_prob)
        return torch.stack(qs, dim=1), torch.stack(log_probs, dim=1)
    
class ScalarValue(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.tensor):
        return self.linear(x), None
