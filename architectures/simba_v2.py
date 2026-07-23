import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimbaV2Actor(nn.Module):
    def __init__(self,
                 num_blocks: int,
                 hidden_dim: int,
                 obs_dim: int,
                 action_dim: int,
                 reward_dim: int,
                 scaler_init: float,
                 scaler_scale: float,
                 alpha_init: float,
                 alpha_scale: float,
                 c_shift: float,
                 concat_embedder: bool = True,
                 concat_hidden: bool = False,
                 film_embedder: bool = False,
                 film_hidden: bool = False,
                 normalize_features: bool = True,):
        super().__init__()
        self.embedder = Embedder(
            input_dim=obs_dim,
            hidden_dim=hidden_dim,
            reward_dim=reward_dim,
            scaler_init=scaler_init,
            scaler_scale=scaler_scale,
            c_shift=c_shift,
            concat_w=concat_embedder,
            film=film_embedder,
            normalize_features=normalize_features
        )
        self.encoder = nn.ModuleList(
            [
                LERPBlock(
                    input_dim=hidden_dim,
                    hidden_dim=hidden_dim,
                    reward_dim=reward_dim,
                    scaler_init=scaler_init,
                    scaler_scale=scaler_scale,
                    alpha_init=alpha_init,
                    alpha_scale=alpha_scale,
                    concat_w=concat_hidden,
                    film=film_hidden,
                    normalize_features=normalize_features
                )
                for _ in range(num_blocks)
            ]
        )
        self.predictor = NormalTanhPolicy(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim,
            reward_dim=reward_dim,
            scaler_init=1.0,
            scaler_scale=1.0,
            concat_w=concat_hidden,
            film=film_hidden
        )

    def forward(self, observations: torch.tensor, w: torch.tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.embedder(observations, w)
        for enc_layer in self.encoder:
            x = enc_layer(x, w)
        return self.predictor(x, w)

    def normalize_weights(self):
        self.embedder.normalize_weights()
        for block in self.encoder:
            block.normalize_weights()
        self.predictor.normalize_weights()


class SimbaV2Critic(nn.Module):
    def __init__(self,
                 num_blocks: int,
                 obs_dim: int,
                 action_dim: int,
                 reward_dim: int,
                 output_dim: int,
                 hidden_dim: int,
                 scaler_init: float,
                 scaler_scale: float,
                 alpha_init: float,
                 alpha_scale: float,
                 c_shift: float,
                 num_bins: int,
                 min_v: float,
                 max_v: float,
                 concat_embedder: bool = True,
                 concat_hidden: bool = False,
                 film_embedder: bool = False,
                 film_hidden: bool = False,
                 normalize_features: bool = True,
                 distributional: bool = True):
        super().__init__()
        self.embedder = Embedder(
            input_dim=obs_dim + action_dim,
            hidden_dim=hidden_dim,
            reward_dim = reward_dim,
            scaler_init=scaler_init,
            scaler_scale=scaler_scale,
            c_shift=c_shift,
            concat_w=concat_embedder,
            film=film_embedder,
            normalize_features=normalize_features
        )
        self.encoder = nn.ModuleList(
            [
                LERPBlock(
                    input_dim=hidden_dim,
                    hidden_dim=hidden_dim,
                    reward_dim=reward_dim,
                    scaler_init=scaler_init,
                    scaler_scale=scaler_scale,
                    alpha_init=alpha_init,
                    alpha_scale=alpha_scale,
                    concat_w=concat_hidden,
                    film=film_hidden,
                    normalize_features=normalize_features
                )
                for _ in range(num_blocks)
            ]
        )

        if distributional:
            self.predictor = CategoricalValue(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim,
                reward_dim=reward_dim,
                output_dim=output_dim,
                num_bins=num_bins,
                min_v=min_v,
                max_v=max_v,
                scaler_init=1.0,
                scaler_scale=1.0,
                concat_w=concat_hidden,
                film=film_hidden
            )
        else:
            self.predictor = ScalarValue(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim,
                reward_dim=reward_dim,
                output_dim=output_dim,
                scaler_init=1.0,
                scaler_scale=1.0,
                concat_w=concat_hidden,
                film=film_hidden
            )

    def forward(self, observations: torch.tensor, actions: torch.tensor, w: torch.tensor):
        x = torch.cat((observations, actions), dim=-1)
        x = self.embedder(x, w)
        for enc_layer in self.encoder:
            x = enc_layer(x, w)
        return self.predictor(x, w)
    
    def normalize_weights(self):
        self.embedder.normalize_weights()
        for block in self.encoder:
            block.normalize_weights()
        self.predictor.normalize_weights()


def l2normalize(x: torch.tensor, dim: int, eps: float = 1e-8) -> torch.tensor:
    l2norm = torch.norm(x, p=2, dim=dim, keepdim=True)
    return x / l2norm.clamp_min(eps)


class Scaler(nn.Module):
    def __init__(self, dim: int, init: float = 1.0, scale: float = 1.0):
        super().__init__()
        self.scaler = nn.Parameter(torch.ones(dim) * scale)
        self.forward_scaler = init / scale

    def forward(self, x: torch.tensor) -> torch.tensor:
        return self.scaler * self.forward_scaler * x


class Dense(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=False)
        nn.init.orthogonal_(self.linear.weight, gain=1.0)

    def forward(self, x: torch.tensor) -> torch.tensor:
        return self.linear(x)
    
    def normalize_weights(self):
        eps = 1e-8
        weight_norm = torch.norm(self.linear.weight.data, p=2, dim=1, keepdim=True)
        # Using /= breaks torch.compile, use div_ instead
        self.linear.weight.data.div_(weight_norm.clamp_min(eps))


class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int,
                 scaler_init: float, scaler_scale: float, normalize_features: bool, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.w1 = Dense(input_dim, hidden_dim)
        self.scaler = Scaler(hidden_dim, scaler_init, scaler_scale)
        self.w2 = Dense(hidden_dim, output_dim)
        self.normalize_features = normalize_features

    def forward(self, x: torch.tensor) -> torch.tensor:
        x = self.w1(x)
        x = self.scaler(x)
        x = torch.relu(x) + self.eps
        x = self.w2(x)
        if self.normalize_features:
            x = l2normalize(x, dim=-1)
        return x

    def normalize_weights(self):
        self.w1.normalize_weights()
        self.w2.normalize_weights()


class Embedder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, reward_dim:int, scaler_init: float,
                 scaler_scale: float, c_shift: float, concat_w: bool, film: bool, normalize_features: bool):
        super().__init__()
        self.c_shift = c_shift
        self.w = Dense(input_dim + 1 + (reward_dim if concat_w else 0), hidden_dim)  # +1 for the shift
        self.scaler = Scaler(hidden_dim, scaler_init, scaler_scale)
        self.concat_w = concat_w
        self.normalize_features = normalize_features
        self.film = FiLM(hidden_dim, reward_dim) if film else None

    def forward(self, x: torch.tensor, w) -> torch.tensor:
        x = F.pad(x, (0, 1), value=self.c_shift) # appends c_shift to last_dim
        if self.concat_w:
            x = torch.cat((x, w), dim=-1)
        if self.normalize_features:
            x = l2normalize(x, dim=-1)
        x = self.w(x)
        x = self.scaler(x)
        if self.film:
            x = self.film(x, w)
        if self.normalize_features:
            x = l2normalize(x, dim=-1)
        return x

    def normalize_weights(self):
        self.w.normalize_weights()


class LERPBlock(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, reward_dim:int, scaler_init: float,
                 scaler_scale: float, alpha_init: float, alpha_scale: float, concat_w: bool,
                 film: bool, normalize_features: bool, expansion: int = 4):
        super().__init__()
        self.mlp = MLP(
            input_dim=input_dim + (reward_dim if concat_w else 0),
            output_dim=hidden_dim,
            hidden_dim=hidden_dim * expansion,
            scaler_init=scaler_init / math.sqrt(expansion),
            scaler_scale=scaler_scale / math.sqrt(expansion),
            normalize_features=normalize_features
        )
        self.alpha_scaler = Scaler(hidden_dim, alpha_init, alpha_scale)

        self.concat_w = concat_w
        self.film = FiLM(hidden_dim, reward_dim) if film else None
        self.normalize_features = normalize_features

    def forward(self, x: torch.tensor, w: torch.tensor) -> torch.tensor:
        residual = x
        if self.concat_w:
            x = torch.cat((x, w), dim=-1)
        x = self.mlp(x)
        x = residual + self.alpha_scaler(x - residual)
        if self.film:
            x = self.film(x, w)
        if self.normalize_features:
            x = l2normalize(x, dim=-1)

        return x

    def normalize_weights(self):
        self.mlp.normalize_weights()


class NormalTanhPolicy(nn.Module):
    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 action_dim: int,
                 reward_dim: int,
                 scaler_init: float,
                 scaler_scale: float,
                 concat_w: bool,
                 film: bool,
                 log_std_min: float = -10.0,
                 log_std_max: float = 2.0):
        super().__init__()
        self.register_buffer("log_std_min", torch.tensor(log_std_min))
        self.register_buffer("log_std_max", torch.tensor(log_std_max))

        self.mean_w1 = Dense(input_dim + (reward_dim if concat_w else 0), hidden_dim)
        self.mean_scaler = Scaler(hidden_dim, scaler_init, scaler_scale)
        self.mean_w2 = Dense(hidden_dim, action_dim)
        self.mean_bias = nn.Parameter(torch.zeros(action_dim))

        self.std_w1 = Dense(input_dim + (reward_dim if concat_w else 0), hidden_dim)
        self.std_scaler = Scaler(hidden_dim, scaler_init, scaler_scale)
        self.std_w2 = Dense(hidden_dim, action_dim)
        self.std_bias = nn.Parameter(torch.zeros(action_dim))

        self.concat_w = concat_w
        self.film_mean = FiLM(action_dim, reward_dim) if film else None
        self.film_std = FiLM(action_dim, reward_dim) if film else None
        

    def forward(self, x: torch.tensor, w: torch.tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.concat_w:
            x = torch.cat((x, w), dim=-1)
        mean = self.mean_w1(x)
        mean = self.mean_scaler(mean)
        mean = self.mean_w2(mean) + self.mean_bias
        if self.film_mean:
            mean = self.film_mean(mean, w)

        log_std = self.std_w1(x)
        log_std = self.std_scaler(log_std)
        log_std = self.std_w2(log_std) + self.std_bias
        if self.film_std:
            log_std = self.film_std(log_std, w)

        # normalize log-stds for stability
        log_std = self.log_std_min + (self.log_std_max - self.log_std_min) * 0.5 * (
            1 + torch.tanh(log_std)
        )

        return mean, log_std
    
    def normalize_weights(self):
        self.mean_w1.normalize_weights()
        self.mean_w2.normalize_weights()
        self.std_w1.normalize_weights()
        self.std_w2.normalize_weights()


class SOCategoricalValue(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, reward_dim: int, num_bins: int, min_v: float, max_v: float,
                 scaler_init: float, scaler_scale: float, concat_w: bool, film: bool):
        super().__init__()
        self.w1 = Dense(input_dim + (reward_dim if concat_w else 0), hidden_dim)
        self.scaler = Scaler(hidden_dim, scaler_init, scaler_scale)
        self.w2 = Dense(hidden_dim, num_bins)
        self.bias = nn.Parameter(torch.zeros(num_bins))
        self.register_buffer("bin_values", torch.linspace(start=min_v, end=max_v, steps=num_bins).reshape(1, -1))
        self.log_softmax = nn.LogSoftmax(dim=-1)
        self.concat_w = concat_w
        self.film = FiLM(num_bins, reward_dim) if film else None

    def forward(self, x: torch.tensor, w: torch.tensor):
        if self.concat_w:
            x = torch.cat((x, w), dim=-1)
        x = self.w1(x)
        x = self.scaler(x)
        x = self.w2(x) + self.bias
        if self.film:
            x = self.film(x, w)

        log_prob = self.log_softmax(x)
        value = torch.sum(torch.exp(log_prob) * self.bin_values, dim=-1)

        return value, log_prob
    
    def normalize_weights(self):
        self.w1.normalize_weights()
        self.w2.normalize_weights()

class CategoricalValue(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, reward_dim: int, output_dim: int, num_bins: int, min_v: float, max_v: float,
                 scaler_init: float, scaler_scale: float, concat_w: bool, film: bool,):
        super().__init__()
        self.predictors = nn.ModuleList([
            SOCategoricalValue(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                reward_dim=reward_dim,
                num_bins=num_bins,
                min_v=min_v,
                max_v=max_v,
                scaler_init=scaler_init,
                scaler_scale=scaler_scale,
                concat_w=concat_w,
                film=film)
            for _ in range(output_dim) ])

    def forward(self, x: torch.tensor, w: torch.tensor):
        qs = []
        log_probs = []
        for predictor in self.predictors:
            q, log_prob = predictor(x, w)
            qs.append(q)
            log_probs.append(log_prob)
        return torch.stack(qs, dim=1), torch.stack(log_probs, dim=1)
    
    def normalize_weights(self):
        for predictor in self.predictors:
            predictor.normalize_weights()

class ScalarValue(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, reward_dim: int, output_dim: int, scaler_init: float, scaler_scale: float, concat_w: bool, film: bool):
        super().__init__()
        self.w1 = Dense(input_dim + (reward_dim if concat_w else 0), hidden_dim)
        self.scaler = Scaler(hidden_dim, scaler_init, scaler_scale)
        self.w2 = Dense(hidden_dim, output_dim)
        self.bias = nn.Parameter(torch.zeros(output_dim))
        
        self.concat_w = concat_w
        self.film = FiLM(output_dim, reward_dim) if film else None

    def forward(self, x: torch.tensor, w: torch.tensor) -> torch.tensor:
        if self.concat_w:
            x = torch.cat((x, w), dim=-1)
        x = self.w1(x)
        x = self.scaler(x)
        x = self.w2(x) + self.bias
        if self.film:
            x = self.film(x, w)

        return x, None
    
    def normalize_weights(self):
        self.w1.normalize_weights()
        self.w2.normalize_weights()

class FiLM(nn.Module):
    def __init__(
        self,
        layer_size: int,
        reward_dim: int,
        hidden_size: int = 32
    ) -> None:
        super().__init__()
        self.hidden_net = nn.Sequential(
            nn.Linear(reward_dim, hidden_size),
            nn.ReLU(),
        )
        self.weight = nn.Linear(hidden_size, layer_size)
        self.bias = nn.Linear(hidden_size, layer_size)

        self.init_weights(0.1, 0.1)

    def init_weights(self, hidden_std, out_std):
        for layer in self.hidden_net:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0.0, std=hidden_std)
                nn.init.zeros_(layer.bias)

        # initialize weight close to 1
        nn.init.normal_(self.weight.weight, mean=0.0, std=out_std)
        nn.init.ones_(self.weight.bias)

        # Initialize bias output close to 0
        nn.init.normal_(self.bias.weight, mean=0.0, std=out_std)
        nn.init.zeros_(self.bias.bias)

    def forward(self, input, parameter) -> torch.Tensor:
        hidden = self.hidden_net(parameter)
        weight = self.weight(hidden)
        bias = self.bias(hidden)

        return input * weight + bias
