"""Policy, dual critics, and random network distillation features."""

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, bias_const)
    return layer


class PPOAgent(nn.Module):
    def __init__(self, num_actions: int):
        super().__init__()
        self.network = nn.Sequential(
            layer_init(nn.Conv2d(4, 32, 8, stride=4)), nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)), nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)), nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 256)), nn.ReLU(),
            layer_init(nn.Linear(256, 448)), nn.ReLU(),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(448, 448)), nn.ReLU(),
            layer_init(nn.Linear(448, num_actions), std=0.01),
        )
        self.extra_layer = nn.Sequential(layer_init(nn.Linear(448, 448), std=0.1), nn.ReLU())
        self.critic_ext = layer_init(nn.Linear(448, 1), std=0.01)
        self.critic_int = layer_init(nn.Linear(448, 1), std=0.01)

    def _features(self, x: Tensor) -> Tensor:
        return self.network(x.float() * (1.0 / 255.0))

    def _values(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        features = self.extra_layer(hidden) + hidden
        return self.critic_ext(features), self.critic_int(features)

    def get_value(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self._values(self._features(x))

    def get_action_and_value(
        self, x: Tensor, action: Tensor | None = None, deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        hidden = self._features(x)
        policy = Categorical(logits=self.actor(hidden))
        if action is None:
            action = policy.logits.argmax(dim=-1) if deterministic else policy.sample()
        v_ext, v_int = self._values(hidden)
        return action, policy.log_prob(action), policy.entropy(), v_ext, v_int


def _rnd_conv_layers() -> list[nn.Module]:
    return [
        layer_init(nn.Conv2d(1, 32, 8, stride=4)), nn.LeakyReLU(),
        layer_init(nn.Conv2d(32, 64, 4, stride=2)), nn.LeakyReLU(),
        layer_init(nn.Conv2d(64, 64, 3, stride=1)), nn.LeakyReLU(),
        nn.Flatten(),
    ]


class RNDModel(nn.Module):
    """Predict features from a fixed network on normalized single-frame inputs."""

    def __init__(self, output_dim: int = 512):
        super().__init__()
        self.target = nn.Sequential(
            *_rnd_conv_layers(), layer_init(nn.Linear(64 * 7 * 7, output_dim)),
        ).requires_grad_(False)
        self.predictor = nn.Sequential(
            *_rnd_conv_layers(),
            layer_init(nn.Linear(64 * 7 * 7, 512)), nn.ReLU(),
            layer_init(nn.Linear(512, 512)), nn.ReLU(),
            layer_init(nn.Linear(512, output_dim)),
        )

    def forward(self, next_obs: Tensor) -> tuple[Tensor, Tensor]:
        with torch.no_grad():
            target = self.target(next_obs)
        return self.predictor(next_obs), target
