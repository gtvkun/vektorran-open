"""Per-UE shared (permutation-equivariant) actors for Stable-Baselines3 (extra ``[rl]``).

The ``scores`` action gives one value per UE slot of the cell, and the flattened
``ue_features`` observation is the matrix ``[U_max, F]`` of per-UE features. A plain MLP actor
maps the whole ``U_max·F`` vector to ``U_max`` outputs: it must learn the same per-UE rule
``U_max`` times and its output depends on the arbitrary order of the UE slots. The actors here
are Deep-Sets style instead (Zaheer et al., NeurIPS 2017): one small network ``φ`` embeds every
UE row, the mean embedding ``c`` summarizes the cell, and a second network ``ρ`` maps
``[φ(x_u), c]`` to the score of UE ``u``. All UEs share the weights, so the actor is equivariant
to permutations of the UE slots and its size does not grow with ``U_max``. The critics stay
standard MLPs over (observation, action).

* :class:`SetTD3Policy` — for TD3 and DDPG (``policy_kwargs={"n_ues": U_max, "set_arch": [64, 64]}``);
* :class:`SetSACPolicy` — for SAC (mean and log-std are both per-UE heads).

The output layer (``head``) can be zeroed for a PF-residual start (``a = 0`` everywhere).

PT-BR: Atores por UE compartilhados (equivariantes a permutações) para o Stable-Baselines3
(extra ``[rl]``). A ação ``scores`` dá um valor por posição de UE da célula, e a observação
``ue_features`` achatada é a matriz ``[U_max, F]`` de atributos por UE. Um ator MLP comum mapeia
o vetor inteiro ``U_max·F`` em ``U_max`` saídas: precisa aprender a mesma regra por UE ``U_max``
vezes, e a sua saída depende da ordem arbitrária das posições de UE. Os atores daqui seguem o
estilo Deep Sets (Zaheer et al., NeurIPS 2017): uma rede pequena ``φ`` embute cada linha de UE,
a média ``c`` dos embeddings resume a célula e uma segunda rede ``ρ`` mapeia ``[φ(x_u), c]`` na
pontuação do UE ``u``. Todos os UEs compartilham os pesos, então o ator é equivariante a
permutações das posições de UE e o seu tamanho não cresce com ``U_max``. Os críticos continuam
MLPs comuns sobre (observação, ação). :class:`SetTD3Policy` serve para TD3 e DDPG,
:class:`SetSACPolicy` para SAC. A camada de saída (``head``) pode ser zerada para um início
residual-PF (``a = 0`` em toda parte).
"""

from __future__ import annotations

from typing import Any

import torch as th
from stable_baselines3.sac.policies import SACPolicy
from stable_baselines3.td3.policies import TD3Policy
from torch import nn


def _mlp(n_in: int, arch: list[int], act: type[nn.Module]) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    for h in arch:
        layers += [nn.Linear(n_in, h), act()]
        n_in = h
    return nn.Sequential(*layers), n_in


class SetEncoder(nn.Module):
    """``[B, U·F]`` → ``[B, U, d]``: ``ρ([φ(x_u), mean_v φ(x_v)])`` for every UE row ``u``.

    PT-BR: ``[B, U·F]`` → ``[B, U, d]``: ``ρ([φ(x_u), média_v φ(x_v)])`` para cada linha de UE ``u``.
    """

    def __init__(self, n_ues: int, n_feat: int, arch: list[int], act: type[nn.Module] = nn.ReLU):
        super().__init__()
        self.n_ues, self.n_feat = int(n_ues), int(n_feat)
        arch = list(arch) or [64]
        self.phi, d = _mlp(self.n_feat, arch[:1], act)
        self.rho, self.out_dim = _mlp(2 * d, arch[1:] or arch[:1], act)

    def forward(self, x: th.Tensor) -> th.Tensor:
        h = self.phi(x.reshape(x.shape[0], self.n_ues, self.n_feat))
        c = h.mean(dim=1, keepdim=True).expand_as(h)
        return self.rho(th.cat([h, c], dim=-1))


class PerUeHead(nn.Module):
    """``[B, U, d]`` → ``[B, U]`` with one linear map shared by all UEs (``self.linear``).

    PT-BR: ``[B, U, d]`` → ``[B, U]`` com um mapa linear compartilhado por todos os UEs (``self.linear``).
    """

    def __init__(self, d: int):
        super().__init__()
        self.linear = nn.Linear(d, 1)

    def forward(self, h: th.Tensor) -> th.Tensor:
        return self.linear(h).squeeze(-1)


def _check(observation_space: Any, action_space: Any, n_ues: int) -> int:
    n_obs = int(observation_space.shape[0])
    if n_obs % n_ues or int(action_space.shape[0]) != n_ues:
        raise ValueError(
            f"set policy needs a flat [U_max·F] observation and a [U_max] action; got obs {n_obs}, "
            f"action {tuple(action_space.shape)}, n_ues {n_ues}"
        )
    return n_obs // n_ues


class SetTD3Policy(TD3Policy):
    """TD3/DDPG policy whose actor is a per-UE shared network (see module docstring).

    PT-BR: Política TD3/DDPG cujo ator é uma rede por UE compartilhada (ver docstring do módulo).
    """

    def __init__(self, *args: Any, n_ues: int = 1, set_arch: list[int] | None = None, **kwargs: Any):
        self.n_ues = int(n_ues)
        self.set_arch = list(set_arch or [64, 64])
        super().__init__(*args, **kwargs)

    def make_actor(self, features_extractor: Any = None) -> Any:
        actor = super().make_actor(features_extractor)
        n_feat = _check(self.observation_space, self.action_space, self.n_ues)
        enc = SetEncoder(self.n_ues, n_feat, self.set_arch, self.activation_fn)
        actor.mu = nn.Sequential(enc, PerUeHead(enc.out_dim), nn.Tanh()).to(self.device)
        return actor

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(n_ues=self.n_ues, set_arch=self.set_arch)
        return data

    @staticmethod
    def head(actor: Any) -> nn.Linear:
        return actor.mu[1].linear


class SetSACPolicy(SACPolicy):
    """SAC policy whose actor (mean and log-std) is a per-UE shared network.

    PT-BR: Política SAC cujo ator (média e log-desvio) é uma rede por UE compartilhada.
    """

    def __init__(self, *args: Any, n_ues: int = 1, set_arch: list[int] | None = None, **kwargs: Any):
        self.n_ues = int(n_ues)
        self.set_arch = list(set_arch or [64, 64])
        super().__init__(*args, **kwargs)

    def make_actor(self, features_extractor: Any = None) -> Any:
        actor: Any = super().make_actor(features_extractor)  # heads replaced below / PT: cabeças trocadas abaixo
        if actor.use_sde:
            raise ValueError("SetSACPolicy does not support gSDE")
        n_feat = _check(self.observation_space, self.action_space, self.n_ues)
        enc = SetEncoder(self.n_ues, n_feat, self.set_arch, self.activation_fn)
        actor.latent_pi = enc.to(self.device)
        actor.mu = PerUeHead(enc.out_dim).to(self.device)
        actor.log_std = PerUeHead(enc.out_dim).to(self.device)
        return actor

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(n_ues=self.n_ues, set_arch=self.set_arch)
        return data

    @staticmethod
    def head(actor: Any) -> nn.Linear:
        return actor.mu.linear
