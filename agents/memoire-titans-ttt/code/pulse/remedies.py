"""Remèdes à l'oubli catastrophique : rejeu et consolidation des poids lents (EWC).

Rejeu : un petit tampon de fenêtres de la tâche A est réinjecté dans chaque lot
de la tâche B (fraction ``w`` du lot).

Consolidation (EWC, forme diagonal de Fisher) : après la tâche A, on estime
``F_i = E[(∂L_A/∂θ_i)²]`` sur quelques lots de A, puis on pénalise pendant B :
``L = L_B + λ/2 · Σ_i F_i (θ_i − θ*_i)²``.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pulse.assoc_data import make_batch


class ReplayBuffer:
    def __init__(self, n: int = 48, T: int = 128):
        self.n, self.T = n, T
        self.data: list[np.ndarray] = []

    def fill(self, tokens: np.ndarray, gen: np.random.Generator | None = None) -> "ReplayBuffer":
        gen = gen or np.random.default_rng(0)
        self.data = []
        for _ in range(self.n):
            s = int(gen.integers(0, len(tokens) - self.T - 1))
            self.data.append(tokens[s: s + self.T + 1].copy())
        return self

    def sample(self, k: int, gen: np.random.Generator):
        idx = gen.integers(0, len(self.data), size=k)
        x = np.stack([self.data[i][:-1] for i in idx])
        y = np.stack([self.data[i][1:] for i in idx])
        return torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))

    def __len__(self) -> int:
        return len(self.data)

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.data)


@torch.no_grad()
def _zero_like(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {n: torch.zeros_like(p) for n, p in model.named_parameters()}


def fisher_diagonal(model: nn.Module, tokens: np.ndarray, n_batches: int = 8,
                    T: int = 128, B: int = 16, seed: int = 3) -> Dict[str, torch.Tensor]:
    """Diagonale de Fisher empirique de la tâche A (gradients au carré)."""
    gen = np.random.default_rng(seed)
    fisher = _zero_like(model)
    was_training = model.training
    model.eval()
    for _ in range(n_batches):
        ix = gen.integers(0, len(tokens) - T - 1, size=B)
        x = torch.from_numpy(np.stack([tokens[i: i + T] for i in ix]).astype(np.int64))
        y = torch.from_numpy(np.stack([tokens[i + 1: i + T + 1] for i in ix]).astype(np.int64))
        model.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                fisher[n] += p.grad.detach() ** 2
    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()
    for n in fisher:
        fisher[n] /= n_batches
    return fisher


class AssocBuffer:
    """Tampon d'épisodes (tâche B) : quelques lots d'épisodes déjà vus."""

    def __init__(self, n_batches: int = 8):
        self.items: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.n_batches = n_batches

    def fill(self, gen: np.random.Generator, batch: int = 32) -> "AssocBuffer":
        self.items = [make_batch(gen, batch, 8, 40) for _ in range(self.n_batches)]
        return self

    def sample(self, k: int, gen: np.random.Generator):
        x, y, m, _ = self.items[int(gen.integers(0, len(self.items)))]
        return x[:k], y[:k], m[:k]

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for it in self.items for a in it[:3])


class QuotaReplay:
    """Rejeu à quota fixe par tâche : chaque tâche vue garde sa part du lot.

    Avec ``q`` séquences par tâche et par pas, le quota d'une tâche ne baisse
    pas quand une nouvelle tâche arrive : 3 pendant B, puis 3 + 3 pendant C.
    """

    def __init__(self, per_task: int = 48, T: int = 128, episode_batches: int = 8):
        self.per_task, self.T = per_task, T
        self.episode_batches = episode_batches
        self.lm: Dict[str, ReplayBuffer] = {}
        self.ep: Dict[str, AssocBuffer] = {}

    def add_lm(self, name: str, tokens: np.ndarray, gen: np.random.Generator):
        self.lm[name] = ReplayBuffer(self.per_task, self.T).fill(tokens, gen)
        return self

    def add_episodes(self, name: str, gen: np.random.Generator):
        self.ep[name] = AssocBuffer(self.episode_batches).fill(gen)
        return self

    @property
    def tasks(self) -> list[str]:
        return list(self.lm) + list(self.ep)

    def sample(self, name: str, k: int, gen: np.random.Generator):
        if name in self.lm:
            return "lm", self.lm[name].sample(k, gen)
        return "ep", self.ep[name].sample(k, gen)

    @property
    def nbytes(self) -> int:
        return (sum(b.nbytes for b in self.lm.values())
                + sum(b.nbytes for b in self.ep.values()))


def mix_weights(n_current: int, q: int, n_tasks: int):
    """Poids de la perte : la tâche courante + q séquences par tâche rejouée.

    Le poids de chaque tâche rejouée vaut q / (n_current + q · n_tasks) : il ne
    dépend pas du nombre de tâches, c'est tout l'intérêt du quota.
    """
    total = n_current + q * n_tasks
    return n_current / total, q / total


def snapshot(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def ewc_penalty(model: nn.Module, theta_star: Dict[str, torch.Tensor],
                fisher: Dict[str, torch.Tensor], lam: float) -> torch.Tensor:
    """λ/2 · Σ F_i (θ_i − θ*_i)² ; vaut exactement 0 en θ = θ*."""
    total = None
    for n, p in model.named_parameters():
        term = (fisher[n] * (p - theta_star[n]) ** 2).sum()
        total = term if total is None else total + term
    return 0.5 * lam * total
