"""Couche pulse-essaim branchée dans les états cachés du Transformer.

Le routeur choisit un neurone spécialiste (réseau de 50 voisins + compteurs n, s)
et son exécution à 8 liens creux ajoute un résidu dans l'état caché, avant les
couches suivantes du LM (ce n'est pas une correction de logits).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import BaseLM
from .swarm import SwarmTables, make_projection


class PulseLM(nn.Module):
    def __init__(
        self,
        base: BaseLM,
        config: dict,
        tables: SwarmTables,
        dense: Optional[np.ndarray] = None,
        counters_n: Optional[np.ndarray] = None,
        counters_s: Optional[np.ndarray] = None,
        seed: int = 0,
    ):
        super().__init__()
        self.base = base
        self.config = config
        self.tables = tables
        self.dim = config["language"]["dim"]
        self.inject_layers = list(tables.inject_layers)
        self.layer_to_inj = {l: i for i, l in enumerate(self.inject_layers)}
        self.n_inject = len(self.inject_layers)
        sw = config["swarm"]
        self.width = sw["layer_width"]
        self.active_n = sw["active_layers"] * self.width
        self.hash_bits = tables.hash_bits
        self.neighbors = tables.neighbors
        self.dense_coef = tables.dense_coef

        # Projection fixe caché 48 -> 16 pour la requête de routage.
        self.proj = torch.from_numpy(make_projection(self.dim, 16, seed=seed))
        self.bit_values = torch.tensor(
            [1 << b for b in range(self.hash_bits)], dtype=torch.long
        )
        self.layer_bases = [b * self.width for b in tables.buckets]

        # Tables de routage et d'exécution (petites : quelques Mo).
        self.register_buffer("router_tables", torch.from_numpy(tables.tables.astype(np.int64)))
        self.register_buffer("router_proto", torch.from_numpy(tables.proto))
        self.register_buffer("link_src", torch.from_numpy(tables.link_src.astype(np.int64)))
        self.register_buffer("link_dst", torch.from_numpy(tables.link_dst.astype(np.int64)))
        self.register_buffer("link_w", torch.from_numpy(tables.link_w))

        # Compteurs (n, s) : uint16 x 1 433 600 x 2 = 5,7 Mo.
        if counters_n is None:
            counters_n = np.zeros(self.active_n, dtype=np.uint16)
        if counters_s is None:
            counters_s = np.zeros(self.active_n, dtype=np.uint16)
        self.counters_n = torch.from_numpy(counters_n)
        self.counters_s = torch.from_numpy(counters_s)

        # Banque dense 512-d : 2,9 Go, partagée sans copie avec le tableau NumPy.
        if dense is not None:
            self.dense = torch.from_numpy(dense)
        else:
            self.dense = None

        # Paramètres entraînables pour brancher la couche dans les états cachés :
        # 4 portes scalaires + 4 matrices de sortie 48x48 = 9 220 paramètres.
        self.gate = nn.Parameter(torch.zeros(self.n_inject))
        self.out_mix = nn.Parameter(
            torch.eye(self.dim).unsqueeze(0).repeat(self.n_inject, 1, 1)
        )

    def extra_param_count(self) -> int:
        return int(self.gate.numel() + self.out_mix.numel())

    def _route_and_execute(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        inj_idx = self.layer_to_inj[layer_idx]
        b, t, d = x.shape
        h_grid = x.reshape(-1, d)
        q = h_grid @ self.proj
        q = F.normalize(q, dim=-1)
        signs = (q[:, : self.hash_bits] > 0).to(torch.long)
        codes = (signs * self.bit_values.to(q.device)).sum(dim=-1)
        cand = self.router_tables[inj_idx][codes]  # (N, 50)
        proto_c = self.router_proto[inj_idx][cand]  # (N, 50, 16)
        prox = (q.unsqueeze(1) * proto_c).sum(dim=-1)  # (N, 50)
        base = self.layer_bases[inj_idx]
        gids = cand + base
        n = self.counters_n[gids].float()
        s = self.counters_s[gids].float()
        p = (s + 1.0) / (n + 2.0) + 1e-4 * prox
        pick = p.argmax(dim=-1, keepdim=True)
        sel_local = cand.gather(1, pick).squeeze(1)  # (N,)
        sel_global = sel_local + base

        src = self.link_src[inj_idx][sel_local]  # (N, 8)
        dst = self.link_dst[inj_idx][sel_local]  # (N, 8)
        w = self.link_w[inj_idx][sel_local]  # (N, 8)
        if self.dense is not None:
            # Lecture réelle des 8 premières valeurs de l'état dense du neurone.
            w = w + self.dense_coef * self.dense[sel_global, :8]
        vals = torch.gather(h_grid, 1, src)  # (N, 8)
        contrib = vals * w
        delta = torch.zeros_like(h_grid)
        delta.scatter_add_(1, dst, contrib)
        delta = delta.reshape(b, t, d)
        # Mélange appris du résidu (matrice partagée 48x48 pour cette couche d'injection).
        delta = torch.matmul(delta, self.out_mix[inj_idx])
        scale = self.gate[inj_idx]
        return x + delta * scale

    def forward(self, idx: torch.Tensor, use_layer: bool = True):
        if not use_layer:
            return self.base(idx)

        def hook(layer_idx, x):
            if layer_idx in self.layer_to_inj:
                return self._route_and_execute(x, layer_idx)
            return x

        return self.base(idx, hook=hook)

    def forward_with_hidden(self, idx: torch.Tensor):
        return self.base(idx, return_hidden=True)
