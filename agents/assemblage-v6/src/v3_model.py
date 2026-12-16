"""Assemblage P.U.L.S.E. v3 : ponts appris, routage supervisé direct, top-50 doux, spécialiste allégé.

Changements vs v2 :
- Cible de tâche : décile de fréquence du jeton cible (assets/task_labels_v3.json), plus y%10.
- Supervision directe : CE poids 1.0 sur les logits de tâche du pont clé ET sur les logits
  de tâche agrégés du routeur (logsumexp des scores des candidats par tâche).
- Routage doux : le top-8 discret est remplacé par une attention softmax sur les 50 voisins
  (température apprise) ; le gradient atteint les 50 candidats, q, les échelles et le gain.
- Spécialiste allégé : suppression de neuron_gain (1 433 600 paramètres) et de la banque
  dense 2,9 Go (statiques inertes en v2) ; gain compact par (couche, tâche) = 350x10 = 3 500
  paramètres. La porte du spécialiste est initialisée à 0.1 (non nulle) pour irriguer le gain
  dès le pas 1.

Ordre du forward (un seul point d'injection, aucune correction de logits) :
    h = emb(x) ; h = h + base.memory(h)
    h += key_bridge(h) -> résidu + task_probs + key_task_logits
    h += memory_bridge(h)
    h += specialist_bridge(h, task_probs) -> résidu + route_task_logits
    h += bridge_mlp(h)
    puis CTM -> refine -> branches -> adapter -> norm -> head
"""
from __future__ import annotations

import math
import sys
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import ROOT
from swarm_v2 import SwarmStatic, WIDTH, ACTIVE_N, ACTIVE_LAYERS, NEIGHBORS

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from vendor.titans_memory import TitansMemory  # noqa: E402


def _seed_bridge_gen(seed: int):
    return torch.Generator(device="cpu").manual_seed(2_000_003 + int(seed) * 7919)


class KeyBridge(nn.Module):
    """Reconnaissance : requête caché -> 260 clés apprises -> résidu + 10 logits de tâche."""

    def __init__(self, d_model: int = 48, n_keys: int = 260, n_tasks: int = 10, seed: int = 0):
        super().__init__()
        g = _seed_bridge_gen(seed)
        self.keys = nn.Parameter(torch.randn(n_keys, d_model, generator=g) * 0.05)
        self.q = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        self.gate = nn.Parameter(torch.zeros(1))
        self.log_scale = nn.Parameter(torch.tensor(math.log(4.0)))
        key_tasks = torch.arange(n_keys, dtype=torch.long) % n_tasks
        self.register_buffer("task_mask", F.one_hot(key_tasks, n_tasks).float())
        self.n_tasks = n_tasks

    def forward(self, h: torch.Tensor):
        q = F.normalize(self.q(h), dim=-1)
        k = F.normalize(self.keys, dim=-1)
        scale = F.softplus(self.log_scale) + 0.1
        attn_logits = (q @ k.T) * scale
        attn = torch.softmax(attn_logits, dim=-1)
        retrieved = attn @ self.keys
        residual = self.gate * self.out(retrieved)
        task_probs = attn @ self.task_mask
        key_task_logits = torch.log(task_probs.clamp_min(1e-8))
        return residual, task_probs, key_task_logits


class BridgeMLP(nn.Module):
    def __init__(self, d_model: int = 48, hidden: int = 96, seed: int = 0):
        super().__init__()
        g = _seed_bridge_gen(seed + 101)
        self.norm = nn.LayerNorm(d_model)
        self.inp = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.gate * self.out(F.gelu(self.inp(self.norm(h))))


class MemoryBridge(nn.Module):
    def __init__(self, d_model: int = 48, d_k: int = 16, d_v: int = 16, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed + 202)
        self.memory = TitansMemory(d_model, d_k=d_k, d_v=d_v, variant="momentum", eta=0.05, mu=0.9)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        y, _ = self.memory(h)
        return self.gate * y


class SpecialistBridge(nn.Module):
    """Routeur 50 voisins, attention douce (plus de top-8 dur), spécialiste allégé 3 500 gains."""

    def __init__(self, static: SwarmStatic, d_model: int = 48, qdim: int = 16,
                 seed: int = 0, fixed_proj: Optional[np.ndarray] = None):
        super().__init__()
        assert static.proto.shape == (ACTIVE_N, 16)
        self.d_model = d_model
        self.qdim = qdim
        self.width = WIDTH
        self.n_layers = ACTIVE_LAYERS
        self.hash_bits = 8

        self.q = nn.Linear(d_model, qdim, bias=False)
        self.out_mix = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.out_mix.weight)
        self.prox_scale = nn.Parameter(torch.tensor(1.0))
        self.task_scale = nn.Parameter(torch.tensor(1.0))
        self.counter_scale = nn.Parameter(torch.tensor(1.0))
        self.log_temp = nn.Parameter(torch.tensor(math.log(0.5)))
        self.gate_scale = nn.Parameter(torch.tensor(0.1))  # init non nulle : gain irrigué dès le pas 1
        self.gate_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
        with torch.no_grad():
            self.gate_mlp[-1].weight.mul_(0.5)
            self.gate_mlp[-1].bias.zero_()
        # Gain compact par (couche, tâche) : 350 x 10 = 3 500 paramètres (vs 1 433 600 en v2).
        self.gain_table = nn.Parameter(torch.zeros(ACTIVE_LAYERS, 10))

        self.register_buffer("proto", torch.from_numpy(static.proto), persistent=False)
        self.register_buffer("link_src", torch.from_numpy(static.link_src), persistent=False)
        self.register_buffer("link_dst", torch.from_numpy(static.link_dst), persistent=False)
        self.register_buffer("link_w", torch.from_numpy(static.link_w), persistent=False)
        self.register_buffer("tables", torch.from_numpy(static.tables), persistent=False)
        if fixed_proj is None:
            rng = np.random.default_rng(seed + 7001)
            fixed_proj = rng.normal(0.0, 1.0 / math.sqrt(d_model), size=(d_model, qdim)).astype(np.float32)
        self.register_buffer("fixed_proj", torch.from_numpy(fixed_proj), persistent=False)
        self.register_buffer("bit_values", torch.tensor([1 << b for b in range(8)], dtype=torch.long))
        self.register_buffer("counters_n", torch.zeros(ACTIVE_N, dtype=torch.float32), persistent=False)
        self.register_buffer("counters_s", torch.zeros(ACTIVE_N, dtype=torch.float32), persistent=False)

    def set_counters(self, n: np.ndarray, s: np.ndarray) -> None:
        self.counters_n.copy_(torch.from_numpy(n.astype(np.float32)))
        self.counters_s.copy_(torch.from_numpy(s.astype(np.float32)))

    def _route(self, hf: torch.Tensor, task_probs: torch.Tensor, mode: str):
        q_raw = hf @ self.fixed_proj if mode == "proximity" else self.q(hf)
        q = F.normalize(q_raw, dim=-1)
        signs = (q > 0).to(torch.long)
        bits = self.bit_values.to(q.device)
        code_hi = (signs[:, :8] * bits).sum(dim=-1)
        code_lo = (signs[:, 8:16] * bits).sum(dim=-1)
        bucket = ((code_hi * 256 + code_lo) * self.n_layers) >> 16
        cand = self.tables[bucket, code_lo].long()  # (N,50)
        g50 = bucket[:, None].long() * self.width + cand
        proto = self.proto[g50]
        prox = (q[:, None, :] * proto).sum(dim=-1)
        cand_tasks = (g50 % 10).long()
        if mode == "proximity":
            score = prox
        else:
            tp = task_probs.gather(1, cand_tasks)
            n = self.counters_n[g50]
            s = self.counters_s[g50]
            logp = torch.log((s + 1.0) / (n + 2.0) + 1e-6)
            score = (self.prox_scale * prox + self.task_scale * torch.log(tp + 1e-6)
                     + self.counter_scale * logp)
        # Logits de tâche agrégés du routeur : logsumexp des scores des candidats de chaque tâche.
        route_logits = []
        for t in range(10):
            mask = cand_tasks == t
            vals = score.masked_fill(~mask, -1e9)
            route_logits.append(torch.logsumexp(vals, dim=1).clamp_min(-30.0))
        route_task_logits = torch.stack(route_logits, dim=-1)  # (N,10)
        return bucket, cand, g50, prox, score, cand_tasks, route_task_logits

    def forward_residual(self, h: torch.Tensor, task_probs: torch.Tensor,
                         mode: str = "learned", enabled: bool = True):
        if not enabled:
            return torch.zeros_like(h), None
        B, L, D = h.shape
        hf = h.reshape(-1, D)
        tp = task_probs.reshape(-1, 10)
        bucket, cand, g50, prox, score, cand_tasks, route_task_logits = self._route(hf, tp, mode)
        temp = F.softplus(self.log_temp) + 0.05
        weights = torch.softmax(score / temp, dim=-1)  # (N,50) attention douce, gradient partout
        gsel = bucket[:, None].long() * self.width + cand
        src = self.link_src[gsel].long()   # (N,50,8)
        dst = self.link_dst[gsel].long()
        lw = self.link_w[gsel]
        layer_idx = bucket[:, None].long().expand_as(cand_tasks)
        gain = 1.0 + 0.5 * torch.tanh(self.gain_table[layer_idx, cand_tasks])  # (N,50)
        w = lw * gain.unsqueeze(-1)
        h_exp = hf.unsqueeze(1).expand(-1, cand.shape[1], -1)
        vals = torch.gather(h_exp, 2, src)
        contrib = vals * w * weights.unsqueeze(-1)
        delta = hf.new_zeros(hf.shape[0], D)
        delta.scatter_add_(1, dst.reshape(hf.shape[0], -1), contrib.reshape(hf.shape[0], -1))
        delta = self.out_mix(delta)
        gate = self.gate_scale * torch.sigmoid(self.gate_mlp(hf)).reshape(-1, 1)
        return (delta * gate).reshape(B, L, D), route_task_logits

    @torch.no_grad()
    def selection_stats(self, h: torch.Tensor, task_probs: torch.Tensor,
                        targets_task: torch.Tensor, mode: str = "learned") -> dict:
        hf = h.reshape(-1, self.d_model)
        tp = task_probs.reshape(-1, 10)
        tg = targets_task.reshape(-1).long()
        bucket, cand, g50, prox, score, cand_tasks, route_logits = self._route(hf, tp, mode)
        pick = score.argmax(dim=-1)
        chosen_gid = g50.gather(1, pick[:, None]).reshape(-1)
        chosen_acc = float((chosen_gid % 10 == tg).float().mean())
        match = cand_tasks == tg[:, None]
        order = torch.argsort(-prox, dim=1)
        match_sorted = match.gather(1, order)
        top12 = max(1, int(round(NEIGHBORS * 0.25)))
        prox25 = float(match_sorted[:, :top12].float().mean())
        oracle50 = float(match.any(dim=1).float().mean())
        return {
            "selection_acc": chosen_acc,
            "route_task_acc": float((route_logits.argmax(dim=-1) == tg).float().mean()),
            "key_task_acc": float((tp.argmax(dim=-1) == tg).float().mean()),
            "proximity25_acc": prox25,
            "oracle50_acc": oracle50,
            "mean_task_match_50": float(match.float().mean()),
            "signals": int(hf.shape[0]),
            "mode": mode,
        }


class PulseV3(nn.Module):
    def __init__(self, base: nn.Module, static: SwarmStatic, seed: int = 0,
                 with_bridges: bool = True, use_key: bool = True, use_memory: bool = True,
                 use_spec: bool = True, use_mlp: bool = True):
        super().__init__()
        self.base = base
        self.d_model = base.d_model
        self.with_bridges = bool(with_bridges)
        self.use_key = bool(use_key)
        self.use_memory = bool(use_memory)
        self.use_spec = bool(use_spec)
        self.use_mlp = bool(use_mlp)
        self.router_mode = "learned"
        if with_bridges:
            self.key = KeyBridge(self.d_model, seed=seed)
            self.memory = MemoryBridge(self.d_model, seed=seed)
            self.mlp = BridgeMLP(self.d_model, seed=seed)
            self.spec = SpecialistBridge(static, d_model=self.d_model, seed=seed)
        else:
            self.key = self.memory = self.mlp = self.spec = None

    def bridge_params(self) -> list[nn.Parameter]:
        if not self.with_bridges:
            return []
        out = []
        for n in ("key", "memory", "mlp", "spec"):
            mod = getattr(self, n)
            if mod is not None:
                out.extend(list(mod.parameters()))
        return out

    def base_params(self) -> list[nn.Parameter]:
        return list(self.base.parameters())

    def bridge_forward(self, h: torch.Tensor):
        B, L, D = h.shape
        if self.with_bridges and self.use_key:
            r_key, task_probs, key_logits = self.key(h)
            h = h + r_key
        else:
            task_probs = h.new_full((B, L, 10), 0.1)
            key_logits = h.new_zeros((B, L, 10))
        if self.with_bridges and self.use_memory:
            h = h + self.memory(h)
        return h, task_probs, key_logits

    def features_pre_specialist(self, x: torch.Tensor):
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        h, tp, kl = self.bridge_forward(h)
        return h, tp, kl

    def forward(self, x: torch.Tensor, return_internals: bool = False) -> dict:
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        h, task_probs, key_task_logits = self.bridge_forward(h)
        h_pre_spec = h
        route_task_logits = None
        if self.with_bridges and self.use_spec:
            delta, route_task_logits = self.spec.forward_residual(h, task_probs, mode=self.router_mode)
            h = h + delta
        if self.with_bridges and self.use_mlp:
            h = h + self.mlp(h)
        ctm = self.base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = self.base.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(self.base.branches, self.base.gates)):
            h = h + gate * branch(self.base.ortho.project_out(h, n_locked=k))
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        logits = self.base.head(self.base.norm(h)) + self.base.aux_scale * ctm["logits"].mean(dim=1)
        out = {"logits": logits}
        if return_internals:
            out["task_probs"] = task_probs
            out["key_task_logits"] = key_task_logits
            out["route_task_logits"] = route_task_logits
            out["hidden_pre_spec"] = h_pre_spec
        return out

    def gates_info(self) -> dict:
        if not self.with_bridges:
            return {}
        return {
            "key_gate": float(self.key.gate.detach()),
            "memory_gate": float(self.memory.gate.detach()),
            "mlp_gate": float(self.mlp.gate.detach()),
            "spec_gate": float(self.spec.gate_scale.detach()),
            "spec_prox_scale": float(self.spec.prox_scale.detach()),
            "spec_task_scale": float(self.spec.task_scale.detach()),
            "spec_counter_scale": float(self.spec.counter_scale.detach()),
            "spec_temp": float((F.softplus(self.spec.log_temp) + 0.05).detach()),
            "spec_out_mix_diag_mean": float(self.spec.out_mix.weight.detach().diag().mean()),
            "spec_gain_abs_mean": float(self.spec.gain_table.detach().abs().mean()),
            "spec_gain_nonzero": int((self.spec.gain_table.detach() != 0).sum()),
        }

    def param_groups_counts(self) -> dict:
        def count(mod):
            return int(sum(p.numel() for p in mod.parameters())) if mod is not None else 0
        out = {"base": count(self.base)}
        if self.with_bridges:
            out.update({"key": count(self.key), "memory": count(self.memory),
                        "mlp": count(self.mlp), "spec": count(self.spec)})
        out["total"] = int(sum(p.numel() for p in self.parameters()))
        return out
