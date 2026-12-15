"""Assemblage P.U.L.S.E. v2 : ponts appris autour du vrai socle socle-e1.

Ordre exact du forward (un seul point d'injection dans l'état caché interne,
après la mémoire du socle et avant le CTM, le raffineur, l'adaptateur et la tête) :
    h = emb(x) + base.memory(emb(x))
    h = h + key_bridge(h)            # reconnaissance : clés 260 apprises + porte
    h = h + memory_bridge(h)         # mémoire Titans liée par projections + porte
    h = h + specialist_bridge(h)     # routeur appris + spécialistes compacts/denses
    h = h + bridge_mlp(h)            # mélange MLP résiduel
    h = h + ctm(h) -> refine -> branches -> adapter -> norm -> head
Aucun résidu n'est ajouté aux logits : tout passe dans l'état caché avant le reste
du socle. Les portes scalaires sont initialisées à exactement 0, donc à l'init
le modèle est identique au socle (vérifié par test).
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
from swarm_v2 import SwarmStatic, WIDTH, ACTIVE_N, ACTIVE_LAYERS, DENSE_COEF, NEIGHBORS

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from vendor.titans_memory import TitansMemory  # noqa: E402


def _seed_bridge_gen(seed: int):
    return torch.Generator(device="cpu").manual_seed(1_000_003 + int(seed) * 7919)


class KeyBridge(nn.Module):
    """Reconnaissance : requête caché -> clés apprises (260 bases) -> résidu + tâches."""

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

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q = F.normalize(self.q(h), dim=-1)
        k = F.normalize(self.keys, dim=-1)
        scale = F.softplus(self.log_scale) + 0.1
        attn = torch.softmax((q @ k.T) * scale, dim=-1)  # (B,L,260)
        retrieved = attn @ self.keys                     # (B,L,48)
        residual = self.gate * self.out(retrieved)       # porte scalaire init 0
        task_probs = attn @ self.task_mask               # (B,L,10)
        return residual, task_probs


class BridgeMLP(nn.Module):
    """Liaison MLP résiduelle h + g * W2 GELU(W1 LayerNorm(h))."""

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
    """Mémoire Titans saine reliée par projections apprises et porte apprise."""

    def __init__(self, d_model: int = 48, d_k: int = 16, d_v: int = 16, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed + 202)
        self.memory = TitansMemory(d_model, d_k=d_k, d_v=d_v, variant="momentum", eta=0.05, mu=0.9)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        y, _ = self.memory(h)
        return self.gate * y


class SpecialistBridge(nn.Module):
    """Routeur appris 50 voisins + spécialistes 8 liens + banque dense 512-d."""

    def __init__(
        self,
        static: SwarmStatic,
        dense: np.ndarray,
        d_model: int = 48,
        qdim: int = 16,
        topk: int = 8,
        seed: int = 0,
        fixed_proj: Optional[np.ndarray] = None,
    ):
        super().__init__()
        assert static.proto.shape == (ACTIVE_N, 16)
        assert dense.shape == (ACTIVE_N, 512)
        self.d_model = d_model
        self.qdim = qdim
        self.width = WIDTH
        self.n_layers = ACTIVE_LAYERS
        self.topk = topk
        self.dense_coef = DENSE_COEF
        self.hash_bits = 8

        self.q = nn.Linear(d_model, qdim, bias=False)
        self.out_mix = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.out_mix.weight)
        self.prox_scale = nn.Parameter(torch.tensor(1.0))
        self.task_scale = nn.Parameter(torch.tensor(1.0))
        self.counter_scale = nn.Parameter(torch.tensor(1.0))
        self.log_temp = nn.Parameter(torch.tensor(math.log(0.5)))
        self.gate_scale = nn.Parameter(torch.zeros(1))
        self.gate_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
        with torch.no_grad():
            self.gate_mlp[-1].weight.mul_(0.5)
            self.gate_mlp[-1].bias.zero_()
        # Brique spécialiste : un gain entraînable par neurone (1,43 M paramètres).
        self.neuron_gain = nn.Parameter(torch.zeros(ACTIVE_N))

        # Buffers partagés sans copie avec NumPy.
        self.register_buffer("proto", torch.from_numpy(static.proto), persistent=False)
        self.register_buffer("link_src", torch.from_numpy(static.link_src), persistent=False)
        self.register_buffer("link_dst", torch.from_numpy(static.link_dst), persistent=False)
        self.register_buffer("link_w", torch.from_numpy(static.link_w), persistent=False)
        self.register_buffer("tables", torch.from_numpy(static.tables), persistent=False)
        self.register_buffer("dense", torch.from_numpy(dense), persistent=False)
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
        q = F.normalize(q_raw, dim=-1)  # (N,16)
        signs = (q > 0).to(torch.long)
        bits = self.bit_values.to(q.device)
        code_hi = (signs[:, :8] * bits).sum(dim=-1)
        code_lo = (signs[:, 8:16] * bits).sum(dim=-1)
        bucket = ((code_hi * 256 + code_lo) * self.n_layers) >> 16  # (N,) dans 0..349
        cand = self.tables[bucket, code_lo].long()  # (N,50)
        g50 = bucket[:, None].long() * self.width + cand  # (N,50)
        proto = self.proto[g50]  # (N,50,16)
        prox = (q[:, None, :] * proto).sum(dim=-1)  # (N,50)
        if mode == "proximity":
            score = prox
        else:
            cand_tasks = (g50 % 10).long()
            tp = task_probs.gather(1, cand_tasks)
            n = self.counters_n[g50]
            s = self.counters_s[g50]
            logp = torch.log((s + 1.0) / (n + 2.0) + 1e-6)
            score = self.prox_scale * prox + self.task_scale * torch.log(tp + 1e-6) + self.counter_scale * logp
        return bucket, code_lo, cand, g50, prox, score

    def forward_residual(self, h: torch.Tensor, task_probs: torch.Tensor, mode: str = "learned",
                         enabled: bool = True) -> torch.Tensor:
        if not enabled:
            return torch.zeros_like(h)
        B, L, D = h.shape
        hf = h.reshape(-1, D)
        tp = task_probs.reshape(-1, 10)
        if mode == "proximity":
            bucket, code_lo, cand, g50, prox, score = self._route(hf, tp, mode)
            top_vals, top_idx = torch.topk(score, k=1, dim=-1)
            weights = torch.ones_like(top_vals)
            k = 1
        else:
            bucket, code_lo, cand, g50, prox, score = self._route(hf, tp, mode)
            k = min(self.topk, cand.shape[1])
            top_vals, top_idx = torch.topk(score, k=k, dim=-1)
            temp = F.softplus(self.log_temp) + 0.05
            weights = torch.softmax(top_vals / temp, dim=-1)  # (N,k)
        sel_slots = cand.gather(1, top_idx)  # (N,k)
        gsel = bucket[:, None].long() * self.width + sel_slots.long()  # (N,k)
        src = self.link_src[gsel].long()  # (N,k,8)
        dst = self.link_dst[gsel].long()
        lw = self.link_w[gsel]  # (N,k,8)
        gain = 1.0 + 0.5 * torch.tanh(self.neuron_gain[gsel])  # (N,k)
        dense_vals = self.dense[gsel, :8]  # (N,k,8)
        w = (lw + self.dense_coef * dense_vals) * gain.unsqueeze(-1)
        h_exp = hf.unsqueeze(1).expand(-1, k, -1)
        vals = torch.gather(h_exp, 2, src)  # (N,k,8)
        contrib = vals * w * weights.unsqueeze(-1)  # (N,k,8)
        delta = hf.new_zeros(hf.shape[0], D)
        delta.scatter_add_(1, dst.reshape(hf.shape[0], -1), contrib.reshape(hf.shape[0], -1))
        delta = self.out_mix(delta)
        gate = self.gate_scale * torch.sigmoid(self.gate_mlp(hf)).reshape(-1, 1)
        return (delta * gate).reshape(B, L, D)

    @torch.no_grad()
    def selection_stats(self, h: torch.Tensor, task_probs: torch.Tensor, targets: torch.Tensor,
                        mode: str = "learned") -> dict:
        """Exactitude de sélection sur des états réels (cible = jeton suivant % 10)."""
        hf = h.reshape(-1, self.d_model)
        tp = task_probs.reshape(-1, 10)
        tg = targets.reshape(-1) % 10
        bucket, code_lo, cand, g50, prox, score = self._route(hf, tp, mode)
        if mode == "proximity":
            pick = score.argmax(dim=-1)
        else:
            pick = score.argmax(dim=-1)
        chosen_gid = g50.gather(1, pick[:, None]).reshape(-1)
        chosen_acc = float((chosen_gid % 10 == tg).float().mean())
        tasks_c = (g50 % 10)
        match = tasks_c == tg[:, None]
        order = torch.argsort(-prox, dim=1)
        match_sorted = match.gather(1, order)
        top12 = max(1, int(round(NEIGHBORS * 0.25)))
        prox25 = float(match_sorted[:, :top12].float().mean())
        oracle50 = float(match.any(dim=1).float().mean())
        mean_match = float(match.float().mean())
        return {
            "selection_acc": chosen_acc,
            "proximity25_acc": prox25,
            "oracle50_acc": oracle50,
            "mean_task_match_50": mean_match,
            "signals": int(hf.shape[0]),
            "mode": mode,
        }


class PulseV2(nn.Module):
    """Socle P.U.L.S.E. + ponts appris dans l'état caché interne."""

    def __init__(self, base: nn.Module, static: SwarmStatic, dense: np.ndarray,
                 seed: int = 0, with_bridges: bool = True, use_key: bool = True,
                 use_memory: bool = True, use_spec: bool = True, use_mlp: bool = True):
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
            self.spec = SpecialistBridge(static, dense, d_model=self.d_model, seed=seed)
        else:
            self.key = None
            self.memory = None
            self.mlp = None
            self.spec = None

    def bridge_params(self) -> list[nn.Parameter]:
        if not self.with_bridges:
            return []
        names = ["key", "memory", "mlp", "spec"]
        out = []
        for n in names:
            mod = getattr(self, n)
            if mod is not None:
                out.extend(list(mod.parameters()))
        return out

    def bridge_forward(self, h: torch.Tensor):
        """Retourne h après ponts clé/mémoire (avant spécialistes/MLP) et task_probs."""
        B, L, D = h.shape
        if self.with_bridges and self.use_key:
            r_key, task_probs = self.key(h)
            h = h + r_key
        else:
            task_probs = h.new_full((B, L, 10), 0.1)
        if self.with_bridges and self.use_memory:
            h = h + self.memory(h)
        return h, task_probs

    def features_pre_specialist(self, x: torch.Tensor):
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        return self.bridge_forward(h)

    def forward(self, x: torch.Tensor, return_internals: bool = False) -> dict:
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        h, task_probs = self.bridge_forward(h)
        h_pre_spec = h
        if self.with_bridges and self.use_spec:
            h = h + self.spec.forward_residual(h, task_probs, mode=self.router_mode, enabled=True)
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
            "spec_neuron_gain_abs_mean": float(self.spec.neuron_gain.detach().abs().mean()),
            "spec_neuron_gain_nonzero": int((self.spec.neuron_gain.detach() != 0).sum()),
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
