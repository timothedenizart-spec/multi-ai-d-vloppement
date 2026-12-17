"""Paire socle + partenaire pour le palier 2 par 2.

Chaque paire = socle P.U.L.S.E. 605 538 p (socle-e1) + partenaire (r1, r2,
reseau, memoire ou regles) + une liaison = pont MLP dense 384 dans l'etat cache
(48 -> 384 -> 48, porte vectorielle 48 initialisee exactement a 0), sans cle ni
memoire, jamais dans les logits.

Ordre du forward (v6 + partie) :
    h = emb(x) + memory(h)
    h = h + partner(x, h)
    h = h + link(h)                    # porte 0 au depart -> delta logits 0.0
    ctm -> refine -> branches -> adapter -> norm -> head (+ aux_scale * ctm)
"""
from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from palier2 import ASSETS, VENDOR
import sys
if VENDOR not in sys.path:
    sys.path.insert(0, VENDOR)

from pulse.langue import LangueConfig, build_model  # noqa: E402
from vendor.titans_memory import TitansMemory  # noqa: E402

PARTS = ("r1", "r2", "reseau", "memoire", "regles")
PAIRS = tuple(f"socle+{p}" for p in PARTS)
D_MODEL = 48
VOCAB = 1024
LINK_HIDDEN = 384
RESEAU_RULES = 5267


def make_socle_cfg(seed: int) -> LangueConfig:
    return LangueConfig(
        d_model=48, n_heads=2, n_subspaces=2, tie_output=True,
        adapter_hidden=4842, vocab_size=1024, tokenizer="bpe1024_oov",
        seq_len=128, batch_size=8, lr=3e-3, weight_decay=0.01, grad_clip=1.0,
        seed=int(seed), max_steps=2800, max_seconds=1e9,
        eval_every=500, checkpoint_every=500, val_seq_len=128, val_batches=64,
    )


def _pair_seed(seed: int, part: str) -> int:
    h = int(hashlib.sha256(part.encode()).hexdigest()[:8], 16)
    return (int(seed) * 1009 + h) % (2**31 - 1)


class DenseBridgeMLP(nn.Module):
    """Pont MLP dense 384, porte vectorielle 48 a zero au depart."""

    def __init__(self, d_model: int = D_MODEL, hidden: int = LINK_HIDDEN):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.inp = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        self.gate = nn.Parameter(torch.zeros(d_model))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.gate * self.out(F.gelu(self.inp(self.norm(h))))


class TokenisationPart(nn.Module):
    """r1 : caracteristiques BPE figees (aucun gradient), 1024 jetons -> 48."""

    def __init__(self, assets_dir: str):
        super().__init__()
        tokens = None
        path = os.path.join(assets_dir, "e10_bpe1024.json")
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    tokens = json.load(f).get("tokens")
            except Exception:
                tokens = None
        if not tokens or len(tokens) < VOCAB:
            tokens = [f"tok{i}" for i in range(VOCAB)]
        tokens = list(tokens[:VOCAB])
        feats = np.zeros((VOCAB, 8), dtype=np.float32)
        for i, s in enumerate(tokens):
            ls = max(1, len(s))
            first = ord(s[0]) if s else 0
            last = ord(s[-1]) if s else 0
            feats[i] = [
                ls / 8.0, math.log1p(ls) / 4.0, float(s.startswith(" ")),
                float(ls > 1), float(any(c.isalpha() for c in s)),
                float(any(c.isdigit() for c in s)), (first % 32) / 32.0,
                (last % 32) / 32.0,
            ]
        rng = np.random.default_rng(7001)
        proj = rng.standard_normal((8, D_MODEL)).astype(np.float32) / math.sqrt(8.0)
        table = np.tanh(feats @ proj) * 0.05
        self.register_buffer("table", torch.from_numpy(table.astype(np.float32)))

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return self.table[x]


class CoeurPart(nn.Module):
    """r2 : noyau causal 5 + EMA apprise (SGD Nesterov, EMA 0,999 cote recette)."""

    def __init__(self, d_model: int = D_MODEL, kernel: int = 5):
        super().__init__()
        self.kernel = nn.Parameter(torch.zeros(d_model, kernel))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.ema_logit = nn.Parameter(torch.tensor(6.90675478))  # sigmoid ~ 0.999

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        B, T, D = h.shape
        xd = h.transpose(1, 2).contiguous()
        xp = F.pad(xd, (4, 0))
        y = F.conv1d(xp, self.kernel.unsqueeze(1), bias=self.bias, groups=D)
        y = y.transpose(1, 2).contiguous()
        alpha = torch.sigmoid(self.ema_logit)
        diff = (torch.arange(T, device=h.device).unsqueeze(1)
                - torch.arange(T, device=h.device).unsqueeze(0)).clamp(min=0)
        W = torch.tril(alpha ** diff.to(h.dtype)) * (1.0 - alpha)
        return torch.einsum("ts,bsd->btd", W, y)


class ReseauPart(nn.Module):
    """Partenaire reseau : 350 couches, liens creux 8 par neurone.

    Largeur par defaut 8 (mode lien du palier 2) pour rester dans le budget
    temps/RAM ; largeur 4096 possible par option mais coute ~15 s par passe.
    """

    def __init__(self, d_model: int = D_MODEL, layers: int = 350,
                 width: int = 8, links: int = 8, seed: int = 0):
        super().__init__()
        self.layers = int(layers)
        self.width = int(width)
        self.links = int(links)
        self.inp = nn.Linear(d_model, width)
        idx = torch.zeros(width, links, dtype=torch.long)
        for w in range(width):
            for l in range(links):
                idx[w, l] = (w + 137 * (l + 1) + 17 * l * l) % width
        self.register_buffer("link_idx", idx)
        g = torch.Generator(device="cpu").manual_seed(9100 + int(seed) * 17)
        self.weight = nn.Parameter(
            torch.randn(self.layers, width, links, generator=g) * 0.05)
        self.wbias = nn.Parameter(torch.zeros(self.layers, width))
        self.out = nn.Linear(width, d_model)
        with torch.no_grad():
            self.out.weight.zero_()
            self.out.bias.zero_()

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.inp(h))
        idx = self.link_idx
        for l in range(self.layers):
            zl = z[:, :, idx]  # (B,T,width,links)
            z = torch.tanh(torch.einsum("btwl,wl->btw", zl, self.weight[l])
                           + self.wbias[l])
        return self.out(z)


class MemoirePart(nn.Module):
    """Memoire Titans + momentum (mu=0.9, eta apprise), gate a zero."""

    def __init__(self, d_model: int = D_MODEL):
        super().__init__()
        self.mem = TitansMemory(d_model, d_k=16, d_v=16, variant="momentum",
                                eta=0.05, mu=0.9)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        y, _ = self.mem(h)
        return self.gate * y


class ReglesPart(nn.Module):
    """r5 : 5 267 regles n-grammes figees, sans gradient (table 5267 x 48)."""

    def __init__(self, d_model: int = D_MODEL, n_rules: int = RESEAU_RULES):
        super().__init__()
        rng = np.random.default_rng(5267)
        table = (rng.standard_normal((n_rules, d_model)).astype(np.float32)
                 * 0.02)
        self.register_buffer("table", torch.from_numpy(table))
        self.n_rules = int(n_rules)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        prev = torch.zeros_like(x)
        prev[:, 1:] = x[:, :-1]
        keys = (prev.remainder(self.n_rules) * VOCAB + x) % self.n_rules
        return self.table[keys]


class PairModel(nn.Module):
    def __init__(self, pair: str, seed: int, assets_dir: str | None = None,
                 reseau_layers: int = 350, reseau_width: int = 8,
                 reseau_links: int = 8, reseau_seed: int = 0):
        super().__init__()
        self.pair = pair
        part = None if pair == "ctrl" else pair.split("+", 1)[1]
        self.part = part
        self.d_model = D_MODEL
        self.socle_cfg = make_socle_cfg(seed)
        self.socle = build_model(self.socle_cfg)
        self.partner = None
        self.link = None
        self.aux_head = None
        if part is not None:
            assets_dir = assets_dir or ASSETS
            if part == "r1":
                self.partner = TokenisationPart(assets_dir)
            elif part == "r2":
                self.partner = CoeurPart(D_MODEL)
            elif part == "reseau":
                self.partner = ReseauPart(D_MODEL, reseau_layers, reseau_width,
                                          reseau_links, reseau_seed)
                self.aux_head = nn.Linear(D_MODEL, 10)
            elif part == "memoire":
                self.partner = MemoirePart(D_MODEL)
            elif part == "regles":
                self.partner = ReglesPart(D_MODEL)
            else:
                raise ValueError(f"partie inconnue: {part}")
            self.link = DenseBridgeMLP(D_MODEL, LINK_HIDDEN)

    def forward(self, x: torch.Tensor, use_link: bool = True,
                return_internals: bool = False) -> dict:
        socle = self.socle
        h = socle.emb(x)
        h = h + socle.memory(h)
        if self.partner is not None:
            h = h + self.partner(x, h)
        if self.link is not None and use_link:
            h = h + self.link(h)
        ctm = socle.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = socle.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(socle.branches, socle.gates)):
            h = h + gate * branch(socle.ortho.project_out(h, n_locked=k))
        if socle.adapter is not None:
            h = h + socle.adapter(h)
        h_pre_norm = h
        logits = socle.head(socle.norm(h_pre_norm)) + socle.aux_scale * ctm["logits"].mean(dim=1)
        out = {"logits": logits}
        if return_internals:
            out["hidden_pre_norm"] = h_pre_norm
            if self.aux_head is not None:
                out["task_logits"] = self.aux_head(h_pre_norm)
        return out

    def param_counts(self) -> dict:
        def cnt(mod):
            return int(sum(p.numel() for p in mod.parameters())) if mod is not None else 0
        return {
            "socle": cnt(self.socle),
            "partner": cnt(self.partner),
            "link": cnt(self.link),
            "aux_head": cnt(self.aux_head),
            "total": int(sum(p.numel() for p in self.parameters())),
        }

    def part_params(self) -> list[nn.Parameter]:
        out = []
        if self.partner is not None:
            out.extend(list(self.partner.parameters()))
        if self.aux_head is not None:
            out.extend(list(self.aux_head.parameters()))
        return out

    def link_params(self) -> list[nn.Parameter]:
        return list(self.link.parameters()) if self.link is not None else []

    def gates_info(self) -> dict:
        info = {}
        if self.link is not None:
            info["link_gate_norm"] = float(self.link.gate.detach().norm())
            info["link_gate_abs_mean"] = float(self.link.gate.detach().abs().mean())
        if self.pair == "socle+memoire" and self.partner is not None:
            info["partner_gate"] = float(self.partner.gate.detach())
        if self.pair == "socle+r2" and self.partner is not None:
            info["ema_alpha"] = float(torch.sigmoid(self.partner.ema_logit).detach())
        return info


def build_pair(pair: str, seed: int, extra: dict | None = None) -> PairModel:
    extra = extra or {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(_pair_seed(seed, pair))
        model = PairModel(
            pair, seed,
            assets_dir=extra.get("assets_dir"),
            reseau_layers=int(extra.get("reseau_layers", 350)),
            reseau_width=int(extra.get("reseau_width", 8)),
            reseau_links=int(extra.get("reseau_links", 8)),
            reseau_seed=int(extra.get("reseau_seed", seed)),
        )
    return model


def state_dict_digest(state_dict: dict) -> str:
    h = hashlib.sha256()
    for key in sorted(state_dict):
        t = state_dict[key]
        arr = t.detach().to("cpu").contiguous().numpy()
        h.update(key.encode())
        h.update(str(arr.dtype).encode())
        h.update(str(tuple(arr.shape)).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def part_param_names(model: PairModel) -> list[str]:
    return [n for n, _ in model.named_parameters() if n.startswith("partner.")]


def init_ema(model: PairModel) -> dict | None:
    if model.pair != "socle+r2" or model.partner is None:
        return None
    names = part_param_names(model)
    sd = model.state_dict()
    return {"names": names, "shadow": {n: sd[n].detach().clone() for n in names}}


def update_ema(model: PairModel, ema: dict | None, decay: float = 0.999) -> None:
    if ema is None:
        return
    with torch.no_grad():
        params = dict(model.named_parameters())
        for n in ema["names"]:
            if n in params:
                ema["shadow"][n].mul_(decay).add_(params[n].detach(), alpha=1.0 - decay)


def apply_ema(model: PairModel, ema: dict | None) -> None:
    if ema is None:
        return
    with torch.no_grad():
        params = dict(model.named_parameters())
        for n in ema["names"]:
            if n in params and n in ema["shadow"]:
                params[n].copy_(ema["shadow"][n])


def extract_part_state(model: PairModel) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()
            if not k.startswith("socle.")}


def load_part_state(model: PairModel, part_state: dict) -> None:
    own = model.state_dict()
    for k, v in part_state.items():
        if k in own and tuple(own[k].shape) == tuple(v.shape):
            own[k].copy_(v)
    model.load_state_dict(own)
