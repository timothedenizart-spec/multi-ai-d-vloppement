"""Couche AXONE pour P.U.L.S.E. : encodeur 256-D par hachage, routeur 5 familles /
72 experts, micro-neurones épars hash-adressés, combinaison 0.50 principal + 1.08 experts.

La couche vit uniquement dans l'état caché (jamais dans les logits) :
    h_in -> h_out = h_in + gate * (0.50 * delta_principal + 1.08 * delta_experts)
gate est un vecteur de 48 zéros à l'initialisation : les logits sont identiques au
socle seul au pas 0 (vérifié par test). Aucune modification du socle.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from axone_hash import EXPERT_MICRO_CAPACITY, MAIN_MICRO_CAPACITY  # noqa: E402
from common import WORK  # noqa: E402

_U64 = np.uint64
_MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def _mix64(v: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        v = (v + _U64(0x9E3779B97F4A7C15))
        v = (v ^ (v >> _U64(30))) * _U64(0xBF58476D1CE4E5B9)
        v = (v ^ (v >> _U64(27))) * _U64(0x94D049BB133111EB)
        v = v ^ (v >> _U64(31))
    return v


class AxoneConfig:
    def __init__(self, *, d_model: int = 48, vocab_size: int = 1024, embed_dim: int = 256,
                 max_ngram: int = 4, bag_lags: int = 8, micro_dim: int = 8,
                 routing_window: int = 32, candidate_limit: int = 50,
                 aux_weight: float = 0.1, use_routing: bool = True,
                 use_experts: bool = True, use_main: bool = True,
                 use_aux: bool = True, generalist_weight: float = 0.55,
                 main_coef: float = 0.50, expert_coef: float = 1.08,
                 router_temp: float = 0.07, uncertainty_threshold: float = 0.55,
                 fallback_threshold: float = 0.10):
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_ngram = max_ngram
        self.bag_lags = bag_lags
        self.micro_dim = micro_dim
        self.routing_window = routing_window
        self.candidate_limit = max(3, min(50, int(candidate_limit)))
        self.aux_weight = aux_weight
        self.use_routing = use_routing
        self.use_experts = use_experts
        self.use_main = use_main
        self.use_aux = use_aux
        self.generalist_weight = generalist_weight
        self.main_coef = main_coef
        self.expert_coef = expert_coef
        self.router_temp = router_temp
        self.uncertainty_threshold = uncertainty_threshold
        self.fallback_threshold = fallback_threshold
        self.expert_micro_capacity = EXPERT_MICRO_CAPACITY
        self.main_micro_capacity = MAIN_MICRO_CAPACITY

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class AxoneBridge(nn.Module):
    def __init__(self, d_model: int = 48, vocab_size: int = 1024, seed: int = 0,
                 cfg: AxoneConfig | None = None, main_addrs: np.ndarray | None = None):
        super().__init__()
        self.cfg = cfg or AxoneConfig(d_model=d_model, vocab_size=vocab_size)
        self.d_model = d_model
        self.seed = int(seed)
        cache = np.load(WORK / "assets" / "axone_cache.npz", allow_pickle=False)
        self.register_buffer("token_emb", torch.from_numpy(cache["token_emb"].astype(np.float32)),
                             persistent=False)
        self.register_buffer("content", torch.from_numpy(cache["content"].astype(np.float32)),
                             persistent=False)
        self.register_buffer("token_len", torch.from_numpy(cache["token_len"].astype(np.int64)),
                             persistent=False)
        cent = cache["centroids"].astype(np.float32)
        self.register_buffer("centroids", torch.from_numpy(cent), persistent=False)
        self.register_buffer("cent_norm", torch.from_numpy(cent @ cent.T), persistent=False)
        match = cache["match_mat"].astype(np.float32)
        self.register_buffer("match_mat", torch.from_numpy(match), persistent=False)
        self.register_buffer("exp_row_n1", torch.from_numpy(cache["exp_row_n1"].astype(np.int64)),
                             persistent=False)
        self.register_buffer("exp_row_e1", torch.from_numpy(cache["exp_row_e1"].astype(np.int64)),
                             persistent=False)
        self.register_buffer("exp_rows", torch.zeros(1), persistent=False)
        functions = [str(f) for f in cache["functions"].tolist()]
        self.register_buffer("expert_family", torch.tensor(
            [{"T": 0, "R": 1, "C": 2, "M": 3, "V": 4}[f] for f in functions], dtype=torch.long),
            persistent=False)
        self.family_codes = ["T", "R", "C", "M", "V"]
        self.family_members = [torch.tensor([i for i, f in enumerate(functions) if f == code],
                                            dtype=torch.long) for code in self.family_codes]
        self.generalist_idx = next(i for i, f in enumerate(functions) if f == "T")
        # nom du généraliste T-0001 (premier expert de la famille T)
        self.register_buffer("family_mask", F.one_hot(
            torch.tensor([{"T": 0, "R": 1, "C": 2, "M": 3, "V": 4}[f] for f in functions],
                         dtype=torch.long), 5).float(), persistent=False)

        # --- micro-neurones principaux (capacité 4M, adresses touchées matérialisées) ---
        if main_addrs is None:
            main_addrs = np.zeros(0, dtype=np.int32)
        self.main_addrs = np.asarray(main_addrs, dtype=np.int32)
        n_main = int(self.main_addrs.size)
        r = self.cfg.micro_dim
        g = torch.Generator().manual_seed(10_007 + self.seed * 97)
        tab = torch.zeros(n_main, 2 + r)
        tab[:, 0] = 1.0  # gain initial AXONE = 1
        tab[:, 2:] = torch.randn(n_main, r, generator=g) * 0.05
        self.main_table = nn.Parameter(tab, requires_grad=True) if n_main else None
        self.register_buffer("main_touched", torch.zeros(n_main, dtype=torch.bool), persistent=False)

        # --- micro-neurones experts (capacité 1M par expert) ---
        n_exp = int(cache["exp_total_rows"])
        g = torch.Generator().manual_seed(20_011 + self.seed * 97)
        tab_e = torch.zeros(n_exp, 2 + r)
        tab_e[:, 0] = 1.0
        tab_e[:, 2:] = torch.randn(n_exp, r, generator=g) * 0.05
        self.expert_table = nn.Parameter(tab_e, requires_grad=True) if self.cfg.use_experts else None
        self.register_buffer("expert_touched", torch.zeros(n_exp, dtype=torch.bool), persistent=False)

        # --- projections et porte (zéro au départ) ---
        self.W_main = nn.Linear(r, d_model, bias=False)
        self.W_exp = nn.Linear(r, d_model, bias=False)
        with torch.no_grad():
            self.W_main.weight.mul_(0.5)
            self.W_exp.weight.mul_(0.5)
        self.gate = nn.Parameter(torch.zeros(d_model))
        self.aux_head = nn.Linear(r, vocab_size) if self.cfg.use_aux else None

    # ------------------------------------------------------------------ features
    def _feature_arrays(self, x_np: np.ndarray, main_addrs: np.ndarray):
        """x_np: (B, L) int64. Retourne (row_idx, xvals, positions) aplatis des seuls
        traits actifs et matérialisés."""
        B, L = x_np.shape
        C = self.cfg
        u = x_np.astype(np.uint64)
        zeros = np.zeros_like(u)
        n_prev = max(5, C.bag_lags + 1)
        prev = [zeros] + [np.concatenate([zeros[:, :k], u[:, :-k]], axis=1) if k < L
                          else zeros for k in range(1, n_prev)]
        pos = np.arange(L, dtype=np.uint64)[None, :]
        active_valid = [np.ones_like(u, dtype=bool)]
        for k in range(1, 5):
            active_valid.append(np.broadcast_to(pos >= k, (B, L)))

        content_np = self.content.detach().cpu().numpy()
        content_u = content_np[u] > 0

        addr_list, x_list, act_list = [], [], []
        # poids AXONE des n-grammes 1..4 : 1.15, 1.65, 2.05, 2.35
        ng_weights = [1.15, 1.65, 2.05, 2.35]
        for n in range(1, C.max_ngram + 1):
            h = _mix64(u + _U64(0x1000 + n))
            for j in range(1, n):
                h = h ^ _mix64(prev[j] + _U64(0x2000 + n * 31 + j))
                h = _mix64(h + prev[j])
            h = _mix64(h + _U64(n))
            addr_list.append((h % _U64(C.main_micro_capacity)).astype(np.int64))
            x_list.append(np.full((B, L), ng_weights[n - 1], dtype=np.float32))
            act_list.append(active_valid[n - 1])
        # jeton -2 (0.45), saut (-3, dernier) (0.8), jeton -3 (0.25)
        h = _mix64(prev[2] + _U64(0x3333))
        addr_list.append((h % _U64(C.main_micro_capacity)).astype(np.int64))
        x_list.append(np.full((B, L), 0.45, dtype=np.float32))
        act_list.append(active_valid[2])
        h = _mix64(_mix64(prev[3] + _U64(0x4444)) ^ _mix64(u + _U64(0x4445)))
        addr_list.append((h % _U64(C.main_micro_capacity)).astype(np.int64))
        x_list.append(np.full((B, L), 0.8, dtype=np.float32))
        act_list.append(active_valid[3])
        h = _mix64(prev[3] + _U64(0x3555))
        addr_list.append((h % _U64(C.main_micro_capacity)).astype(np.int64))
        x_list.append(np.full((B, L), 0.25, dtype=np.float32))
        act_list.append(active_valid[3])
        # sac de jetons de contenu récents, distincts (0.16)
        for lag in range(0, C.bag_lags):
            tok = u if lag == 0 else prev[lag]
            act = content_u if lag == 0 else (content_u & (pos >= lag))
            if lag > 0:
                # retire les jetons déjà vus dans les lags plus récents
                dup = np.zeros_like(act)
                for j in range(lag):
                    pj = u if j == 0 else prev[j]
                    dup |= (tok == pj)
                act = act & ~dup
            h = _mix64(tok + _U64(0x5000))
            addr_list.append((h % _U64(C.main_micro_capacity)).astype(np.int64))
            x_list.append(np.full((B, L), 0.16, dtype=np.float32))
            act_list.append(act)
        # suffixe / préfixe du dernier jeton (longueur > 4) : 0.2 / 0.15
        lengths = self.token_len.detach().cpu().numpy()
        len_u = lengths[u]
        long_enough = (len_u > 4)
        h = _mix64(u + _U64(0x6611))
        addr_list.append((h % _U64(C.main_micro_capacity)).astype(np.int64))
        x_list.append(np.full((B, L), 0.2, dtype=np.float32))
        act_list.append(long_enough & content_u)
        h = _mix64(u + _U64(0x6622))
        addr_list.append((h % _U64(C.main_micro_capacity)).astype(np.int64))
        x_list.append(np.full((B, L), 0.15, dtype=np.float32))
        act_list.append(long_enough & content_u)

        Fn = len(addr_list)
        addr = np.stack(addr_list, axis=-1)  # (B, L, Fn)
        xv = np.stack(x_list, axis=-1)
        act = np.stack(act_list, axis=-1)
        # position plate B*L puis trait
        pos_idx = np.repeat(np.arange(B * L, dtype=np.int64), Fn)
        a_flat = addr.reshape(-1)
        x_flat = xv.reshape(-1)
        act_flat = act.reshape(-1)
        if main_addrs is None:
            keep = act_flat
            return a_flat[keep].astype(np.int64), x_flat[keep], pos_idx[keep], None
        # adresses matérialisées (triées) -> index de ligne
        idx = np.searchsorted(main_addrs, a_flat.astype(np.int32))
        inside = idx < main_addrs.size
        safe = np.where(inside, idx, 0)
        found = inside & (main_addrs[safe] == a_flat.astype(np.int32)) if main_addrs.size else np.zeros_like(act_flat)
        keep = act_flat & found
        return idx[keep].astype(np.int64), x_flat[keep], pos_idx[keep], keep.reshape(B, L, Fn)

    @torch.no_grad()
    def _route(self, x: torch.Tensor, collect_stats: bool = False):
        C = self.cfg
        B, L = x.shape
        # signal 256-D : moyenne pondérée récursive des embeddings de hachage des jeton recents
        xw = self.token_emb[x]  # (B,L,256) déjà pondéré par contenu (0.1 mot vide)
        W = C.routing_window
        wlag = torch.linspace(0.65, 1.0, W)
        kernel = wlag.view(1, 1, W).expand(256, 1, W).contiguous()
        sig = F.conv1d(xw.transpose(1, 2), kernel, padding=W - 1, groups=256)[:, :, :L]
        sig = F.normalize(sig.transpose(1, 2), dim=-1)  # (B,L,256)
        cos = sig @ self.centroids.T  # (B,L,72)
        # score mots-clés : présence de radicaux du jeton dans les 8 derniers pas
        content_x = self.content[x]  # (B,L)
        match_x = self.match_mat[x] * content_x.unsqueeze(-1)  # (B,L,72)
        Wk = 8
        ones = torch.ones(72, 1, Wk)
        matched = F.conv1d(match_x.transpose(1, 2), ones, padding=Wk - 1, groups=72)[:, :, :L].transpose(1, 2)
        ncont = F.conv1d(content_x.unsqueeze(1), torch.ones(1, 1, Wk), padding=Wk - 1)[:, :, :L].transpose(1, 2)
        kw = torch.clamp(matched / torch.sqrt(torch.clamp(ncont, min=1.0, max=12.0)), max=1.0)
        base = 0.62 * cos + 0.38 * kw  # (B,L,72)
        # familles : 0.72 * meilleur + 0.28 * moyenne des 3 meilleurs
        fam_scores = []
        for members in self.family_members:
            vals = base[..., members.to(base.device)]
            topk = min(3, vals.shape[-1])
            fam_scores.append(0.72 * vals.max(dim=-1).values + 0.28 * vals.topk(topk, dim=-1).values.mean(dim=-1))
        fam_scores = torch.stack(fam_scores, dim=-1)  # (B,L,5)
        best_fam = fam_scores.argmax(dim=-1)  # (B,L)
        fam_onehot = F.one_hot(best_fam, 5).float()
        bonus = 0.015 * (fam_onehot @ self.family_mask.T)  # (B,L,72)
        score = base + bonus
        # voisinage : proximité = 0.72*score + 0.28*cos(ancre, candidat)
        anchor = base.argmax(dim=-1)  # (B,L)
        cos_anchor = self.cent_norm[anchor]  # (B,L,72)
        prox = 0.72 * score + 0.28 * cos_anchor
        K = min(C.candidate_limit, 72)
        top_prox, top_ids = prox.topk(K, dim=-1)  # (B,L,K)
        top_score, order = score.gather(-1, top_ids).topk(min(3, K), dim=-1)  # (B,L,3)
        top_id = top_ids.gather(-1, order)
        # softmax sur le voisinage (température 0.07)
        cand_mask = torch.zeros_like(score, dtype=torch.bool)
        cand_mask.scatter_(-1, top_ids, True)
        masked_score = score.masked_fill(~cand_mask, -1e9)
        probs_all = torch.softmax(masked_score / C.router_temp, dim=-1)
        top_prob = probs_all.gather(-1, top_id[..., :1])  # (B,L,1)
        probs3 = probs_all.gather(-1, top_id)  # (B,L,3)
        fallback = top_score[..., 0] < C.fallback_threshold
        uncertain = (~fallback) & (top_prob[..., 0] < C.uncertainty_threshold)
        gaps = top_score[..., :1] - top_score
        sel_mask = torch.zeros_like(top_score, dtype=torch.bool)
        sel_mask[..., 0] = True
        sel_mask[..., 1:] = (probs3[..., 1:] >= 0.1) & (gaps[..., 1:] < 0.12)
        sel_mask = sel_mask & uncertain.unsqueeze(-1)
        sel_mask[..., 0] |= (~fallback)
        # certain : seul le meilleur reste (mask des autres)
        certain_only_top = (~uncertain) & (~fallback)
        sel_mask[..., 1:] &= ~certain_only_top.unsqueeze(-1)
        w_sq = (probs3.clamp_min(0.0) ** 2) * sel_mask.float()
        w_sum = w_sq.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        chosen_w = w_sq / w_sum
        chosen_ids = top_id.clone()
        # généraliste si aucun voisin fiable : T-0001, poids 0.55
        if fallback.any():
            gen = self.generalist_idx
            chosen_ids[..., 0] = torch.where(fallback, torch.full_like(chosen_ids[..., 0], gen), chosen_ids[..., 0])
            chosen_w = torch.where(fallback.unsqueeze(-1),
                                   torch.zeros_like(chosen_w).scatter(-1, torch.zeros_like(chosen_ids[..., :1]), C.generalist_weight),
                                   chosen_w)
        stats = {}
        if collect_stats:
            stats = {
                "cos_top": float(cos.max(dim=-1).values.mean()),
                "base_top": float(base.max(dim=-1).values.mean()),
                "fallback_rate": float(fallback.float().mean()),
                "uncertain_rate": float(uncertain.float().mean()),
                "family_hist": torch.bincount(best_fam.reshape(-1), minlength=5).cpu().tolist(),
                "n_active_experts": float((chosen_w > 0).sum(dim=-1).float().mean()),
                "top_expert_hist": torch.bincount(chosen_ids[..., 0].reshape(-1), minlength=72).cpu().tolist(),
            }
        return chosen_ids, chosen_w, stats

    def token_list_binding(self, tokens: list[str]) -> None:
        self.token_strings = list(tokens)

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor, h: torch.Tensor, collect_stats: bool = False):
        C = self.cfg
        B, L, D = h.shape
        x_np = x.detach().cpu().numpy().astype(np.int64)
        # routeur
        if C.use_routing and C.use_experts:
            chosen_ids, chosen_w, rstats = self._route(x, collect_stats=collect_stats)
        else:
            # pas de routage : généraliste seul, poids 0.55 (comme le repli AXONE)
            chosen_ids = torch.full((B, L, 3), self.generalist_idx, dtype=torch.long)
            chosen_w = torch.zeros(B, L, 3)
            chosen_w[..., 0] = C.generalist_weight
            rstats = {}
        # micro-neurones principaux
        r = C.micro_dim
        z_main = h.new_zeros(B * L, r)
        main_rows = None
        main_x = None
        self.last_main_rows = None
        self.last_expert_rows = None
        if C.use_main and self.main_table is not None:
            if self.main_addrs.size == 0:
                row_idx, xvals, pos_idx = np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.int64)
            else:
                row_idx, xvals, pos_idx, _ = self._feature_arrays(x_np, self.main_addrs)
            # suivi des adresses touchées
            if row_idx.size:
                touched = np.zeros(self.main_addrs.size, dtype=bool)
                touched[row_idx] = True
                self.main_touched.copy_(self.main_touched | torch.from_numpy(touched).to(self.main_touched.device))
            main_rows = torch.from_numpy(row_idx).long()
            if row_idx.size:
                self.last_main_rows = torch.unique(main_rows)
            main_x = torch.from_numpy(xvals).float()
            pos_t = torch.from_numpy(pos_idx).long()
            if main_rows.numel():
                rows = self.main_table.index_select(0, main_rows)
                a = torch.tanh(rows[:, 0] * main_x + rows[:, 1])
                z_main = z_main.index_add(0, pos_t, a.unsqueeze(-1) * rows[:, 2:])
        z_main = z_main.view(B, L, r)
        # micro-neurones experts (unigramme + croisement expert x dernier jeton)
        z_exp = h.new_zeros(B, L, r)
        exp_rows_used = None
        exp_slots = None
        if C.use_experts and self.expert_table is not None:
            xt = x  # (B,L)
            for k in range(chosen_ids.shape[-1]):
                ek = chosen_ids[..., k]
                wk = chosen_w[..., k]
                mask = wk > 0
                if not mask.any():
                    continue
                rn1 = self.exp_row_n1[ek, xt]  # (B,L)
                re1 = self.exp_row_e1[ek, xt]
                rows1 = self.expert_table.index_select(0, rn1.reshape(-1)).view(B, L, 2 + r)
                rows2 = self.expert_table.index_select(0, re1.reshape(-1)).view(B, L, 2 + r)
                a1 = torch.tanh(rows1[..., 0] * 1.15 + rows1[..., 1])
                a2 = torch.tanh(rows2[..., 0] * 0.75 + rows2[..., 1])
                zk = a1.unsqueeze(-1) * rows1[..., 2:] + a2.unsqueeze(-1) * rows2[..., 2:]
                z_exp = z_exp + (zk * (wk * mask.float()).unsqueeze(-1))
                if exp_rows_used is None:
                    exp_rows_used = [mask]
                    exp_slots = [(rn1, re1)]
                else:
                    exp_rows_used.append(mask)
                    exp_slots.append((rn1, re1))
            if exp_slots is not None:
                touched = torch.zeros_like(self.expert_touched)
                used_rows = []
                for mask, (rn1, re1) in zip(exp_rows_used, exp_slots):
                    r_used = torch.cat([rn1[mask], re1[mask]])
                    used_rows.append(r_used)
                    touched[r_used] = True
                self.expert_touched.copy_(self.expert_touched | touched)
                if used_rows:
                    self.last_expert_rows = torch.unique(torch.cat(used_rows))
        delta_main = self.W_main(z_main) if C.use_main else torch.zeros_like(h)
        delta_exp = self.W_exp(z_exp) if C.use_experts else torch.zeros_like(h)
        delta = C.main_coef * delta_main + C.expert_coef * delta_exp
        h_out = h + self.gate * delta
        z_comb = C.main_coef * z_main + C.expert_coef * z_exp
        aux_logits = self.aux_head(z_comb) if self.aux_head is not None else None
        info = {"routing": rstats, "z_comb": z_comb}
        if aux_logits is not None:
            info["aux_logits"] = aux_logits
        return h_out, info

    def stats(self) -> dict:
        out = {
            "gate_abs_mean": float(self.gate.detach().abs().mean()),
            "gate_norm": float(self.gate.detach().norm()),
            "gate_nonzero": int((self.gate.detach() != 0).sum()),
            "main_rows_materialized": int(self.main_addrs.size),
            "main_rows_touched": int(self.main_touched.sum()),
            "expert_rows_materialized": int(self.expert_touched.numel()),
            "expert_rows_touched": int(self.expert_touched.sum()),
            "main_micro_address_space": int(self.cfg.main_micro_capacity),
            "expert_micro_address_space_per_expert": int(self.cfg.expert_micro_capacity),
        }
        if self.main_table is not None:
            out["main_v_norm"] = float(self.main_table[:, 2:].detach().norm())
            out["main_gain_range"] = [float(self.main_table[:, 0].detach().min()),
                                      float(self.main_table[:, 0].detach().max())]
        if self.expert_table is not None:
            out["expert_v_norm"] = float(self.expert_table[:, 2:].detach().norm())
        return out


def sampled_softmax_loss(aux_logits: torch.Tensor, targets: torch.Tensor,
                         n_hard: int = 12, n_rand: int = 4,
                         generator: torch.Generator | None = None) -> torch.Tensor:
    """Softmax échantillonnée AXONE : 1 cible + 12 négatifs durs + 4 aléatoires."""
    B, L, V = aux_logits.shape
    flat = aux_logits.reshape(-1, V)
    tgt = targets.reshape(-1)
    masked = flat.detach().clone()
    masked.scatter_(1, tgt.unsqueeze(1), -1e9)
    hard = masked.topk(n_hard, dim=-1).indices
    rand = torch.randint(0, V, (tgt.numel(), n_rand), generator=generator)
    ids = torch.cat([tgt.unsqueeze(1), hard, rand], dim=1)
    sel = flat.gather(1, ids)
    loss = torch.logsumexp(sel, dim=-1) - sel[:, 0]
    return loss.mean()
