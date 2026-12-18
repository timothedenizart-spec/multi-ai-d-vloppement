"""Couche 1 : detection d'ignorance (« je ne sais pas »).

Le modele produit une distribution sur les jetons. On calcule une confiance
(moyenne de -log p(top1), ou entropie, ou max prob). Sous un seuil : le modele
repond. Au-dessus : il cherche sur Wikipedia.

Les metriques separees : taux de declenchement a tort (il savait, mais il
cherche) et taux d'oubli (il ne savait pas, mais il a repondu quand meme).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class IgnoranceConfig:
    feature: str = "mean_neg_logprob"   # "mean_neg_logprob" | "mean_entropy" | "mean_max_prob"
    threshold: float = 1.5
    direction: str = "above_means_search"  # "above_means_search" ou "below_means_search"


def confidence_features(logits: torch.Tensor, mask: torch.Tensor | None = None) -> dict:
    """logits : [N, V] ou [B, T, V]. Retourne les confiances moyennes."""
    if logits.dim() == 3:
        logits = logits.reshape(-1, logits.shape[-1])
        if mask is not None:
            mask = mask.reshape(-1)
    logp = F.log_softmax(logits, dim=-1)
    p = logp.exp()
    neg_lp = -(logp * p).sum(dim=-1)          # = entropie
    top_p = p.max(dim=-1).values
    # -log p(top1)
    neg_log_top = -logp.max(dim=-1).values
    entropy = neg_lp
    if mask is not None and mask.numel() > 0:
        m = mask.to(logits.dtype)
        denom = m.sum().clamp_min(1.0)
        return {
            "mean_neg_logprob": float((neg_log_top * m).sum() / denom),
            "mean_entropy": float((entropy * m).sum() / denom),
            "mean_max_prob": float((top_p * m).sum() / denom),
        }
    return {
        "mean_neg_logprob": float(neg_log_top.mean()),
        "mean_entropy": float(entropy.mean()),
        "mean_max_prob": float(top_p.mean()),
    }


def _feature_value(feats: dict, name: str) -> float:
    if name not in feats:
        raise KeyError(f"feature inconnue : {name}")
    return float(feats[name])


class IgnoranceGate:
    def __init__(self, config: IgnoranceConfig | None = None):
        self.cfg = config or IgnoranceConfig()

    def decide(self, feats: dict) -> str:
        """Retourne 'answer' (il sait) ou 'search' (il ne sait pas)."""
        v = _feature_value(feats, self.cfg.feature)
        above = v > self.cfg.threshold
        if self.cfg.direction == "above_means_search":
            return "search" if above else "answer"
        return "answer" if above else "search"

    def calibrate(self, known: list[dict], unknown: list[dict]) -> float:
        """Choisit le seuil qui maximise l'equilibre (vrais positifs + vrais negatifs)."""
        vals = sorted({_feature_value(f, self.cfg.feature) for f in known + unknown})
        if len(vals) < 2:
            return self.cfg.threshold
        cands = [vals[0] - 1e-9] + [(a + b) / 2 for a, b in zip(vals, vals[1:])] + [vals[-1] + 1e-9]
        best_t, best_score = self.cfg.threshold, -1.0
        for t in cands:
            self.cfg.threshold = t
            good = sum(1 for f in known if self.decide(f) == "answer")
            good += sum(1 for f in unknown if self.decide(f) == "search")
            score = good / max(1, len(known) + len(unknown))
            if score > best_score:
                best_score, best_t = score, t
        self.cfg.threshold = best_t
        return best_t


def rate_errors(gate: IgnoranceGate, labeled: list[tuple[dict, bool]]) -> dict:
    """labeled : (features, le_modele_savait). Retourne les taux d'erreur."""
    n_knew = n_unknown = 0
    false_trigger = missed = 0
    for feats, knew in labeled:
        dec = gate.decide(feats)
        if knew:
            n_knew += 1
            if dec == "search":
                false_trigger += 1
        else:
            n_unknown += 1
            if dec == "answer":
                missed += 1
    return {
        "n_knew": n_knew, "n_unknown": n_unknown,
        "false_trigger_rate": (false_trigger / n_knew) if n_knew else None,
        "missed_rate": (missed / n_unknown) if n_unknown else None,
        "false_trigger_count": false_trigger, "missed_count": missed,
        "threshold": gate.cfg.threshold, "feature": gate.cfg.feature,
    }
