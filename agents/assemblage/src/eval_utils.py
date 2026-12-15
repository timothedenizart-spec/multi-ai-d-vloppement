"""Évaluation unique du banc : bpc, top-1, temps par passage."""
from __future__ import annotations

import math
import time
from typing import Callable

import torch
import torch.nn.functional as F


def evaluate_split(
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    ids: torch.Tensor,
    nchars: int,
    seq_len: int,
    batch_size: int = 64,
    repeats: int = 1,
    timer: bool = False,
):
    """Évalue une passe complète sans chevauchement sur un split.

    bpc = somme des NLL en bits / nombre de caractères du split.
    """
    starts = list(range(0, len(ids) - seq_len - 1, seq_len))
    pass_times = []
    result = None
    with torch.inference_mode():
        for _ in range(max(1, repeats)):
            total_nll = 0.0
            correct = 0
            total = 0
            t0 = time.perf_counter()
            for k in range(0, len(starts), batch_size):
                bs = starts[k : k + batch_size]
                x = torch.stack([ids[i : i + seq_len] for i in bs])
                y = torch.stack([ids[i + 1 : i + seq_len + 1] for i in bs])
                logits = forward_fn(x)
                nll = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    y.reshape(-1),
                    reduction="sum",
                )
                total_nll += float(nll.item())
                correct += int((logits.argmax(-1) == y).sum().item())
                total += int(y.numel())
            dt = time.perf_counter() - t0
            pass_times.append(dt)
            result = {
                "bpc": total_nll / math.log(2) / nchars,
                "top1": correct / max(total, 1),
                "tokens_evaluated": total,
                "chars": nchars,
                "windows": len(starts),
            }
    pass_times.sort()
    result["pass_seconds_median"] = pass_times[len(pass_times) // 2]
    result["pass_seconds_all"] = pass_times if timer else None
    return result
