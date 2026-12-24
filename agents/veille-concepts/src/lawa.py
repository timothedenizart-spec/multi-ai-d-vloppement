"""LAWA — moyenne uniforme des derniers checkpoints du pont (strict, bit-exact).

Fonction pure `average_state_dicts(dicts)` : pour chaque clé flottante, la somme
est accumulée en float64 (les valeurs float32 y sont exactes), divisée par k,
puis arrondie une seule fois vers le dtype d'origine. C'est la moyenne
arithmétique au sens strict, à arrondi unique et déterministe ; moyenner des
checkpoints identiques redonne exactement le même tenseur au bit près (k=2,4,8).
Les tenseurs non flottants (entiers, booléens) sont repris tels quels.
Les entrées ne sont jamais modifiées.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch


def average_state_dicts(dicts: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Moyenne arithmétique uniforme de k state_dict, au sens strict.

    - k doit être >= 1 ; les clés doivent être identiques dans tous les dicts.
    - tenseurs flottants : somme en float64, division par k, un seul arrondi
      vers le dtype d'origine (résultat nouveau tenseur détaché).
    - tenseurs non flottants : clonés tels quels (pas de moyenne).
    """
    if not dicts:
        raise ValueError("average_state_dicts: liste vide")
    keys = list(dicts[0].keys())
    k = len(dicts)
    out: dict[str, torch.Tensor] = {}
    for key in keys:
        ref = dicts[0][key]
        for d in dicts[1:]:
            if key not in d:
                raise KeyError(f"clé manquante {key!r}")
            t = d[key]
            if t.shape != ref.shape or t.dtype != ref.dtype:
                raise ValueError(f"forme/dtype différent pour {key!r}")
        if ref.is_floating_point():
            acc = dicts[0][key].detach().to(torch.float64).clone()
            for d in dicts[1:]:
                acc = acc + d[key].detach().to(torch.float64)
            out[key] = (acc / float(k)).to(ref.dtype)
        else:
            out[key] = ref.detach().clone()
    return out
