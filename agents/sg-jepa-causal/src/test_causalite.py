"""Test automatique de causalite (bloquant, pytest).

Pour chaque bras (ctrl, d_mlp384, sgjepa_gru) et chaque position t du lot,
on modifie tous les tokens futurs (t+1 et suivants) et on verifie que les
logits aux positions <= t ne changent jamais (ecart max exactement 0.0).

Note : la porte du pont SG-JEPA est initialisee a 0. Pour exercer reellement
le chemin d'injection (sinon tout ecart serait masque par gate=0), la porte
est fixee a une valeur non nulle deterministe (1.0) avant le test. Le bras
d_mlp384 a deja une porte 0,1 non nulle. Le bras ctrl n'a pas de couche.

Execution : pytest -q src/test_causalite.py  (ou via src/test_sgjepa.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_base_model, load_tokenizer, load_corpus  # noqa: E402
from pulse.tokenizer import token_batch  # noqa: E402
from sgjepa_data import word_index_batch  # noqa: E402
from sgjepa_model import PulseSGJEPA  # noqa: E402
from train_sgjepa import DMLPModel  # noqa: E402

BATCH = 2
SEQ = 32
REAL_BATCH_STEP = 3601
SEED = 0


def _build_models():
    tok = load_tokenizer()
    models = {}
    base_ctrl, _ = load_base_model(SEED)
    models["ctrl"] = PulseSGJEPA(base_ctrl, seed=SEED, variant="ctrl", tok=tok)
    base_mlp, _ = load_base_model(SEED)
    models["d_mlp384"] = DMLPModel(base_mlp)
    base_sg, _ = load_base_model(SEED)
    sg = PulseSGJEPA(base_sg, seed=SEED, variant="sgjepa_gru", tok=tok)
    # Porte non nulle deterministe : rend le test sensible a toute fuite.
    with torch.no_grad():
        sg.injector.gate.fill_(1.0)
    models["sgjepa_gru"] = sg
    for m in models.values():
        m.eval()
    return models, tok


@torch.no_grad()
def run_causalite_test(seed: int = SEED, batch: int = BATCH, seq: int = SEQ,
                       real_batch_step: int = REAL_BATCH_STEP) -> dict:
    torch.manual_seed(seed)
    data = load_corpus()
    x, _, _ = token_batch(data, batch, seq, real_batch_step, seed=seed)
    # Tokens futurs de remplacement,valides dans le vocabulaire BPE (1024).
    ar = torch.arange(seq).unsqueeze(0)
    models, tok = _build_models()
    out = {"batch": batch, "seq": seq, "real_batch_step": real_batch_step,
           "seed": seed, "gate_sgjepa_test": 1.0, "arms": {}}
    for arm, model in models.items():
        widx0, _ = word_index_batch(x, tok)
        base = model(x, word_index=widx0)["logits"]
        max_diff = 0.0
        worst = None
        n_checks = 0
        for t in range(seq - 1):
            xp = x.clone()
            # Remplace x[t+1:] par des tokens differents et varies.
            repl = (xp[:, t + 1:] + 137 + 17 * ar[:, t + 1:]) % 1024
            xp[:, t + 1:] = repl
            widxp, _ = word_index_batch(xp, tok)
            logits_p = model(xp, word_index=widxp)["logits"]
            diff = (base[:, : t + 1] - logits_p[:, : t + 1]).abs().max().item()
            n_checks += 1
            if diff > max_diff:
                max_diff = diff
                worst = t
        out["arms"][arm] = {
            "max_abs_diff_logits_past": float(max_diff),
            "worst_t": worst,
            "positions_t_checked": n_checks,
            "causal": bool(max_diff == 0.0),
        }
    out["passed"] = all(v["causal"] for v in out["arms"].values())
    return out


def test_causalite_logits():
    res = run_causalite_test()
    for arm, info in res["arms"].items():
        assert info["causal"], (
            f"fuite causale dans {arm}: ecart max {info['max_abs_diff_logits_past']} "
            f"a t={info['worst_t']}"
        )


if __name__ == "__main__":
    import json
    print(json.dumps(run_causalite_test(), ensure_ascii=False, indent=2))
