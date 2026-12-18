"""Preuve directe de non-causalite de l'injection SG-JEPA.

Modifie le token x[t+1] (meme mot que x[t]) et mesure l'effet sur les logits
de la position t (qui predisent x[t+1]). ctrl et d_mlp384 : effet 0.0 (causal).
sgjepa_gru : effet non nul (la moyenne de mot utilise h_pre[t+1]).
Usage : python src/verif_leak.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
WORKTREE = AGENT.parents[1]
WS = WORKTREE.parent
RUNS_AGENT = WORKTREE / "agents" / "sg-jepa-runs"
sys.path.insert(0, str(RUNS_AGENT / "src"))
os.environ.setdefault("SGJEPA_WORKSPACE", str(WS))
from common import load_base_model, load_clean_rows, load_inputs  # noqa: E402
from sgjepa_data import word_index_batch  # noqa: E402
from sgjepa_model import PulseSGJEPA  # noqa: E402
from train_sgjepa import DMLPModel  # noqa: E402

CK = RUNS_AGENT / "work" / "checkpoints"
if not CK.exists():
    CK = WS / "sg-jepa-runs" / "agents" / "sg-jepa-runs" / "work" / "checkpoints"


def main() -> int:
    torch.set_num_threads(1)
    tok, _ = load_inputs()
    rows = load_clean_rows("large")
    tests = []
    for r in rows[:12]:
        ids, _ = tok.encode_with_lengths(r["text"])
        if len(ids) < 4:
            continue
        x = torch.tensor([ids], dtype=torch.long)
        wi, _ = word_index_batch(x, tok)
        for t in range(len(ids) - 1):
            if wi[0, t].item() >= 0 and wi[0, t].item() == wi[0, t + 1].item():
                tests.append((r["text"], ids, t))
                break
        if len(tests) >= 3:
            break
    out = {"commands": "python src/verif_leak.py",
           "method": "remplacer x[t+1] par un autre token, lire max|logits[t]-logits'[t]|",
           "cases": [{"text": t[0], "position": t[2],
                      "token_avant": t[1][t[2]], "token_apres": t[1][t[2] + 1]} for t in tests],
           "max_abs_diff_logits_t": {}}
    with torch.no_grad():
        for arm in ("ctrl", "d_mlp384", "sgjepa_gru"):
            base, _ = load_base_model(0)
            m = DMLPModel(base) if arm == "d_mlp384" else PulseSGJEPA(
                base, seed=0, variant=arm, tok=tok)
            payload = torch.load(CK / f"{arm}_s0.pt", map_location="cpu", weights_only=False)
            m.load_state_dict(payload["model"], strict=True)
            m.eval()
            diffs = []
            for _, ids, t in tests:
                x = torch.tensor([ids], dtype=torch.long)
                wi, _ = word_index_batch(x, tok)
                l1 = base(x)["logits"] if arm == "ctrl" else m(x, word_index=wi)["logits"]
                ids2 = list(ids)
                ids2[t + 1] = (ids2[t + 1] + 1) % 900 + 50
                x2 = torch.tensor([ids2], dtype=torch.long)
                wi2, _ = word_index_batch(x2, tok)
                l2 = base(x2)["logits"] if arm == "ctrl" else m(x2, word_index=wi2)["logits"]
                diffs.append(float((l1[0, t] - l2[0, t]).abs().max()))
            out["max_abs_diff_logits_t"][arm] = diffs
    (AGENT / "mesures" / "verif_leak.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
