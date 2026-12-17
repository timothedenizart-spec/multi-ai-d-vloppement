"""Evaluation val complete (toutes fenetres) : egalite et temps ref vs acc."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch  # noqa: E402

from verif_exec import ETAPE, acc, charger_base, nouveau_modele, p101  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent / "mesures" / "eval_complet.json"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    data = p101.TokenizedCorpus.load(ETAPE / "work" / "e10_tok.pt")
    base = charger_base()
    m_ref, _ = nouveau_modele(base)
    m_acc, _ = nouveau_modele(base)
    acc.activer_modele(m_acc)
    m_ref.eval(); m_acc.eval()
    keys = ("val_loss", "val_bpc", "val_tokens", "val_chars", "windows")
    t0 = time.perf_counter()
    vr = p101.evaluate_val_batched(m_ref, data, max_windows=None, batch_size=32)
    tr = time.perf_counter() - t0
    cache = {}
    t0 = time.perf_counter()
    va = acc.evaluer_val(m_acc, data, max_windows=None, batch_size=32, cache=cache)
    ta = time.perf_counter() - t0
    t0 = time.perf_counter()
    vw = acc.evaluer_val(m_acc, data, max_windows=None, batch_size=32, cache=cache)
    tw = time.perf_counter() - t0
    out = {
        "fenetres": vr["windows"],
        "ref": {k: vr[k] for k in keys},
        "acc_froid": {k: va[k] for k in keys},
        "acc_chaud": {k: vw[k] for k in keys},
        "egales": bool(all(vr[k] == va[k] == vw[k] for k in keys)),
        "s_ref": tr, "s_acc_froid": ta, "s_acc_chaud": tw,
        "acceleration_froid": tr / ta, "acceleration_chaud": tr / tw,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
