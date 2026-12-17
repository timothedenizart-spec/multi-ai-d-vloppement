"""Verification d'evaluation complementaire sur les poids finaux avant/apres (ext 462 + large)."""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
EXEC = AGENT.parent / "etape10-exec"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXEC / "src"))
import accelerateur as acc  # noqa: E402

spec = importlib.util.spec_from_file_location("palier101", EXEC / "src" / "palier101.py")
p101 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p101)


def main():
    torch.set_num_threads(1)
    tok, data = p101.load_inputs()
    tl = p101.load_task_labels()
    cfg = p101.make_cfg(0)
    ck = AGENT / "work" / "avant_apres"
    pr = torch.load(ck / "ckpt_ref.pt", map_location="cpu", weights_only=False)
    pa = torch.load(ck / "ckpt_acc.pt", map_location="cpu", weights_only=False)
    assert acc.hash_etat(pr["model"]) == acc.hash_etat(pa["model"])
    m_ref = p101.build_model(cfg)
    m_ref.load_state_dict(pr["model"], strict=True)
    m_ref.eval()
    m_acc = p101.build_model(cfg)
    acc.activer_modele(m_acc)
    m_acc.load_state_dict(pa["model"], strict=True)
    m_acc.eval()
    rows40 = p101.load_test_rows()
    rows_large = p101.load_test_large_rows()
    rows_ext = p101.load_test_ext_rows()
    res = {"poids_identiques": True}
    for nom, rows in (("test40", rows40), ("test_large", rows_large), ("test_ext", rows_ext)):
        t0 = time.perf_counter()
        r = p101.evaluate_phrases_batched(m_ref, tok, rows, batch_size=16, task_labels=tl)
        t_ref = time.perf_counter() - t0
        t0 = time.perf_counter()
        a = acc.evaluer_phrases(m_acc, tok, rows, batch_size=16, task_labels=tl)
        t_acc = time.perf_counter() - t0
        eq = {k: (r.get(k) == a.get(k)) for k in sorted(set(r) | set(a))}
        res[nom] = {"phrases": len(rows), "ref": r, "acc": a, "egales": all(eq.values()),
                    "detail_egal": eq, "secondes_ref": t_ref, "secondes_acc": t_acc}
        print(nom, "egal:", res[nom]["egales"], "ref", round(t_ref, 2), "s acc",
              round(t_acc, 2), "s", r.get("test_bpc"), flush=True)
    out = AGENT / "mesures" / "verification_eval.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[verifier_eval] ecrit", out, flush=True)


if __name__ == "__main__":
    main()
