"""Valide la branche freebuff/accelerateur-integre (1 thread, sans mesure de temps).

Lance les trois tests bit-exacts sur le code de la branche :
  1. tests/test_paquets_eval_bits.py (mode leger)
  2. tests/test_mots_bits.py
  3. tests/test_optimisations_paquets.py (test leger des optimisations)
Chaque test recoit un fichier de sortie temporaire hors du worktree.  Le script
rend 0 si les trois reussissent, 1 sinon.

Usage :
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python agents/systeme-deux-phases/tools/valider_integration.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve()
AGENT = HERE.parents[1]
REPO = HERE.parents[3]
TESTS = AGENT / "tests"

CAS = (
    ("test_paquets_eval_bits", TESTS / "test_paquets_eval_bits.py"),
    ("test_mots_bits", TESTS / "test_mots_bits.py"),
    ("test_optimisations_paquets", TESTS / "test_optimisations_paquets.py"),
)


def main() -> int:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    resultats = {}
    with tempfile.TemporaryDirectory(prefix="valider_integration_") as td:
        for nom, script in CAS:
            out = Path(td) / f"{nom}.json"
            print(f"\n=== {nom} ===", flush=True)
            r = subprocess.run([sys.executable, str(script), "--out", str(out)],
                               cwd=str(REPO), env=env)
            resultats[nom] = {"rc": r.returncode,
                              "out": str(out),
                              "verdict": (json.loads(out.read_text(encoding="utf-8")).get("verdict")
                                          if out.exists() else None)}
            print(f"--- {nom}: rc={r.returncode} verdict={resultats[nom]['verdict']}", flush=True)
    ok = all(v["rc"] == 0 and v["verdict"] == "PASS" for v in resultats.values())
    print("\n" + json.dumps({"tests": resultats, "verdict": "PASS" if ok else "FAIL"},
                            ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
