"""Test leger : les optimisations donnent exactement les memes bits.

Execute le banc reel systeme-deux-phases (2 pas chronometres, 1 d'echauffement)
avec les leviers par defaut puis avec --optimisations aucune, et verifie que
SHA256 du modele, SHA256 des optimiseurs AdamW et SHA256 des pertes sont
identiques.  Machine partagee : le temps n'est pas teste ici.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[4]
TOOLS = WORKSPACE / "moteur-ram" / "agents" / "moteur-ram" / "tools"
BENCH = TOOLS / "bench_systeme.py"


def run(leveaux: str, out: Path) -> dict:
    cmd = [sys.executable, str(BENCH), "--leveaux", leveaux, "--steps", "2",
           "--warmup", "1", "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"banc en echec ({leveaux}): {r.stderr[-500:]}")
    return json.loads(out.read_text(encoding="utf-8"))


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="test_optim_bits_"))
    base = run("", tmp / "base.json")
    tout = run("tout", tmp / "tout.json")
    checks = {
        "modele_identique": base["model_sha256"] == tout["model_sha256"],
        "optimiseurs_identiques": base["optimizers_sha256"] == tout["optimizers_sha256"],
        "pertes_identiques": base["pertes_sha256"] == tout["pertes_sha256"],
        "records_identiques": base["records"] == tout["records"],
    }
    print(json.dumps({"base": {k: base[k] for k in ("model_sha256", "optimizers_sha256", "pertes_sha256")},
                      "tout": {k: tout[k] for k in ("model_sha256", "optimizers_sha256", "pertes_sha256")},
                      "checks": checks}, indent=2))
    ok = all(checks.values())
    print("PASS" if ok else "FAIL")
    for f in ("base.json", "tout.json"):
        (tmp / f).unlink(missing_ok=True)
    try:
        tmp.rmdir()
    except OSError:
        pass
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
