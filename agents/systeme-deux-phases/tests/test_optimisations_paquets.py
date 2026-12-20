"""Test leger du levier ``paquets`` : identite au bit pres sur de vrais pas.

1. Banc reel 3 pas (+1 echauffement) : leviers d'origine (delta-ctm, gru-fusion,
   stats) contre le defaut ``tout`` (les 3 + paquets).  Compare SHA256 du
   modele, des 3 optimiseurs AdamW, des pertes, et les records complets.
2. Run complet phase1_train.py de 3 pas (--fresh) avec le chemin d'origine puis
   avec ``tout`` : checkpoint, optimiseurs, journal et resultats identiques.
3. Reprise sur un checkpoint reel (copie de work/phase1_100m/checkpoint.pt) :
   2 pas depuis le checkpoint avec l'ancien chemin puis avec ``paquets`` ;
   meme etat de modele, memes optimiseurs, memes pertes.

Usage : python agents/systeme-deux-phases/tests/test_optimisations_paquets.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve()
AGENT = HERE.parents[1]
SRC = AGENT / "src"
TOOLS = AGENT / "tools"
WORKSPACE = HERE.parents[4]
sys.path.insert(0, str(SRC))

from optimisations import LEVIERS, LEVIERS_PROUVES, parser_leveaux  # noqa: E402

ANCIEN = "delta-ctm,gru-fusion,stats"
NOUVEAU = "delta-ctm,gru-fusion,stats,paquets"


def corpus_frwiki() -> Path:
    for p in (AGENT / "work" / "shards" / "frwiki_livres_100m",
              WORKSPACE / "systeme-deux-phases" / "agents" / "systeme-deux-phases"
              / "work" / "shards" / "frwiki_livres_100m"):
        if (p / "manifest.json").exists():
            return p
    raise FileNotFoundError("corpus frwiki_livres_100m introuvable")


def checkpoint_reel() -> Path:
    for p in (AGENT / "work" / "phase1_100m" / "checkpoint.pt",
              WORKSPACE / "systeme-deux-phases" / "agents" / "systeme-deux-phases"
              / "work" / "phase1_100m" / "checkpoint.pt"):
        if p.exists():
            return p
    raise FileNotFoundError("checkpoint reel phase1_100m introuvable")


def hash_structure(obj) -> str:
    h = hashlib.sha256()

    def rec(o, path: str) -> None:
        if torch.is_tensor(o):
            h.update(path.encode())
            h.update(str(tuple(o.shape)).encode())
            h.update(str(o.dtype).encode())
            h.update(o.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(o, dict):
            for k in sorted(o, key=str):
                rec(o[k], path + "/" + str(k))
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                rec(v, path + f"/{i}")
        else:
            h.update(path.encode())
            h.update(repr(o).encode())

    rec(obj, "")
    return h.hexdigest()


def run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"commande en echec ({r.returncode}) : {' '.join(cmd)}\n{r.stdout[-800:]}\n{r.stderr[-1200:]}")


def records_core(path: Path) -> list[dict]:
    keep = ("step", "l_lm", "l_rec", "l_jepa", "total", "gardiens", "portes")
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out.append({k: rec[k] for k in keep})
    return out


def test_banc(tmp: Path) -> dict:
    bench = TOOLS / "bench_systeme.py"
    res = {}
    for nom, lev in (("ancien", ANCIEN), ("nouveau", NOUVEAU)):
        out = tmp / f"bench_{nom}.json"
        run([sys.executable, str(bench), "--leveaux", lev, "--steps", "3", "--warmup", "1",
             "--start-step", "1234", "--out", str(out)])
        res[nom] = json.loads(out.read_text(encoding="utf-8"))
    a, b = res["ancien"], res["nouveau"]
    ecart = 0.0
    for ra, rb in zip(a["records"], b["records"]):
        for k in ("l_lm", "l_rec", "l_jepa", "total"):
            ecart = max(ecart, abs(float(ra[k]) - float(rb[k])))
    checks = {
        "modele_identique": a["model_sha256"] == b["model_sha256"],
        "optimiseurs_identiques": a["optimizers_sha256"] == b["optimizers_sha256"],
        "pertes_identiques": a["pertes_sha256"] == b["pertes_sha256"],
        "records_identiques": a["records"] == b["records"],
        "ecart_max_pertes": ecart,
        "ecart_zero": ecart == 0.0,
    }
    return {"checks": checks, "model_sha256": b["model_sha256"],
            "optimizers_sha256": b["optimizers_sha256"], "pertes_sha256": b["pertes_sha256"]}


def test_cli_court(tmp: Path, corpus: Path) -> dict:
    train = SRC / "phase1_train.py"
    res = {}
    for nom, lev in (("ancien", ANCIEN), ("nouveau", NOUVEAU)):
        out = tmp / f"cli_{nom}"
        run([sys.executable, str(train), "--steps", "3", "--threads", "1", "--seed", "0",
             "--corpus", str(corpus), "--out", str(out), "--fresh", "--etape", "5",
             "--checkpoint-every", "3", "--pas-de-mesure", "--optimisations", lev])
        ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
        res[nom] = {
            "model": hash_structure(ck["model"]),
            "optimizers": hash_structure(ck["optimizers"]),
            "records": records_core(out / "journal.jsonl"),
            "resultat": json.loads((out / "resultat.json").read_text(encoding="utf-8")),
        }
    a, b = res["ancien"], res["nouveau"]
    checks = {
        "modele_identique": a["model"] == b["model"],
        "optimiseurs_identiques": a["optimizers"] == b["optimizers"],
        "journal_identique": a["records"] == b["records"],
        "pertes_fin_identiques": a["resultat"]["pertes_fin"] == b["resultat"]["pertes_fin"],
        "checkpoint_sha_identique": a["resultat"]["checkpoint_sha256"] == b["resultat"]["checkpoint_sha256"],
        "optimisations_activees": b["resultat"].get("optimisations") == list(parser_leveaux(NOUVEAU)),
        "verdict_reussi": b["resultat"]["verdict"] == "reussi",
    }
    return {"checks": checks, "model_sha256": b["resultat"]["checkpoint_sha256"],
            "optimisations": b["resultat"].get("optimisations")}


def test_reprise(tmp: Path, corpus: Path, ckpt_source: Path) -> dict:
    train = SRC / "phase1_train.py"
    # Instantane unique : le checkpoint reel peut avancer pendant le test.
    snapshot = tmp / "source_snapshot.pt"
    shutil.copy2(ckpt_source, snapshot)
    ck0 = torch.load(snapshot, map_location="cpu", weights_only=False)
    step0 = int(ck0["step"])
    res = {}
    for nom, lev in (("ancien", ANCIEN), ("nouveau", NOUVEAU)):
        out = tmp / f"reprise_{nom}"
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(snapshot, out / "checkpoint.pt")
        run([sys.executable, str(train), "--steps", str(step0 + 2), "--slice-start", str(step0),
             "--threads", "1", "--seed", "0", "--corpus", str(corpus), "--out", str(out),
             "--etape", "5", "--checkpoint-every", "2", "--pas-de-mesure",
             "--optimisations", lev])
        ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
        res[nom] = {
            "model": hash_structure(ck["model"]),
            "optimizers": hash_structure(ck["optimizers"]),
            "records": records_core(out / "journal.jsonl"),
            "resultat": json.loads((out / "resultat.json").read_text(encoding="utf-8")),
        }
    a, b = res["ancien"], res["nouveau"]
    ecart = 0.0
    for ra, rb in zip(a["records"], b["records"]):
        for k in ("l_lm", "l_rec", "l_jepa", "total"):
            ecart = max(ecart, abs(float(ra[k]) - float(rb[k])))
    checks = {
        "reprise_effective": bool(b["resultat"].get("reprise")) and b["resultat"].get("pas_faits_dans_processus") == 2,
        "step_depart": step0,
        "modele_identique": a["model"] == b["model"],
        "optimiseurs_identiques": a["optimizers"] == b["optimizers"],
        "journal_identique": a["records"] == b["records"],
        "ecart_max_pertes": ecart,
        "ecart_zero": ecart == 0.0,
        "checkpoint_sha_identique": a["resultat"]["checkpoint_sha256"] == b["resultat"]["checkpoint_sha256"],
        "verdict_reussi": b["resultat"]["verdict"] == "reussi",
    }
    return {"checks": checks, "model_sha256": b["resultat"]["checkpoint_sha256"], "step_depart": step0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    corpus = corpus_frwiki()
    ckpt = Path(args.checkpoint) if args.checkpoint else checkpoint_reel()
    tmp = Path(tempfile.mkdtemp(prefix="test_paquets_"))
    result = {"test": "optimisations_paquets"}
    ok = True
    try:
        result["leviers"] = list(LEVIERS)
        result["parser_tout"] = list(parser_leveaux("tout"))
        ok &= (result["parser_tout"] == list(LEVIERS_PROUVES)
               and set(LEVIERS) >= {"delta-ctm", "gru-fusion", "stats", "paquets", "eval-paquets"})
        result["banc"] = test_banc(tmp)
        result["cli_court"] = test_cli_court(tmp, corpus)
        result["reprise"] = test_reprise(tmp, corpus, ckpt)
        for section in ("banc", "cli_court", "reprise"):
            ok &= all(v for k, v in result[section]["checks"].items() if isinstance(v, bool))
        result["verdict"] = "PASS" if ok else "FAIL"
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
