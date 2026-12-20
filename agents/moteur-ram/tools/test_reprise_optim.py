"""Verifie la reprise depuis un checkpoint reel : origine vs optimisations.

Copie le checkpoint (lecture seule, jamais modifie) dans un dossier temporaire,
charge modele + 3 optimiseurs + RNG, puis execute K pas avec et sans leviers.
Compare les pertes au bit pres, le SHA256 du modele et des optimiseurs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch

WORKSPACE = Path(__file__).resolve().parents[4]
SRC = WORKSPACE / "systeme-deux-phases" / "agents" / "systeme-deux-phases" / "src"
sys.path.insert(0, str(SRC))

import phase1_train as p1  # noqa: E402
from optimisations import Optimisations, parser_leveaux  # noqa: E402
from systeme_common import ASSETS, load_tokenizer, state_hash  # noqa: E402
from systeme_model import build_extended, SystemeEtendu  # noqa: E402
from systeme_corpus import ShardedCorpus  # noqa: E402


def hash_structure(obj) -> str:
    h = hashlib.sha256()

    def rec(o, path):
        if torch.is_tensor(o):
            h.update(path.encode())
            h.update(str(tuple(o.shape)).encode())
            h.update(str(o.dtype).encode())
            h.update(o.detach().contiguous().numpy().tobytes())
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


def run_once(ckpt: Path, leveaux, steps: int) -> dict:
    torch.set_num_threads(1)
    model, _, _ = build_extended(seed=0)
    tok = load_tokenizer()
    model.set_tok(tok)
    model.train()
    labels = torch.tensor(json.loads((ASSETS / "task_labels_v3.json").read_text(encoding="utf-8"))["labels"],
                          dtype=torch.long)
    proj = p1.jepa_projection(0)
    corpus = ShardedCorpus(SRC.parent / "work" / "shards" / "frwiki_livres_100m")
    opts, groups = p1.make_optimizers(model, 3e-3, 0.01)
    opt = Optimisations(leveaux).activer(model, groups)
    active = ["socle", "pont_v6", "jepa", "reconnaissance"]
    ck = p1.load_checkpoint(ckpt, model, opts)
    start = int(ck["step"])
    recs = []
    try:
        for k in range(steps):
            step = start + k
            x, y, _ = corpus.batch(step, 0, 8, 128)
            for o in opts.values():
                o.zero_grad(set_to_none=True)
            l_lm, l_rec, l_jepa = p1.compute_losses(model, x, y, labels, proj)
            total = l_lm + 0.1 * l_rec + 0.1 * l_jepa
            total.backward()
            p1.clip_groups(groups, active, 1.0)
            for o in opts.values():
                o.step()
            recs.append({"step": step, "l_lm": float(l_lm.detach()), "l_rec": float(l_rec.detach()),
                         "l_jepa": float(l_jepa.detach()), "total": float(total.detach())})
    finally:
        opt.fermer()
    return {"start_step": start, "records": recs, "model_sha256": state_hash(model),
            "optimizers_sha256": hash_structure({k: o.state_dict() for k, o in opts.items()})}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(SRC.parent / "work" / "phase1_100m" / "checkpoint.pt"))
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--leveaux", default="tout")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="reprise_optim_"))
    try:
        ck = tmp / "checkpoint.pt"
        shutil.copy2(args.checkpoint, ck)
        base = run_once(ck, (), args.steps)
        opti = run_once(ck, parser_leveaux(args.leveaux), args.steps)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    res = {
        "checkpoint_step": base["start_step"], "steps": args.steps, "leveaux": list(parser_leveaux(args.leveaux)),
        "model_sha256_avant": base["model_sha256"], "model_sha256_apres": opti["model_sha256"],
        "optimizers_sha256_avant": base["optimizers_sha256"], "optimizers_sha256_apres": opti["optimizers_sha256"],
        "pertes_identiques": base["records"] == opti["records"],
        "modele_identique": base["model_sha256"] == opti["model_sha256"],
        "optimiseurs_identiques": base["optimizers_sha256"] == opti["optimizers_sha256"],
        "records_base": base["records"], "records_opt": opti["records"],
    }
    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("checkpoint_step", "steps", "leveaux",
                                          "modele_identique", "optimiseurs_identiques",
                                          "pertes_identiques", "model_sha256_avant")},
                     ensure_ascii=False, indent=2))
    return 0 if (res["modele_identique"] and res["optimiseurs_identiques"] and res["pertes_identiques"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
