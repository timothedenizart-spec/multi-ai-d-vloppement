"""Preuve d'identite du candidat ``mots`` (aucune mesure de temps).

Compare le chemin d'origine ``aucune`` au levier ``mots`` :
  - word_index_batch : meme word_index (torch.equal) et meme max_w sur
    N = 1, 5 et 20 lots reels (pas 1000..1019) ;
  - N = 1, 5 et 20 pas d'entrainement avec le vrai lot 8 x 128, depuis une
    initialisation identique : SHA256 des poids, des 3 optimiseurs AdamW, des
    pertes et des gradients de tous les parametres a chaque pas ; ecart max
    des pertes ;
  - activation / restauration des references word_index_batch.

Usage :
  python agents/systeme-deux-phases/tests/test_mots_bits.py [--out ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch

HERE = Path(__file__).resolve()
AGENT = HERE.parents[1]
SRC = AGENT / "src"
WORKSPACE = HERE.parents[4]
sys.path.insert(0, str(SRC))

import phase1_train as p1  # noqa: E402
import sgjepa_data as sd  # noqa: E402
import systeme_model as sm  # noqa: E402
from optimisations import LEVIERS, LEVIERS_PROUVES, Optimisations, parser_leveaux  # noqa: E402
import mots_fusion  # noqa: E402
from systeme_common import garde_memoire, load_tokenizer, state_hash  # noqa: E402
from systeme_corpus import ShardedCorpus  # noqa: E402
from systeme_model import build_extended  # noqa: E402


def corpus_frwiki() -> Path:
    for p in (AGENT / "work" / "shards" / "frwiki_livres_100m",
              WORKSPACE / "systeme-deux-phases" / "agents" / "systeme-deux-phases"
              / "work" / "shards" / "frwiki_livres_100m"):
        if (p / "manifest.json").exists():
            return p
    raise FileNotFoundError("corpus frwiki_livres_100m introuvable")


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


def hash_grads(model) -> dict:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        if p.grad is None:
            h.update(b"None")
        else:
            g = p.grad.detach().cpu().contiguous()
            h.update(str(tuple(g.shape)).encode())
            h.update(str(g.dtype).encode())
            h.update(g.numpy().tobytes())
    return {"sha256": h.hexdigest()}


def preparer(seed: int = 0):
    torch.set_num_threads(1)
    model, _, _ = build_extended(seed=seed)
    tok = load_tokenizer()
    model.set_tok(tok)
    model.train()
    opts, groups = p1.make_optimizers(model, 3e-3, 0.01)
    return model, tok, opts, groups


def executer(leveaux: tuple[str, ...], n_pas: int, corpus: ShardedCorpus,
             labels: torch.Tensor, proj: torch.Tensor, seed: int = 0,
             start_step: int = 1000) -> dict:
    model, tok, opts, groups = preparer(seed)
    active = ["socle", "pont_v6", "jepa", "reconnaissance"]
    opt = Optimisations(leveaux).activer(model, groups)
    records = []
    grad_shas = {}
    try:
        for k in range(n_pas):
            step = start_step + k
            x, y, _ = corpus.batch(step, seed, 8, 128)
            for o in opts.values():
                o.zero_grad(set_to_none=True)
            l_lm, l_rec, l_jepa = p1.compute_losses(model, x, y, labels, proj)
            total = l_lm + 0.1 * l_rec + 0.1 * l_jepa
            if not bool(torch.isfinite(total)):
                raise RuntimeError(f"perte non finie au pas {step}")
            total.backward()
            grad_shas[str(step)] = hash_grads(model)
            p1.clip_groups(groups, active, 1.0)
            for o in opts.values():
                o.step()
            records.append({"step": step,
                            "l_lm": float(l_lm.detach()), "l_rec": float(l_rec.detach()),
                            "l_jepa": float(l_jepa.detach()), "total": float(total.detach())})
    finally:
        opt.fermer()
    return {
        "n_pas": n_pas,
        "model_sha256": state_hash(model),
        "optimizers_sha256": hash_structure({k: o.state_dict() for k, o in opts.items()}),
        "pertes_sha256": hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
        "gradients_sha256": hashlib.sha256(json.dumps(grad_shas, sort_keys=True).encode()).hexdigest(),
        "grad_shas_par_pas": grad_shas,
        "records": records,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(AGENT / "mesures" / "accelerateur_paquets" / "test_mots.json"))
    args = ap.parse_args()
    corpus = ShardedCorpus(corpus_frwiki())
    labels = torch.tensor(json.loads((p1.ASSETS / "task_labels_v3.json").read_text(encoding="utf-8"))["labels"],
                          dtype=torch.long)
    proj = p1.jepa_projection(0)
    garde_avant = garde_memoire()

    # 1) word_index_batch : identite sur 1, 5 et 20 lots.
    wi_checks = {}
    orig_wi = sd.word_index_batch
    raced = []
    try:
        restaure = mots_fusion.activer_mots()
        try:
            patched = (p1.word_index_batch is mots_fusion.word_index_batch_fast
                       and sm.word_index_batch is mots_fusion.word_index_batch_fast
                       and sd.word_index_batch is mots_fusion.word_index_batch_fast)
            raced.append(patched)
            tok = load_tokenizer()
            for n_lots in (1, 5, 20):
                identiques = True
                max_w_egal = True
                for k in range(n_lots):
                    x, _, _ = corpus.batch(1000 + k, 0, 8, 128)
                    wi_new, nw_new = sd.word_index_batch(x, tok)
                    wi_ref, nw_ref = orig_wi(x, tok)
                    identiques &= bool(torch.equal(wi_new, wi_ref))
                    max_w_egal &= (int(nw_new) == int(nw_ref))
                wi_checks[f"N={n_lots}_lots"] = {"word_index_egal": identiques,
                                                 "max_w_egal": max_w_egal}
        finally:
            restaure()
        restaure_apres = (p1.word_index_batch is orig_wi and sm.word_index_batch is orig_wi
                          and sd.word_index_batch is orig_wi)
    except Exception:
        raise

    # 2) N = 1, 5, 20 pas : poids, 3 optimiseurs, pertes, gradients.
    steps_checks = {}
    for n_pas in (1, 5, 20):
        ref = executer((), n_pas, corpus, labels, proj, seed=0)
        new = executer(("mots",), n_pas, corpus, labels, proj, seed=0)
        ecart = 0.0
        for ra, rb in zip(ref["records"], new["records"]):
            for k in ("l_lm", "l_rec", "l_jepa", "total"):
                ecart = max(ecart, abs(ra[k] - rb[k]))
        steps_checks[f"N={n_pas}"] = {
            "modele_sha_egal": ref["model_sha256"] == new["model_sha256"],
            "optimiseurs_sha_egal": ref["optimizers_sha256"] == new["optimizers_sha256"],
            "pertes_sha_egal": ref["pertes_sha256"] == new["pertes_sha256"],
            "gradients_sha_egal": ref["gradients_sha256"] == new["gradients_sha256"],
            "gradients_par_pas_egaux": ref["grad_shas_par_pas"] == new["grad_shas_par_pas"],
            "ecart_max_pertes": ecart,
            "records_egaux": ref["records"] == new["records"],
            "model_sha256": new["model_sha256"],
            "optimizers_sha256": new["optimizers_sha256"],
            "pertes_sha256": new["pertes_sha256"],
            "gradients_sha256": new["gradients_sha256"],
        }

    # Pas supplementaire isole (pas 1020, hors de la plage 1000..1019).
    ref_sup = executer((), 1, corpus, labels, proj, seed=0, start_step=1020)
    new_sup = executer(("mots",), 1, corpus, labels, proj, seed=0, start_step=1020)
    sup_ecart = max(abs(a[k] - b[k]) for a, b in zip(ref_sup["records"], new_sup["records"])
                    for k in ("l_lm", "l_rec", "l_jepa", "total"))
    sup_checks = {
        "step": 1020,
        "modele_sha_egal": ref_sup["model_sha256"] == new_sup["model_sha256"],
        "optimiseurs_sha_egal": ref_sup["optimizers_sha256"] == new_sup["optimizers_sha256"],
        "pertes_sha_egal": ref_sup["pertes_sha256"] == new_sup["pertes_sha256"],
        "gradients_sha_egal": ref_sup["gradients_sha256"] == new_sup["gradients_sha256"],
        "gradients_par_pas_egaux": ref_sup["grad_shas_par_pas"] == new_sup["grad_shas_par_pas"],
        "ecart_max_pertes": sup_ecart,
        "records_egaux": ref_sup["records"] == new_sup["records"],
        "model_sha256": new_sup["model_sha256"],
        "optimizers_sha256": new_sup["optimizers_sha256"],
        "pertes_sha256": new_sup["pertes_sha256"],
        "gradients_sha256": new_sup["gradients_sha256"],
    }

    garde_apres = garde_memoire()
    ok = (all(v for c in wi_checks.values() for v in c.values())
          and all(raced) and restaure_apres
          and all(v for c in steps_checks.values() for k, v in c.items()
                  if isinstance(v, bool))
          and all(v for k, v in sup_checks.items() if isinstance(v, bool))
          and parser_leveaux("tout") == LEVIERS_PROUVES
          and "mots" in LEVIERS and parser_leveaux("mots") == ("mots",))
    res = {
        "test": "mots_bits",
        "levier": "mots",
        "leviers": list(LEVIERS),
        "leveaux_prouves": list(LEVIERS_PROUVES),
        "activation": {"patch_ok": all(raced), "restauration_ok": bool(restaure_apres)},
        "word_index": wi_checks,
        "steps": steps_checks,
        "pas_supplementaire": sup_checks,
        "garde_avant_go": round(garde_avant["garde_go"], 3),
        "garde_apres_go": round(garde_apres["garde_go"], 3),
        "verdict": "PASS" if ok else "FAIL",
    }
    print(json.dumps({k: res[k] for k in ("levier", "activation", "word_index", "verdict")},
                     ensure_ascii=False, indent=2))
    for n, c in steps_checks.items():
        print(n, {k: c[k] for k in ("modele_sha_egal", "optimiseurs_sha_egal",
                                    "pertes_sha_egal", "gradients_sha_egal",
                                    "gradients_par_pas_egaux", "ecart_max_pertes")})
    print("pas 1020", {k: sup_checks[k] for k in ("modele_sha_egal", "optimiseurs_sha_egal",
                                                "pertes_sha_egal", "gradients_sha_egal",
                                                "gradients_par_pas_egaux", "ecart_max_pertes")})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
