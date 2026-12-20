"""Etape 3/4/5 : Phase 1 sur corpus en shards, toutes les couches actives.

Etape 3 :
  python agents/systeme-deux-phases/src/phase1_train.py --steps 100 --threads 1 --seed 0 --out work/phase1_smoke

Etape 4 :
  python agents/systeme-deux-phases/src/phase1_train.py --steps 2800 --threads 1 --seed 0 --out work/phase1_ref_s0 --eval-val

Etape 5, une tranche (la cible --steps est le pas global cumule) :
  python agents/systeme-deux-phases/src/phase1_train.py --corpus work/shards/frwiki_livres_100m \\
      --steps 20000 --slice-start 0 --slice-tag 20000 --etape 5 --threads 1 --seed 0 \\
      --out work/phase1_100m --eval-val

Le tronc (PULSE + pont v6) apprend la perte de langue L_LM. La reconnaissance
apprend L_rec (decile de frequence du jeton cible, labels task_labels_v3.json)
sur une entree detachee. La couche JEPA apprend L_JEPA a partir d'une cible
symbolique fixe non apprise (code projeté du mot suivant), sur une entree
detachee. Les portes a zero laissent les logits identiques au debut ; elles
s'ouvrent par le gradient de L_LM. La porte 'je ne sais pas' et le correcteur
ne sont pas actifs a cette etape.

Reprise : checkpoint atomique (poids, 3 optimiseurs, RNG, pas), journal tronque
au pas du checkpoint avant reprise, lots deterministes par (seed, step). Seule
la decoupe change entre un run continu et des tranches : les bits doivent etre
identiques.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve()
SRC = HERE.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from systeme_common import (AGENT, ASSETS, AXONE_WORK, MESURES, WORKSPACE,
                            atomic_torch_save, atomic_write_json, build_reference,
                            garde_memoire, load_tokenizer, rss_mo, sha256_file,
                            state_hash)
from actions import D_COND, ID_IDENTITE
from sgjepa_data import pool_word_tensor, word_index_batch
from systeme_corpus import ShardedCorpus
from systeme_model import SystemeEtendu
from optimisations import Optimisations, parser_leveaux

LN2 = 0.6931471805599453
TEST40_PATH = WORKSPACE / "wiki-couches" / "agents" / "wiki-couches" / "assets" / "e10_test_phrases.csv"
TEST_LARGE_PATH = WORKSPACE / "assemblage-v6" / "agents" / "assemblage-v3" / "assets" / "test_large_v3.csv"
if not TEST_LARGE_PATH.exists():
    TEST_LARGE_PATH = ASSETS / "test_large_v3.csv"
TEST_EXT_PATH = AXONE_WORK / "test_ext_v6.csv"


def grad_stats(params: list[torch.nn.Parameter]) -> dict:
    total_numel = 0
    nonzero = 0
    sq = 0.0
    n_with_grad = 0
    for p in params:
        total_numel += p.numel()
        if p.grad is None:
            continue
        n_with_grad += 1
        g = p.grad.detach()
        nonzero += int((g != 0).sum())
        sq += float(g.float().pow(2).sum())
    return {"numel": total_numel, "tenseurs_avec_grad": n_with_grad,
            "elements_non_nuls": nonzero, "norme": float(sq ** 0.5)}


def jepa_projection(seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(910_003 + int(seed) * 7919)
    return torch.randn(1024, 256, generator=g) / (256 ** 0.5)


def compute_losses(model: SystemeEtendu, x, y, labels: torch.Tensor,
                   proj: torch.Tensor):
    out = model(x, return_internals=True)
    logits = out["logits"]
    l_lm = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))

    # Reconnaissance : decile de frequence du jeton cible.
    key_logits = out["key_task_logits"]  # (B,L,10), calcule sur h.detache()
    l_rec = F.cross_entropy(key_logits.reshape(-1, key_logits.shape[-1]),
                            labels[y].reshape(-1))

    # JEPA : cible symbolique fixe du mot suivant (code projeté du mot).
    wi = out.get("word_index")
    if wi is None:
        wi, n_words = word_index_batch(x, model.tok)
    else:
        n_words = max(int(wi.max().item()) + 1, 1)
    proj_tok = proj[x]  # (B,L,256)
    tgt_w, valid_t, _ = pool_word_tensor(proj_tok, wi, n_words)
    tgt_w = F.normalize(tgt_w, dim=-1)
    z_w = out["z_words"]  # (B,W,256), s_w detache
    b, w, _ = z_w.shape
    c_seq = torch.zeros(b, w, D_COND, dtype=z_w.dtype)
    c_seq[..., ID_IDENTITE] = 1.0
    c = model.jepa_action(c_seq)
    pred, _ = model.jepa_predictor(z_w, c)
    if w > 1:
        pred_n = F.normalize(pred[:, :-1], dim=-1)
        mse = (pred_n - tgt_w[:, 1:]).pow(2).mean(dim=-1)
        mask = (out["word_valid"][:, :-1] & valid_t[:, 1:]).to(mse.dtype)
        l_jepa = (mse * mask).sum() / mask.sum().clamp(min=1.0)
    else:
        l_jepa = (pred * 0.0).sum()
    return l_lm, l_rec, l_jepa


def make_optimizers(model: SystemeEtendu, lr: float, weight_decay: float):
    trunk = list(model.base.parameters()) + list(model.mlp.parameters())
    jepa = list(model.jepa_word.parameters()) + list(model.jepa_action.parameters()) + \
        list(model.jepa_predictor.parameters()) + list(model.jepa_injector.parameters())
    reco = list(model.key.parameters())
    opts = {
        "trunk": torch.optim.AdamW(trunk, lr=lr, weight_decay=weight_decay),
        "jepa": torch.optim.AdamW(jepa, lr=lr, weight_decay=weight_decay),
        "reco": torch.optim.AdamW(reco, lr=lr, weight_decay=weight_decay),
    }
    groups = {
        "socle": list(model.base.parameters()),
        "pont_v6": list(model.mlp.parameters()),
        "jepa": jepa,
        "reconnaissance": reco,
        "porte_je_ne_sais_pas": list(model.unknown.parameters()),
    }
    return opts, groups


def clip_groups(groups: dict, active: list[str], max_norm: float = 1.0) -> None:
    for name in active:
        torch.nn.utils.clip_grad_norm_(groups[name], max_norm)


def save_checkpoint(path: Path, model, opts: dict, step: int, args, history_len: int,
                    peak_rss_mo: float | None = None):
    payload = {
        "format": 2,
        "step": int(step),
        "seed": int(args.seed),
        "steps_target": int(args.steps),
        "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizers": {k: opt.state_dict() for k, opt in opts.items()},
        "rng": {
            "torch": torch.get_rng_state().clone(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
        "model_sha256": state_hash(model),
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "history_len": int(history_len),
        "peak_rss_mo": float(peak_rss_mo if peak_rss_mo is not None else rss_mo()),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
    }
    atomic_torch_save(path, payload)
    return payload["model_sha256"]


def load_checkpoint(path: Path, model, opts: dict) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    for k, opt in opts.items():
        opt.load_state_dict(payload["optimizers"][k])
    rng = payload.get("rng")
    if rng:
        torch.set_rng_state(rng["torch"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])
    return payload


def evaluate_val(model: SystemeEtendu, corpus: ShardedCorpus, max_windows: int | None,
                 batch_size: int = 16) -> dict:
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    total_chars = 0
    correct = 0
    t0 = time.time()
    ws = list(corpus.val_windows(128, max_batches=max_windows))
    with torch.no_grad():
        for i in range(0, len(ws), batch_size):
            chunk = ws[i:i + batch_size]
            x = torch.cat([c[0] for c in chunk], dim=0)
            y = torch.cat([c[1] for c in chunk], dim=0)
            yl = torch.cat([c[2] for c in chunk], dim=0)
            out = model(x, return_internals=False)
            logits = out["logits"]
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                  reduction="sum")
            total_nll += float(nll)
            total_tokens += int(y.numel())
            total_chars += int(yl.sum())
            correct += int((logits.argmax(dim=-1) == y).sum())
    model.train()
    return {"val_loss": total_nll / max(total_tokens, 1),
            "val_bpc_full": total_nll / (max(total_chars, 1) * LN2),
            "val_top1": correct / max(total_tokens, 1),
            "val_tokens": total_tokens, "val_chars": total_chars,
            "fenetres": len(ws), "duree_s": round(time.time() - t0, 3)}


def evaluate_phrases(model: SystemeEtendu, tok, rows: list[dict], batch_size: int = 16) -> dict:
    model.eval()
    items = []
    for row in rows:
        ids, lens = tok.encode_with_lengths(row["text"])
        items.append((ids[:-1], ids[1:], lens[1:]))
    items.sort(key=lambda z: len(z[0]))
    total_nll = total_chars = total_tokens = correct = 0
    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            chunk = items[i:i + batch_size]
            maxlen = max(len(x) for x, _, _ in chunk)
            xs, ys, yls = [], [], []
            for x, y, yl in chunk:
                pad = maxlen - len(x)
                xs.append(x + [0] * pad)
                ys.append(y + [0] * pad)
                yls.append(yl + [0] * pad)
            x = torch.tensor(xs, dtype=torch.long)
            y = torch.tensor(ys, dtype=torch.long)
            yl = torch.tensor(yls, dtype=torch.long)
            logits = model(x, return_internals=False)["logits"]
            logp = F.log_softmax(logits, dim=-1)
            nll_tok = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            real = yl > 0
            total_nll += float((nll_tok * real).sum())
            total_tokens += int(real.sum())
            total_chars += int(yl.sum())
            correct += int(((logits.argmax(dim=-1) == y) & real).sum())
    model.train()
    return {"bpc": total_nll / (max(total_chars, 1) * LN2),
            "nll": total_nll, "chars": total_chars, "tokens": total_tokens,
            "phrases": len(rows), "top1": correct / max(total_tokens, 1)}


def evaluate_suite(model: SystemeEtendu, tok, corpus: ShardedCorpus, step: int) -> dict:
    """Mesures completes : validation tenue a l'ecart + gardes v6 (test40, large, ext)."""
    t0 = time.time()
    val = evaluate_val(model, corpus, None, batch_size=16)
    rec = {"step": int(step), "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "validation": val, "val_bpc_full": val["val_bpc_full"], "val_loss": val["val_loss"]}
    for name, path in (("test40", TEST40_PATH), ("test_large", TEST_LARGE_PATH),
                       ("test_ext", TEST_EXT_PATH)):
        if path.exists():
            rows = list(csv.DictReader(path.open(encoding="utf-8")))
            res = evaluate_phrases(model, tok, rows, batch_size=16)
            res["fichier"] = str(path)
            res["phrases"] = len(rows)
            rec[name] = res
            rec[f"{name}_bpc"] = res["bpc"]
        else:
            rec[name] = None
            rec[f"{name}_bpc"] = None
    rec["duree_eval_s"] = round(time.time() - t0, 3)
    return rec


def ecart_bpc(avant: dict, apres: dict) -> dict:
    out = {}
    for key in ("val_bpc_full", "test40_bpc", "test_large_bpc", "test_ext_bpc"):
        a, b = avant.get(key), apres.get(key)
        out[key] = None if (a is None or b is None) else round(float(b) - float(a), 6)
    a, b = avant.get("val_loss"), apres.get("val_loss")
    out["val_loss"] = None if (a is None or b is None) else round(float(b) - float(a), 6)
    return out


def read_evaluations(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def upsert_evaluation(path: Path, rec: dict) -> list[dict]:
    evals = [e for e in read_evaluations(path) if int(e.get("step", -1)) != int(rec["step"])]
    evals.append(rec)
    evals.sort(key=lambda e: int(e["step"]))
    atomic_write_json(path, evals)
    return evals


def rewrite_journal_before(journal_path: Path, start_step: int) -> list[dict]:
    recs: list[dict] = []
    if journal_path.exists():
        for line in journal_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if int(rec.get("step", -1)) < int(start_step):
                recs.append(rec)
    tmp = journal_path.with_name(journal_path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, journal_path)
    return recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100, help="pas global cible (fin de tranche)")
    ap.add_argument("--slice-start", type=int, default=None,
                    help="pas global de debut de tranche (defaut : pas du checkpoint ou 0)")
    ap.add_argument("--slice-tag", default=None, help="etiquette de tranche (defaut : steps)")
    ap.add_argument("--etape", type=int, default=0, help="0 = auto")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(AGENT / "work" / "phase1_smoke"))
    ap.add_argument("--corpus", default=str(AGENT / "work" / "shards" / "corpus2"))
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lambda-rec", type=float, default=0.1)
    ap.add_argument("--lambda-jepa", type=float, default=0.1)
    ap.add_argument("--checkpoint-every", type=int, default=25)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--eval-val", action="store_true")
    ap.add_argument("--val-windows", type=int, default=0, help="0 = toutes les fenetres val")
    ap.add_argument("--mesures-tag", default=None)
    ap.add_argument("--pas-de-mesure", action="store_true", help="ne pas ecrire dans mesures/ (tests)")
    ap.add_argument("--optimisations", default="tout",
                    help="leviers bit-exacts : tout (prouves : delta-ctm,gru-fusion,stats), aucune, ou liste (+ paquets, eval-paquets)")
    args = ap.parse_args()

    if args.threads != 1:
        raise SystemExit("un seul thread est autorise pour les runs de reference")
    torch.set_num_threads(1)
    t_start = time.time()
    guard_start = garde_memoire()
    out = Path(args.out)
    if not out.is_absolute():
        out = (AGENT / out).resolve()
    corpus_root = Path(args.corpus)
    if not corpus_root.is_absolute():
        corpus_root = (AGENT / corpus_root).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "checkpoint.pt"
    journal_path = out / "journal.jsonl"
    evals_path = out / "evaluations.json"

    etape = args.etape if args.etape else (5 if "frwiki" in corpus_root.name else (3 if args.steps <= 100 else 4))

    model, payload, weight_path = __import__("systeme_model").build_extended(seed=args.seed)
    tok = load_tokenizer()
    model.set_tok(tok)
    model.train()
    labels = torch.tensor(json.loads((ASSETS / "task_labels_v3.json").read_text(encoding="utf-8"))["labels"],
                          dtype=torch.long)
    proj = jepa_projection(args.seed)
    corpus = ShardedCorpus(corpus_root)
    opts, groups = make_optimizers(model, args.lr, args.weight_decay)
    active = ["socle", "pont_v6", "jepa", "reconnaissance"]
    inactive = ["porte_je_ne_sais_pas"]
    leveaux = parser_leveaux(args.optimisations)
    optims = Optimisations(leveaux).activer(model, groups)

    start_step = 0
    resumed = False
    peak_rss_cumule = 0.0
    if args.fresh:
        for p in (ckpt_path, evals_path):
            if p.exists():
                p.unlink()
        if journal_path.exists():
            journal_path.unlink()
    if ckpt_path.exists() and not args.fresh:
        ck = load_checkpoint(ckpt_path, model, opts)
        start_step = int(ck["step"])
        resumed = True
        peak_rss_cumule = float(ck.get("peak_rss_mo", 0.0))
        if start_step > args.steps:
            res = {"statut": "deja_depasse", "step": start_step, "out": str(out),
                   "cible": args.steps}
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
    # Journal coherent avec le checkpoint : on jette tout pas >= start_step.
    history = rewrite_journal_before(journal_path, start_step)
    slice_start = int(args.slice_start) if args.slice_start is not None else start_step
    if not resumed and slice_start != 0:
        raise SystemExit(f"slice-start={slice_start} sans checkpoint dans {out}")

    do_eval = bool(args.eval_val or etape == 4)
    # Evaluation avant la tranche = evaluation au pas slice_start (etat initial
    # ou fin de tranche precedente). En reprise au milieu d'une tranche, on ne
    # reevalue pas l'etat intermediaire : l'evaluation de slice_start existe deja.
    eval_avant = None
    if do_eval:
        evals = read_evaluations(evals_path)
        found = [e for e in evals if int(e.get("step", -1)) == int(slice_start)]
        if found:
            eval_avant = found[-1]
        elif start_step == slice_start:
            eval_avant = evaluate_suite(model, tok, corpus, slice_start)
            evals = upsert_evaluation(evals_path, eval_avant)
        elif start_step > slice_start:
            # Filet de securite : evaluation de l'etat courant, labellisee start_step.
            eval_avant = evaluate_suite(model, tok, corpus, start_step)
            evals = upsert_evaluation(evals_path, eval_avant)
        if eval_avant is not None:
            print(f"[eval avant] step={eval_avant['step']} val_loss={eval_avant['val_loss']:.6f} "
                  f"val_bpc_full={eval_avant['val_bpc_full']:.6f} "
                  f"test40={eval_avant.get('test40_bpc')} test_large={eval_avant.get('test_large_bpc')} "
                  f"test_ext={eval_avant.get('test_ext_bpc')}", flush=True)

    # Journal d'execution (append avec fsync apres chaque pas).
    with journal_path.open("a", encoding="utf-8", newline="\n") as jf:
        for step in range(start_step, args.steps):
            t0 = time.time()
            x, y, _ = corpus.batch(step, args.seed, 8, 128)
            for opt in opts.values():
                opt.zero_grad(set_to_none=True)
            l_lm, l_rec, l_jepa = compute_losses(model, x, y, labels, proj)
            total = l_lm + args.lambda_rec * l_rec + args.lambda_jepa * l_jepa
            if not bool(torch.isfinite(total)):
                raise RuntimeError(f"perte non finie au pas {step}: {float(total)}")
            total.backward()
            gstats = {name: grad_stats(groups[name]) for name in groups}
            clip_groups(groups, active, 1.0)
            for opt in opts.values():
                opt.step()
            dt = time.time() - t0
            peak_rss_cumule = max(peak_rss_cumule, rss_mo())
            rec = {
                "step": step,
                "l_lm": float(l_lm.detach()),
                "l_rec": float(l_rec.detach()),
                "l_jepa": float(l_jepa.detach()),
                "total": float(total.detach()),
                "duree_s": round(dt, 4),
                "garde_go": round(garde_memoire()["garde_go"], 3),
                "gardiens": {k: {"norme": round(v["norme"], 8),
                                  "elements_non_nuls": v["elements_non_nuls"],
                                  "numel": v["numel"]} for k, v in gstats.items()},
                "portes": model.gates_info(),
            }
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jf.flush()
            os.fsync(jf.fileno())
            history.append(rec)
            if (step + 1) % max(1, args.checkpoint_every) == 0 or step + 1 == args.steps:
                sha = save_checkpoint(ckpt_path, model, opts, step + 1, args, len(history),
                                      peak_rss_mo=peak_rss_cumule)
                rec["checkpoint_sha256"] = sha
            if (step + 1) % 10 == 0 or step + 1 == args.steps:
                print(f"pas {step+1}/{args.steps} l_lm={float(l_lm.detach()):.4f} l_rec={float(l_rec.detach()):.4f} "
                      f"l_jepa={float(l_jepa.detach()):.4f} dt={dt:.3f}s", flush=True)

    optims.fermer()
    slice_records = [h for h in history if slice_start <= int(h["step"]) < args.steps]
    pas_tranche = args.steps - slice_start
    active_stats = {}
    for name in active + inactive:
        norms = [h["gardiens"][name]["norme"] for h in slice_records]
        nonzeros = [h["gardiens"][name]["elements_non_nuls"] for h in slice_records]
        active_stats[name] = {
            "norme_min": min(norms) if norms else None,
            "norme_max": max(norms) if norms else None,
            "non_nuls_min": min(nonzeros) if nonzeros else None,
            "non_nuls_max": max(nonzeros) if nonzeros else None,
            "actif": name in active,
        }
    groups_ok = all(active_stats[n]["norme_min"] is not None and active_stats[n]["norme_min"] > 0
                    and active_stats[n]["non_nuls_min"] > 0 for n in active)
    finite_ok = all(np.isfinite(h["total"]) and np.isfinite(h["l_lm"])
                    and np.isfinite(h["l_rec"]) and np.isfinite(h["l_jepa"]) for h in slice_records)
    duree_pas_s = sum(float(h["duree_s"]) for h in slice_records)
    avg_step = duree_pas_s / max(len(slice_records), 1)
    guard_end = garde_memoire()
    elapsed = time.time() - t_start
    rss_pic = max(peak_rss_cumule, rss_mo())

    # Evaluation apres la tranche.
    eval_apres = None
    if do_eval:
        eval_apres = evaluate_suite(model, tok, corpus, args.steps)
        upsert_evaluation(evals_path, eval_apres)
        print(f"[eval apres] step={args.steps} val_loss={eval_apres['val_loss']:.6f} "
              f"val_bpc_full={eval_apres['val_bpc_full']:.6f} "
              f"test40={eval_apres.get('test40_bpc')} test_large={eval_apres.get('test_large_bpc')} "
              f"test_ext={eval_apres.get('test_ext_bpc')}", flush=True)

    result = {
        "etape": etape,
        "verdict": "echoue",
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "commande": f"python agents/systeme-deux-phases/src/phase1_train.py --steps {args.steps} --threads {args.threads} --seed {args.seed} --out {args.out} --corpus {args.corpus}",
        "seed": args.seed, "steps": args.steps, "steps_executes": len(history),
        "optimisations": list(leveaux),
        "slice_start": slice_start, "pas_tranche": pas_tranche,
        "pas_faits_dans_processus": args.steps - start_step if resumed else args.steps,
        "threads": torch.get_num_threads(), "reprise": resumed,
        "corpus": str(corpus_root),
        "poids_depart": {"chemin": str(weight_path), "sha256": sha256_file(weight_path)},
        "checkpoint": str(ckpt_path), "checkpoint_sha256": state_hash(model),
        "garde_memoire_debut": guard_start, "garde_memoire_fin": guard_end,
        "garde_min_go_tranche": round(min([guard_start["garde_go"], guard_end["garde_go"]] +
                                          [float(h.get("garde_go", 999.0)) for h in slice_records]), 3),
        "rss_mo": round(rss_pic, 1),
        "duree_s": round(elapsed, 3),
        "duree_pas_s_tranche": round(duree_pas_s, 3),
        "pas_par_seconde_moyen": round(1.0 / avg_step, 3) if avg_step > 0 else None,
        "secondes_par_pas_moyenne": round(avg_step, 4),
        "jetons_par_seconde_moyen": round(1024.0 / avg_step, 1) if avg_step > 0 else None,
        "pertes_fin": {k: slice_records[-1][k] for k in ("l_lm", "l_rec", "l_jepa", "total")} if slice_records else None,
        "pertes_debut_tranche": {k: slice_records[0][k] for k in ("l_lm", "l_rec", "l_jepa", "total")} if slice_records else None,
        "pertes_finies": finite_ok,
        "groupes": active_stats, "tous_groupes_actifs_ok": groups_ok,
        "portes_fin": model.gates_info(),
        "parametres": model.param_groups_counts(),
        "len_tranche_ok": len(slice_records) == pas_tranche,
    }
    if eval_avant is not None and eval_apres is not None:
        result["evaluation_avant"] = eval_avant
        result["evaluation_apres"] = eval_apres
        result["ecart_tranche"] = ecart_bpc(eval_avant, eval_apres)
        evals = read_evaluations(evals_path)
        baseline = [e for e in evals if int(e.get("step", -1)) == 0]
        if baseline:
            result["ecart_cumule_depuis_step0"] = ecart_bpc(baseline[-1], eval_apres)
        # Raccourcis pratiques
        result["val_bpc_full"] = eval_apres["val_bpc_full"]
        result["test40"] = eval_apres.get("test40")
        result["test_large"] = eval_apres.get("test_large")
        result["test_ext"] = eval_apres.get("test_ext")
    criteres_ok = True
    if etape == 4:
        val_bpc = (result.get("evaluation_apres") or {}).get("val_bpc_full")
        t40_bpc = (result.get("evaluation_apres") or {}).get("test40_bpc")
        if val_bpc is not None or t40_bpc is not None:
            criteres_ok = bool(val_bpc is not None and t40_bpc is not None
                               and val_bpc <= 1.9145 and t40_bpc <= 2.1663)
            result["criteres_etape4"] = {
                "val_bpc_full_attendu_max": 1.9145, "test40_bpc_attendu_max": 2.1663,
                "val_bpc_full": val_bpc, "test40_bpc": t40_bpc, "ok": criteres_ok}
    result["verdict"] = "reussi" if (groups_ok and finite_ok and result["len_tranche_ok"]
                                     and criteres_ok) else "echoue"
    atomic_write_json(out / "resultat.json", result)
    if args.slice_tag:
        atomic_write_json(out / f"resultat_{args.slice_tag}.json", result)
    if not args.pas_de_mesure:
        if args.mesures_tag:
            tag = args.mesures_tag
        elif etape == 5:
            tag = f"etape5_tranche_{args.slice_tag or args.steps}pas"
        elif args.steps <= 100:
            tag = "etape3_smoke"
        else:
            tag = f"etape4_{args.steps}pas"
        atomic_write_json(MESURES / f"{tag}.json", result)
    print(json.dumps({k: result.get(k) for k in ("etape", "verdict", "pas_tranche", "steps_executes",
                                                   "secondes_par_pas_moyenne", "jetons_par_seconde_moyen",
                                                   "pertes_fin", "tous_groupes_actifs_ok", "rss_mo",
                                                   "duree_s", "ecart_tranche")}, ensure_ascii=False, indent=2))
    return 0 if result["verdict"] == "reussi" else 1


if __name__ == "__main__":
    raise SystemExit(main())
