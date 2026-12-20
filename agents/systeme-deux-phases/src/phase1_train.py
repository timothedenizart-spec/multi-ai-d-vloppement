"""Etape 3/4 : Phase 1 sur le corpus en shards, toutes les couches actives.

Commande etape 3 :
  python agents/systeme-deux-phases/src/phase1_train.py --steps 100 --threads 1 --seed 0 --out work/phase1_smoke

Commande etape 4 :
  python agents/systeme-deux-phases/src/phase1_train.py --steps 2800 --threads 1 --seed 0 --out work/phase1_ref_s0 --eval-val

Le tronc (PULSE + pont v6) apprend la perte de langue L_LM. La reconnaissance
apprend L_rec (decile de frequence du jeton cible, labels task_labels_v3.json)
sur une entree detachee. La couche JEPA apprend L_JEPA a partir d'une cible
symbolique fixe non apprise (code projeté du mot suivant), sur une entree
detachee. Les portes a zero laissent les logits identiques au debut ; elles
s'ouvrent par le gradient de L_LM. La porte 'je ne sais pas' et le correcteur
ne sont pas actifs a cette etape.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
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

from systeme_common import (AGENT, ASSETS, MESURES, WORKSPACE, VersionStore,
                            atomic_torch_save, atomic_write_json, build_reference,
                            garde_memoire, load_ref_payload, load_tokenizer, rss_mo,
                            sha256_file, state_hash, tensor_sha256)
from actions import D_COND, ID_IDENTITE
from sgjepa_data import pool_word_tensor, word_index_batch
from systeme_corpus import ShardedCorpus
from systeme_model import SystemeEtendu

LN2 = 0.6931471805599453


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


def save_checkpoint(path: Path, model, opts: dict, step: int, args, history_len: int):
    payload = {
        "format": 1,
        "step": int(step),
        "seed": int(args.seed),
        "steps_target": int(args.steps),
        "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizers": {k: opt.state_dict() for k, opt in opts.items()},
        "model_sha256": state_hash(model),
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "history_len": int(history_len),
    }
    atomic_torch_save(path, payload)
    return payload["model_sha256"]


def load_checkpoint(path: Path, model, opts: dict) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    for k, opt in opts.items():
        opt.load_state_dict(payload["optimizers"][k])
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
            # Les fenetres sont de taille fixe 128 ; on empile.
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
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
    result_path = out / "resultat.json"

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

    start_step = 0
    resumed = False
    history: list[dict] = []
    if ckpt_path.exists() and not args.fresh:
        ck = load_checkpoint(ckpt_path, model, opts)
        start_step = int(ck["step"])
        resumed = True
        if journal_path.exists():
            history = [json.loads(l) for l in journal_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        # Si le checkpoint est deja au-dela de la cible, on s'arrete proprement.
        if start_step >= args.steps:
            res = {"statut": "deja_termine", "step": start_step, "out": str(out),
                   "checkpoint": str(ckpt_path)}
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
    else:
        if journal_path.exists():
            journal_path.unlink()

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
            rec = {
                "step": step,
                "l_lm": float(l_lm.detach()),
                "l_rec": float(l_rec.detach()),
                "l_jepa": float(l_jepa.detach()),
                "total": float(total.detach()),
                "duree_s": round(dt, 4),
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
                sha = save_checkpoint(ckpt_path, model, opts, step + 1, args, len(history))
                rec["checkpoint_sha256"] = sha
            if (step + 1) % 10 == 0 or step + 1 == args.steps:
                print(f"pas {step+1}/{args.steps} l_lm={float(l_lm.detach()):.4f} l_rec={float(l_rec.detach()):.4f} "
                      f"l_jepa={float(l_jepa.detach()):.4f} dt={dt:.3f}s", flush=True)

    # Bilan du run (sur tout l'historique ou depuis le debut).
    active_stats = {}
    for name in active + inactive:
        norms = [h["gardiens"][name]["norme"] for h in history]
        nonzeros = [h["gardiens"][name]["elements_non_nuls"] for h in history]
        active_stats[name] = {
            "norme_min": min(norms) if norms else None,
            "norme_max": max(norms) if norms else None,
            "non_nuls_min": min(nonzeros) if nonzeros else None,
            "non_nuls_max": max(nonzeros) if nonzeros else None,
            "actif": name in active,
        }
    groups_ok = all(active_stats[n]["norme_min"] > 0 and active_stats[n]["non_nuls_min"] > 0
                    for n in active)
    finite_ok = all(np.isfinite(h["total"]) and np.isfinite(h["l_lm"])
                    and np.isfinite(h["l_rec"]) and np.isfinite(h["l_jepa"]) for h in history)
    guard_end = garde_memoire()
    elapsed = time.time() - t_start
    avg_step = sum(h["duree_s"] for h in history) / max(len(history), 1)
    result = {
        "etape": 3 if args.steps <= 100 else 4,
        "verdict": "echoue",
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "commande": f"python agents/systeme-deux-phases/src/phase1_train.py --steps {args.steps} --threads {args.threads} --seed {args.seed} --out {args.out}",
        "seed": args.seed, "steps": args.steps, "steps_executes": len(history),
        "threads": torch.get_num_threads(), "reprise": resumed,
        "corpus": str(corpus_root),
        "poids_depart": {"chemin": str(weight_path), "sha256": sha256_file(weight_path)},
        "checkpoint": str(ckpt_path), "checkpoint_sha256": state_hash(model),
        "garde_memoire_debut": guard_start, "garde_memoire_fin": guard_end,
        "rss_mo": rss_mo(), "duree_s": round(elapsed, 3),
        "pas_par_seconde_moyen": round(1.0 / avg_step, 3) if avg_step > 0 else None,
        "secondes_par_pas_moyenne": round(avg_step, 4),
        "jetons_par_seconde_moyen": round(1024.0 / avg_step, 1) if avg_step > 0 else None,
        "pertes_fin": {k: history[-1][k] for k in ("l_lm", "l_rec", "l_jepa", "total")} if history else None,
        "pertes_finies": finite_ok,
        "groupes": active_stats, "tous_groupes_actifs_ok": groups_ok,
        "portes_fin": model.gates_info(),
        "parametres": model.param_groups_counts(),
    }
    if (args.eval_val or args.steps >= 1000) and history:
        result["validation"] = evaluate_val(model, corpus, None if args.val_windows == 0 else args.val_windows)
        test40_path = WORKSPACE / "wiki-couches" / "agents" / "wiki-couches" / "assets" / "e10_test_phrases.csv"
        if test40_path.exists():
            rows = list(csv.DictReader(test40_path.open(encoding="utf-8")))
            result["test40"] = evaluate_phrases(model, tok, rows, batch_size=16)
            result["test40"]["fichier"] = str(test40_path)
            result["test40"]["phrases"] = len(rows)
        result["criteres_etape4"] = {
            "val_bpc_full_attendu_max": 1.9145,
            "test40_bpc_attendu_max": 2.1663,
            "val_bpc_full": result["validation"]["val_bpc_full"],
            "test40_bpc": result.get("test40", {}).get("bpc"),
        }
        result["criteres_etape4"]["ok"] = bool(
            result["criteres_etape4"]["val_bpc_full"] <= 1.9145
            and result["criteres_etape4"]["test40_bpc"] is not None
            and result["criteres_etape4"]["test40_bpc"] <= 2.1663)
    criteres_ok = bool(result.get("criteres_etape4", {}).get("ok", True))
    result["verdict"] = "reussi" if (groups_ok and finite_ok and len(history) == args.steps and criteres_ok) else "echoue"
    atomic_write_json(result_path, result)
    # Copie de synthese dans mesures/ pour le depot.
    tag = "etape3_smoke" if args.steps <= 100 else f"etape4_{args.steps}pas"
    atomic_write_json(MESURES / f"{tag}.json", result)
    print(json.dumps({k: result[k] for k in ("etape", "verdict", "steps_executes", "secondes_par_pas_moyenne",
                                              "jetons_par_seconde_moyen", "pertes_fin", "tous_groupes_actifs_ok",
                                              "rss_mo", "duree_s")}, ensure_ascii=False, indent=2))
    return 0 if result["verdict"] == "reussi" else 1


if __name__ == "__main__":
    raise SystemExit(main())
