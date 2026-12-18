"""Evaluation SG-JEPA : bpc (meme protocole que v7), taches logiques, composition, G1/G2/G3."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from common import (
    ROOT, evaluate_phrases_batched, evaluate_val_batched, load_base_model,
    load_clean_rows, load_inputs, load_json, save_json,
)
from actions import ACTION_ID, COMPOSITION_PAIRS, ID_IDENTITE, INVERSE_MAP, condition_vector
from sgjepa_data import (
    BENCH_PATH, DEFAULT_GRAVITY, BankCache, bank_latents, bank_source_latents,
    load_bench, load_splits, word_index_batch, sha256_file, BENCH_SHA256,
)
from sgjepa_model import PulseSGJEPA
from train_sgjepa import DMLPModel


@torch.no_grad()
def eval_bpc(model, tok, data, *, max_windows=None, include_clean=True,
             include_val_sub=True, batch_size=32):
    model.eval()
    widx_fn = lambda x: word_index_batch(x, tok)[0]
    out = {}
    if include_val_sub:
        r = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8,
                                 word_index_fn=widx_fn)
        out["val_bpc_sub256"] = r["val_bpc"]
        out["val_sub_seconds"] = r["seconds"]
    r = evaluate_val_batched(model, data, 128, max_windows=max_windows, batch_size=batch_size,
                             word_index_fn=widx_fn)
    out["val_bpc_full"] = r["val_bpc"]
    out["val_seconds"] = r["seconds"]
    out["val_windows"] = r["windows"]
    if include_clean:
        for kind, key in (("large", "test_bpc_large"), ("ext", "test_bpc_ext")):
            rows = load_clean_rows(kind)
            rp = evaluate_phrases_batched(model, tok, rows, batch_size=16,
                                          word_index_fn=widx_fn)
            out[key] = rp["test_bpc"]
            out[key.replace("_bpc_", "_tokens_")] = rp.get("test_tokens")
            out[key.replace("_bpc_", "_phrases_")] = rp.get("test_phrases")
    return out


def _ridge_probe(Xtr, ytr, Xte, n_classes, lam=1e-2):
    if Xtr.shape[0] == 0 or Xte.shape[0] == 0:
        return None
    Y = torch.zeros(Xtr.shape[0], n_classes)
    Y[torch.arange(Xtr.shape[0]), ytr] = 1.0
    d = Xtr.shape[1]
    A = Xtr.T @ Xtr + lam * torch.eye(d)
    B = Xtr.T @ Y
    W = torch.linalg.solve(A, B)
    pred = (Xte @ W).argmax(dim=-1)
    return pred


def _retrieval_acc(z_hat, z_tgt, labels):
    """Accuracy exacte : cible la plus proche (distance L2) parmi les latents cibles."""
    if z_hat.shape[0] == 0:
        return None
    # distances (Nq, Nc)
    d = torch.cdist(z_hat, z_tgt)
    idx = d.argmin(dim=1)
    pred = [labels[int(i)] for i in idx.tolist()]
    hits = sum(int(p == t) for p, t in zip(pred, labels))
    return hits / max(len(labels), 1)


@torch.no_grad()
def eval_logical(model, tok, rows=None, splits=None, bank_cache=None):
    if rows is None:
        rows = load_bench()
    if splits is None:
        splits = load_splits()
    if bank_cache is None:
        bank_cache = BankCache(tok, rows)
    if model.variant == "ctrl" or model.word_encoder is None:
        # controle socle seul : pas d'encodeur de mot SG-JEPA, on lit le h_pre moyen
        pass

    # latents z_src pour toutes les lignes (y compris ordre), z_tgt/z_hat pour les paires
    pair_ids = list(bank_cache.pair_ids)
    all_src_ids = list(bank_cache.src_ids.keys())
    z_src_all, z_tgt_all, z_hat_all = {}, {}, {}
    for i in range(0, len(all_src_ids), 32):
        ids = all_src_ids[i:i + 32]
        s_src = bank_source_latents(model.base, bank_cache, ids, grad=False)
        z_src = model.word_encoder(s_src) if model.word_encoder is not None else s_src
        for j, rid in enumerate(ids):
            z_src_all[rid] = z_src[j].detach()
    for i in range(0, len(pair_ids), 32):
        ids = pair_ids[i:i + 32]
        s_src, s_tgt = bank_latents(model.base, bank_cache, ids, grad=False)
        cond = bank_cache.make_cond_tensor(ids)
        if model.word_encoder is not None:
            z_src = z_src_all_batch = model.word_encoder(s_src)
            z_tgt = model.word_encoder(s_tgt)
            c = model.action_encoder(cond)
            z_hat = model.predictor.step_single(z_src, c)
        else:
            z_tgt, z_hat = s_tgt, s_src
        for j, rid in enumerate(ids):
            z_tgt_all[rid] = z_tgt[j].detach()
            z_hat_all[rid] = z_hat[j].detach()

    by_id = {int(r["id"]): r for r in rows}
    train_ids = set(map(int, splits["train_ids"]))
    gsets = {label: set(map(int, splits[key])) for label, key in
             (("G1", "G1_test_ids"), ("G2", "G2_test_ids"), ("G3", "G3_test_ids"))}
    metrics = {
        "retrieval": {},
        "probes": {},
        "composition": {},
        "pertes_latentes": {},
    }

    # --- retrieval exact par tache et par split G ---
    def retrieval_for(ids, task=None):
        sel = [i for i in ids if i in z_hat_all and by_id[i]["cible"]]
        if task is not None:
            sel = [i for i in sel if by_id[i]["tache"] == task]
        if not sel:
            return None
        z_hat = torch.stack([z_hat_all[i] for i in sel])
        targets = {by_id[i]["cible"] for i in sel}
        cand = [i for i in pair_ids if by_id[i]["cible"] in targets]
        z_tgt = torch.stack([z_tgt_all[i] for i in cand])
        labels = [by_id[i]["cible"] for i in cand]
        acc = _retrieval_acc(z_hat, z_tgt, labels)
        return {"acc": acc, "n": len(sel), "candidats": len(cand)}

    for tache in ("analogie", "transformation", "temps", "negation", "categorie"):
        metrics["retrieval"][tache] = retrieval_for(sorted(train_ids), tache)
    metrics["retrieval"]["train_global"] = retrieval_for(sorted(train_ids))
    for gname, gset in gsets.items():
        metrics["retrieval"][gname] = retrieval_for(sorted(gset))
        for tache in ("analogie", "transformation", "temps", "negation", "categorie"):
            metrics["retrieval"][f"{gname}_{tache}"] = retrieval_for(sorted(gset), tache)

    # --- sondes lineaires (categories, ordre, temps, negation) ---
    class_taches = {
        "categorie": "etiquette",
        "ordre": "etiquette",
        "temps": "etiquette",
        "negation": "etiquette",
    }
    for tache, labkey in class_taches.items():
        tids = [i for i in sorted(train_ids) if by_id[i]["tache"] == tache and i in z_src_all]
        if not tids:
            continue
        labels = sorted({by_id[i][labkey] for i in tids})
        l2i = {l: j for j, l in enumerate(labels)}
        # split interne deterministe 2/3 train, 1/3 test (ids % 3 == 0)
        tr = [i for i in tids if i % 3 != 0]
        te = [i for i in tids if i % 3 == 0]
        if not tr or not te:
            tr, te = tids, tids
        Xtr = torch.stack([z_src_all[i] for i in tr])
        ytr = torch.tensor([l2i[by_id[i][labkey]] for i in tr])
        Xte = torch.stack([z_src_all[i] for i in te])
        yte = torch.tensor([l2i[by_id[i][labkey]] for i in te])
        pred = _ridge_probe(Xtr, ytr, Xte, len(labels))
        acc = float((pred == yte).float().mean()) if pred is not None else None
        entry = {"acc_interne": acc, "n_train": len(tr), "n_test": len(te),
                 "classes": labels}
        for gname, gset in gsets.items():
            gt = [i for i in sorted(gset) if by_id[i]["tache"] == tache and i in z_src_all]
            if gt:
                Xg = torch.stack([z_src_all[i] for i in gt])
                yg = torch.tensor([l2i.get(by_id[i][labkey], 0) for i in gt])
                predg = _ridge_probe(Xtr, ytr, Xg, len(labels))
                known = [j for j, i in enumerate(gt) if by_id[i][labkey] in l2i]
                if predg is not None and known:
                    entry[gname] = float((predg[known] ==
                                          torch.tensor([l2i[by_id[gt[j]][labkey]]
                                                        for j in known])).float().mean())
                    entry[f"{gname}_n"] = len(known)
        metrics["probes"][tache] = entry

    # --- composition / inverse / non-commutativite ---
    if model.predictor is not None:
        sample = [i for i in sorted(train_ids) if i in z_src_all][:32]
        z = torch.stack([z_src_all[i] for i in sample])
        grav = DEFAULT_GRAVITY
        comp_d, inv_d, diff_d = [], [], []
        for a1, a2 in COMPOSITION_PAIRS:
            seq = torch.tensor([condition_vector(a1, grav), condition_vector(a2, grav)],
                               dtype=torch.float32).unsqueeze(0).expand(len(sample), -1, -1)
            c1 = model.action_encoder(torch.tensor(
                [condition_vector(a1, grav)], dtype=torch.float32).unsqueeze(0).expand(len(sample), -1, -1))[:, -1]
            c2 = model.action_encoder(torch.tensor(
                [condition_vector(a2, grav)], dtype=torch.float32).unsqueeze(0).expand(len(sample), -1, -1))[:, -1]
            cc = model.action_encoder(seq)[:, -1]
            f12 = model.predictor.step_single(model.predictor.step_single(z, c1), c2)
            fc = model.predictor.step_single(z, cc)
            comp_d.append(((f12 - fc) ** 2).mean().item())
        for a_t in (ACTION_ID["negation"], ACTION_ID["genre"], ACTION_ID["nombre"]):
            a_inv = INVERSE_MAP[a_t]
            c_t = model.action_encoder(torch.tensor(
                [condition_vector(a_t, grav)], dtype=torch.float32).unsqueeze(0).expand(len(sample), -1, -1))[:, -1]
            if a_inv == a_t:
                c_inv = c_t
            else:
                c_inv = model.action_encoder(torch.tensor(
                    [condition_vector(a_t, grav), condition_vector(a_inv, grav)],
                    dtype=torch.float32).unsqueeze(0).expand(len(sample), -1, -1))[:, -1]
            fback = model.predictor.step_single(model.predictor.step_single(z, c_t), c_inv)
            inv_d.append(((fback - z) ** 2).mean().item())
        a1, a2 = ACTION_ID["negation"], ACTION_ID["temps_present_futur"]
        for pair in ((a1, a2),):
            s12 = torch.tensor([condition_vector(pair[0], grav), condition_vector(pair[1], grav)],
                               dtype=torch.float32).unsqueeze(0).expand(len(sample), -1, -1)
            s21 = torch.tensor([condition_vector(pair[1], grav), condition_vector(pair[0], grav)],
                               dtype=torch.float32).unsqueeze(0).expand(len(sample), -1, -1)
            p12 = model.predictor.step_single(z, model.action_encoder(s12)[:, -1])
            p21 = model.predictor.step_single(z, model.action_encoder(s21)[:, -1])
            diff_d.append(((p12 - p21) ** 2).mean().item())
        metrics["composition"] = {
            "composition_mse_moy": sum(comp_d) / max(len(comp_d), 1),
            "inverse_mse_moy": sum(inv_d) / max(len(inv_d), 1),
            "noncomm_diff_moy": sum(diff_d) / max(len(diff_d), 1),
            "n_latents": len(sample),
        }
        # perte latente des transitions banc
        pair_sel = [i for i in sorted(train_ids) if i in z_hat_all]
        if pair_sel:
            mse = sum(float(((z_hat_all[i] - z_tgt_all[i]) ** 2).mean())
                      for i in pair_sel) / len(pair_sel)
            metrics["pertes_latentes"]["banc_train_mse"] = mse
    metrics["banc_sha256"] = sha256_file(BENCH_PATH)
    metrics["banc_sha_ok"] = metrics["banc_sha256"] == BENCH_SHA256
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", default="sgjepa_gru")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--out", default=str(ROOT / "mesures" / "eval.json"))
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--no-bpc", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    tok, data = load_inputs()
    base, _ = load_base_model(args.seed)
    if args.variant == "d_mlp384":
        model = DMLPModel(base)
    else:
        model = PulseSGJEPA(base, seed=args.seed, variant=args.variant, tok=tok)
    if args.checkpoint:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"], strict=True)
    model.eval()
    out = {"variant": args.variant, "seed": args.seed, "checkpoint": args.checkpoint or None,
           "params": model.param_groups_counts()}
    if not args.no_bpc:
        out["bpc"] = eval_bpc(model, tok, data, max_windows=args.max_windows)
    out["logical"] = eval_logical(model, tok)
    save_json(Path(args.out), out)
    print(f"[eval {args.variant} s{args.seed}] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
