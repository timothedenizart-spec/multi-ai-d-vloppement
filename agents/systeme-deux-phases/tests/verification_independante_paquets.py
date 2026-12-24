"""Verification independante du levier ``paquets`` (Timothee, 21/12/2026).

Ecrit sans reutiliser le test de l'agent : partir d'un instantane du vrai
checkpoint phase1_100m, rejouer N pas avec le chemin d'origine puis avec le
levier, comparer au bit pres :
  - poids et buffers du modele (SHA256 + ecart max),
  - etat complet des 3 optimiseurs AdamW (SHA256 + ecart max),
  - pertes l_lm / l_rec / l_jepa / total (SHA256 + ecart max),
  - gradients de tous les parametres a chaque pas (SHA256 + ecart max).
Fait N = 1, 5, 20, depuis le checkpoint reel. Compare aussi
``delta-ctm,gru-fusion,stats``, ``paquets`` seul (option), et paquets brut
sans delta-ctm ni gru-fusion. Teste l'activation/desactivation et la reprise
CLI de 2 pas depuis le checkpoint reel.

Usage :
  python agents/systeme-deux-phases/tests/verification_independante_paquets.py \
      [--out mesures/accelerateur_paquets/verification_independante.json]
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve()
AGENT = HERE.parents[1]
SRC = AGENT / "src"
WORKSPACE = HERE.parents[4]
sys.path.insert(0, str(SRC))

from systeme_common import ASSETS, load_tokenizer  # noqa: E402
import phase1_train as p1  # noqa: E402
import accelerateur as acc  # noqa: E402
import gru_fusion as gf  # noqa: E402
import paquets as pq  # noqa: E402
from optimisations import LEVIERS, Optimisations, parser_leveaux  # noqa: E402
from systeme_corpus import ShardedCorpus  # noqa: E402
from systeme_model import build_extended  # noqa: E402

ANCIEN = "delta-ctm,gru-fusion,stats"
NOUVEAU = "delta-ctm,gru-fusion,stats,paquets"


def _trouver(rel: str) -> Path:
    for base in (AGENT, WORKSPACE / "systeme-deux-phases" / "agents" / "systeme-deux-phases"):
        p = base / rel
        if p.exists():
            return p
    raise FileNotFoundError(rel)


def snapshot_checkpoint(tmp: Path) -> Path:
    src = _trouver("work/phase1_100m/checkpoint.pt")
    dst = tmp / "checkpoint_reel.pt"
    last = None
    for _ in range(5):
        try:
            shutil.copy2(src, dst)
            torch.load(dst, map_location="cpu", weights_only=False)
            return dst
        except Exception as exc:  # checkpoint en cours de remplacement atomique
            last = exc
            time.sleep(1.0)
    raise RuntimeError(f"impossible de copier le checkpoint : {last}")


# --------------------------------------------------------------------------- #
# Empreintes et comparaisons (independantes du code de l'agent)
# --------------------------------------------------------------------------- #
def _walk(obj, path: str, tensors: dict, scalars: dict) -> None:
    if torch.is_tensor(obj):
        tensors[path] = obj.detach().cpu().clone()
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            _walk(obj[k], path + "/" + str(k), tensors, scalars)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _walk(v, path + f"/{i}", tensors, scalars)
    else:
        scalars[path] = repr(obj)


def structure(obj) -> dict:
    tensors, scalars = {}, {}
    _walk(obj, "", tensors, scalars)
    h = hashlib.sha256()
    for path in sorted(tensors):
        t = tensors[path]
        h.update(path.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(str(t.dtype).encode())
        h.update(t.contiguous().numpy().tobytes())
    for path in sorted(scalars):
        h.update(path.encode())
        h.update(scalars[path].encode())
    return {"hash": h.hexdigest(), "tensors": tensors, "scalars": scalars}


def grad_structure(model) -> dict:
    tensors, scalars = {}, {}
    for name, p in model.named_parameters():
        if p.grad is None:
            scalars[name] = "None"
        else:
            tensors[name] = p.grad.detach().cpu().clone()
    h = hashlib.sha256()
    for path in sorted(tensors):
        t = tensors[path]
        h.update(path.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(str(t.dtype).encode())
        h.update(t.contiguous().numpy().tobytes())
    for path in sorted(scalars):
        h.update(path.encode())
        h.update(scalars[path].encode())
    return {"hash": h.hexdigest(), "tensors": tensors, "scalars": scalars}


def compare_structures(a: dict, b: dict) -> dict:
    keys_a, keys_b = set(a["tensors"]), set(b["tensors"])
    missing = sorted(keys_a ^ keys_b)
    max_diff = 0.0
    n_diff = 0
    shape_diff = 0
    for k in sorted(keys_a & keys_b):
        ta, tb = a["tensors"][k], b["tensors"][k]
        if ta.shape != tb.shape or ta.dtype != tb.dtype:
            shape_diff += 1
            continue
        if not torch.equal(ta, tb):
            n_diff += 1
            if ta.numel():
                max_diff = max(max_diff, float((ta.double() - tb.double()).abs().max()))
    scalar_equal = a["scalars"] == b["scalars"]
    return {
        "sha256_egal": a["hash"] == b["hash"],
        "sha256_a": a["hash"],
        "sha256_b": b["hash"],
        "tensors_en_plus_ou_manquant": missing,
        "tensors_forme_ou_dtype_different": shape_diff,
        "tensors_differents": n_diff,
        "ecart_max_abs": max_diff,
        "scalaires_egaux": scalar_equal,
    }


def _restaurer_rng(rng: dict) -> None:
    if rng:
        torch.set_rng_state(rng["torch"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])


# --------------------------------------------------------------------------- #
# Execution N pas depuis le checkpoint reel
# --------------------------------------------------------------------------- #
def executer(leveaux: str, n_pas: int, snapshot: Path, corpus: ShardedCorpus,
             brut_paquets_sans_deps: bool = False) -> dict:
    torch.set_num_threads(1)
    payload = torch.load(snapshot, map_location="cpu", weights_only=False)
    seed = int(payload["seed"])
    step0 = int(payload["step"])
    model, _, _ = build_extended(seed=seed)
    tok = load_tokenizer()
    model.set_tok(tok)
    model.train()
    labels = torch.tensor(
        json.loads((ASSETS / "task_labels_v3.json").read_text(encoding="utf-8"))["labels"],
        dtype=torch.long)
    proj = p1.jepa_projection(seed)
    opts, groups = p1.make_optimizers(model, float(payload["lr"]), float(payload["weight_decay"]))
    model.load_state_dict(payload["model"], strict=True)
    for k, opt in opts.items():
        opt.load_state_dict(payload["optimizers"][k])
    _restaurer_rng(payload.get("rng"))

    active = ["socle", "pont_v6", "jepa", "reconnaissance"]
    if brut_paquets_sans_deps:
        restore = pq.activer_paquets(model)
        optctx = None
        leveaux_effectifs = ["paquets-brut-sans-deps"]
    else:
        optctx = Optimisations(parser_leveaux(leveaux)).activer(model, groups)
        restore = None
        leveaux_effectifs = list(getattr(optctx, "leveaux_effectifs", ()))

    pertes, grads, durees = [], [], []
    try:
        for k in range(n_pas):
            step = step0 + k
            t0 = time.perf_counter()
            x, y, _ = corpus.batch(step, seed, 8, 128)
            for o in opts.values():
                o.zero_grad(set_to_none=True)
            l_lm, l_rec, l_jepa = p1.compute_losses(model, x, y, labels, proj)
            total = l_lm + 0.1 * l_rec + 0.1 * l_jepa
            if not bool(torch.isfinite(total)):
                raise RuntimeError(f"perte non finie au pas {step}: {float(total)}")
            total.backward()
            t_back = time.perf_counter()
            g = grad_structure(model)
            t_snap = time.perf_counter()
            p1.clip_groups(groups, active, 1.0)
            for o in opts.values():
                o.step()
            t_end = time.perf_counter()
            pertes.append({
                "step": step,
                "l_lm": float(l_lm.detach()),
                "l_rec": float(l_rec.detach()),
                "l_jepa": float(l_jepa.detach()),
                "total": float(total.detach()),
            })
            grads.append(g)
            durees.append((t_back - t0) + (t_end - t_snap))  # hors empreinte de gradients
    finally:
        if restore is not None:
            restore()
        if optctx is not None:
            optctx.fermer()

    model_state = structure(model.state_dict())
    opt_state = structure({k: o.state_dict() for k, o in opts.items()})
    pertes_payload = json.dumps(pertes, sort_keys=True).encode()
    return {
        "leveaux_demandes": leveaux,
        "leveaux_effectifs": leveaux_effectifs,
        "brut_sans_deps": brut_paquets_sans_deps,
        "n_pas": n_pas,
        "step_depart": step0,
        "model": model_state,
        "optimizers": opt_state,
        "grads": grads,
        "pertes": pertes,
        "pertes_sha256": hashlib.sha256(pertes_payload).hexdigest(),
        "durees_s": durees,
    }


def comparer(a: dict, b: dict) -> dict:
    cm = compare_structures(a["model"], b["model"])
    co = compare_structures(a["optimizers"], b["optimizers"])
    cg_list = []
    grad_max = 0.0
    grad_diff_steps = 0
    for i, (ga, gb) in enumerate(zip(a["grads"], b["grads"])):
        c = compare_structures(ga, gb)
        grad_max = max(grad_max, c["ecart_max_abs"])
        if not c["sha256_egal"]:
            grad_diff_steps += 1
        cg_list.append(c["sha256_egal"])
    loss_max = 0.0
    loss_diff_fields = 0
    for ra, rb in zip(a["pertes"], b["pertes"]):
        for k in ("l_lm", "l_rec", "l_jepa", "total"):
            if ra[k] != rb[k]:
                loss_diff_fields += 1
            loss_max = max(loss_max, abs(ra[k] - rb[k]))
    return {
        "modele": cm,
        "optimiseurs": co,
        "pertes": {
            "sha256_egal": a["pertes_sha256"] == b["pertes_sha256"],
            "sha256_a": a["pertes_sha256"],
            "sha256_b": b["pertes_sha256"],
            "ecart_max_abs": loss_max,
            "champs_differents": loss_diff_fields,
            "valeurs": [b["pertes"][0], b["pertes"][-1]] if b["pertes"] else [],
        },
        "gradients": {
            "sha256_egal_chaque_pas": cg_list,
            "pas_differents": grad_diff_steps,
            "ecart_max_abs": grad_max,
        },
        "tout_identique": bool(
            cm["sha256_egal"] and co["sha256_egal"]
            and a["pertes_sha256"] == b["pertes_sha256"]
            and grad_diff_steps == 0
            and not cm["tensors_en_plus_ou_manquant"]
            and not co["tensors_en_plus_ou_manquant"]
            and cm["scalaires_egaux"] and co["scalaires_egaux"]),
    }


def _resume(a: dict) -> dict:
    """Version sans tenseurs pour le JSON final."""
    return {
        "leveaux_demandes": a["leveaux_demandes"],
        "leveaux_effectifs": a["leveaux_effectifs"],
        "brut_sans_deps": a["brut_sans_deps"],
        "n_pas": a["n_pas"],
        "step_depart": a["step_depart"],
        "model_sha256": a["model"]["hash"],
        "optimizers_sha256": a["optimizers"]["hash"],
        "pertes_sha256": a["pertes_sha256"],
        "durees_s_totales": round(sum(a["durees_s"]), 4),
        "durees_s_par_pas": [round(x, 4) for x in a["durees_s"]],
    }


# --------------------------------------------------------------------------- #
# Activation / desactivation
# --------------------------------------------------------------------------- #
def test_activation() -> dict:
    model, _, _ = build_extended(seed=0)
    gp = model.jepa_predictor
    delta_gru_mods = [m for m in model.modules()
                      if isinstance(m, (acc.DeltaNetMemory, acc.CTMCore))]
    orig_acc_delta = acc.DeltaLoop
    orig_gf_gru = gf.GRUPredictorFusion
    orig_gp_forward = gp.forward
    orig_forwards = {id(m): m.forward for m in delta_gru_mods}
    orig_grad_stats = p1.grad_stats

    res = {
        "modules_delta_ctm": len(delta_gru_mods),
        "forme_delta_memoire": None,
    }
    for m in model.modules():
        if isinstance(m, acc.DeltaNetMemory):
            res["forme_delta_memoire"] = {
                "n_heads": m.n_heads, "d_head": m.d_head,
                "forme_valide_b8": bool(acc.delta_forme_valide(8, m.n_heads, m.d_head)),
            }
            break

    ctx = Optimisations(["paquets"]).activer(model, None)
    res["pendant"] = {
        "paquets": list(ctx.leveaux_effectifs),
        "delta_classe_remplacee": acc.DeltaLoop is pq.DeltaLoopPaquet,
        "gru_classe_remplacee": gf.GRUPredictorFusion is pq.GRUPredictorPaquet,
        "delta_forward_installe": all(
            getattr(m.forward, "__func__", None) in (acc.delta_forward_accel, acc.ctm_forward_accel)
            for m in delta_gru_mods),
        "gp_forward_installe": getattr(gp.forward, "__func__", None) is gf.forward_fused,
        "stats_inactif": p1.grad_stats is orig_grad_stats,
    }
    ctx.fermer()
    res["apres"] = {
        "delta_classe_restauree": acc.DeltaLoop is orig_acc_delta,
        "gru_classe_restauree": gf.GRUPredictorFusion is orig_gf_gru,
        "forwards_restaures": all(m.forward == orig_forwards[id(m)] for m in delta_gru_mods),
        "gp_forward_restaure": gp.forward == orig_gp_forward,
        "gp_fusion_flag_off": not bool(getattr(gp, "_fusion_active", False)),
        "aucun_orig_forward_residuel": all("_orig_forward" not in m.__dict__ for m in delta_gru_mods),
    }
    # paquets brut, sans delta-ctm ni gru-fusion : remplace les classes puis restaure
    r2 = pq.activer_paquets(model)
    res["brut_sans_deps_pendant"] = {
        "delta_classe_remplacee": acc.DeltaLoop is pq.DeltaLoopPaquet,
        "gru_classe_remplacee": gf.GRUPredictorFusion is pq.GRUPredictorPaquet,
        "modules_delta_forward_original": all(m.forward == orig_forwards[id(m)] for m in delta_gru_mods),
        "gp_forward_original": gp.forward == orig_gp_forward,
    }
    r2()
    res["brut_sans_deps_apres"] = {
        "delta_classe_restauree": acc.DeltaLoop is orig_acc_delta,
        "gru_classe_restauree": gf.GRUPredictorFusion is orig_gf_gru,
    }
    res["ok"] = all([
        all(res["pendant"][k] for k in ("delta_classe_remplacee", "gru_classe_remplacee",
                                        "delta_forward_installe", "gp_forward_installe",
                                        "stats_inactif")),
        res["pendant"]["paquets"] == ["gru-fusion", "delta-ctm", "paquets"],
        all(res["apres"].values()),
        all(res["brut_sans_deps_pendant"].values()),
        all(res["brut_sans_deps_apres"].values()),
    ])
    return res


# --------------------------------------------------------------------------- #
# Reprise CLI de 2 pas depuis le checkpoint reel
# --------------------------------------------------------------------------- #
def test_reprise_cli(tmp: Path, snapshot: Path, corpus_root: Path) -> dict:
    train = SRC / "phase1_train.py"
    step0 = int(torch.load(snapshot, map_location="cpu", weights_only=False)["step"])
    res = {}
    for nom, lev in (("aucune", "aucune"), ("paquets_explicite", NOUVEAU)):
        out = tmp / f"cli_reprise_{nom}"
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(snapshot, out / "checkpoint.pt")
        cmd = [sys.executable, str(train),
               "--steps", str(step0 + 2), "--slice-start", str(step0),
               "--threads", "1", "--seed", "0", "--corpus", str(corpus_root),
               "--out", str(out), "--etape", "5", "--checkpoint-every", "2",
               "--pas-de-mesure", "--optimisations", lev]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"CLI echec {nom} ({r.returncode}):\n{r.stdout[-1000:]}\n{r.stderr[-2000:]}")
        ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
        records = []
        for line in (out / "journal.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                records.append({k: rec[k] for k in
                                ("step", "l_lm", "l_rec", "l_jepa", "total",
                                 "gardiens", "portes")})
        resultat = json.loads((out / "resultat.json").read_text(encoding="utf-8"))
        res[nom] = {
            "model": structure(ck["model"]),
            "optimizers": structure(ck["optimizers"]),
            "records": records,
            "checkpoint_sha256_resultat": resultat.get("checkpoint_sha256"),
            "reprise": resultat.get("reprise"),
            "pas_faits_dans_processus": resultat.get("pas_faits_dans_processus"),
            "optimisations": resultat.get("optimisations"),
            "verdict": resultat.get("verdict"),
        }
    a, b = res["aucune"], res["paquets_explicite"]
    cm = compare_structures(a["model"], b["model"])
    co = compare_structures(a["optimizers"], b["optimizers"])
    loss_max = 0.0
    for ra, rb in zip(a["records"], b["records"]):
        for k in ("l_lm", "l_rec", "l_jepa", "total"):
            loss_max = max(loss_max, abs(float(ra[k]) - float(rb[k])))
    checks = {
        "reprise_effective": b["reprise"] is True and b["pas_faits_dans_processus"] == 2,
        "records_identiques": a["records"] == b["records"],
        "modele_sha_egal": cm["sha256_egal"] and cm["ecart_max_abs"] == 0.0,
        "optimiseurs_sha_egal": co["sha256_egal"] and co["ecart_max_abs"] == 0.0,
        "checkpoint_sha_resultat_egal":
            a["checkpoint_sha256_resultat"] == b["checkpoint_sha256_resultat"],
        "ecart_max_pertes": loss_max,
        "ecart_pertes_zero": loss_max == 0.0,
        "verdict_reussi": b["verdict"] == "reussi",
        "optimisations_attendues": b["optimisations"] == list(parser_leveaux(NOUVEAU)),
    }
    return {
        "step_depart": step0,
        "checks": checks,
        "modele": {k: cm[k] for k in ("sha256_egal", "ecart_max_abs", "sha256_b")},
        "optimiseurs": {k: co[k] for k in ("sha256_egal", "ecart_max_abs", "sha256_b")},
        "optimisations_activees": b["optimisations"],
        "ok": all(v for k, v in checks.items() if isinstance(v, bool)),
    }


# --------------------------------------------------------------------------- #
# Verification arithmetique des mesures de l'agent
# --------------------------------------------------------------------------- #
def verifier_mesures() -> dict:
    base = AGENT / "mesures" / "accelerateur_paquets"
    summary = json.loads((base / "mesures_ab.json").read_text(encoding="utf-8"))
    pairs = []
    import statistics
    for i in range(1, 6):
        a = json.loads((base / "ab" / f"pair{i}_delta-ctm_gru-fusion_stats.json").read_text(encoding="utf-8"))
        b = json.loads((base / "ab" / f"pair{i}_tout.json").read_text(encoding="utf-8"))
        pairs.append((a, b))
    av = [a["secondes_par_pas_median"] for a, _ in pairs]
    ap = [b["secondes_par_pas_median"] for _, b in pairs]
    gains = [round(a - b, 4) for a, b in zip(av, ap)]
    ratios = [round(a / b, 4) for a, b in zip(av, ap)]
    recalcul = {
        "mediane_avant": statistics.median(av),
        "mediane_apres": statistics.median(ap),
        "gain_median_paire": statistics.median([a["secondes_par_pas_median"] - b["secondes_par_pas_median"]
                                                for a, b in pairs]),
        "gain_moyen_paire": statistics.mean([a["secondes_par_pas_median"] - b["secondes_par_pas_median"]
                                             for a, b in pairs]),
        "ratio_median_paire": statistics.median([a["secondes_par_pas_median"] / b["secondes_par_pas_median"]
                                                 for a, b in pairs]),
        "paires_gain_positif": sum(1 for a, b in zip(av, ap) if a > b),
        "paires_gain_negatif": sum(1 for a, b in zip(av, ap) if a < b),
        "gains_par_paire": gains,
        "ratios_par_paire": ratios,
        "hash_et_records_identiques_chaque_paire": all(
            a["records"] == b["records"]
            and a["model_sha256"] == b["model_sha256"]
            and a["optimizers_sha256"] == b["optimizers_sha256"]
            and a["pertes_sha256"] == b["pertes_sha256"]
            for a, b in pairs),
        "bruts_leveaux_paquets_inclus": all("paquets" in b["leveaux"] for _, b in pairs),
        "bruts_leveaux_avant_3": all(a["leveaux"] == ["delta-ctm", "gru-fusion", "stats"]
                                      for a, _ in pairs),
    }
    # Projections : verifier avant-apres contre le gain annonce
    med_av, med_ap = statistics.median(av), statistics.median(ap)
    proj = {}
    for n in (20000, 97656):
        avant = n * med_av
        apres = n * med_ap
        key = f"projection_{n}_pas"
        ann = summary.get(key, {})
        proj[str(n)] = {
            "avant_calcule": round(avant, 1), "avant_annonce": ann.get("avant_s"),
            "apres_calcule": round(apres, 1), "apres_annonce": ann.get("apres_s"),
            "difference_calculee": round(avant - apres, 1),
            "gain_annonce": ann.get("gain_s"),
            "gain_annonce_egal_difference": abs((avant - apres) - float(ann.get("gain_s", 0))) < 0.5,
            "gain_annonce_egal_n_x_gain_median": abs(n * 0.0247 - float(ann.get("gain_s", 0))) < 1.0,
        }
    cohérence = {
        "resume_correspond_aux_bruts": bool(
            abs(summary["s_pas_median_avant"] - recalcul["mediane_avant"]) < 1e-9
            and abs(summary["s_pas_median_apres"] - recalcul["mediane_apres"]) < 1e-9
            and abs(summary["gain_s_pas_median_paire"] - round(recalcul["gain_median_paire"], 4)) < 1e-9
            and abs(summary["gain_moyen_s_pas"] - round(recalcul["gain_moyen_paire"], 4)) < 1e-9
            and abs(summary["ratio_median_paire"] - round(recalcul["ratio_median_paire"], 4)) < 1e-9),
        "rss_max_avant_correspond": abs(summary["rss_mo_max_avant"] - max(a["rss_mo"] for a, _ in pairs)) < 1e-9,
        "rss_max_apres_correspond": abs(summary["rss_mo_max_apres"] - max(b["rss_mo"] for _, b in pairs)) < 1e-9,
        "projections": proj,
    }
    return {"recalcul_bruts": recalcul, "coherence": cohérence}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(AGENT / "mesures" / "accelerateur_paquets" /
                                         "verification_independante.json"))
    args = ap.parse_args()

    corpus_root = _trouver("work/shards/frwiki_livres_100m")
    corpus = ShardedCorpus(corpus_root)
    tmp = Path(tempfile.mkdtemp(prefix="verif_indep_paquets_"))
    out = {"test": "verification_independante_paquets", "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "corpus": str(corpus_root), "threads": 1}
    ok = True
    try:
        snapshot = snapshot_checkpoint(tmp)
        ck = torch.load(snapshot, map_location="cpu", weights_only=False)
        out["checkpoint_source"] = str(_trouver("work/phase1_100m/checkpoint.pt"))
        out["checkpoint_snapshot_sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        out["checkpoint_step"] = int(ck["step"])
        out["checkpoint_model_sha256"] = ck.get("model_sha256")
        out["leviers"] = list(LEVIERS)
        out["parser"] = {
            "tout": list(parser_leveaux("tout")),
            "paquets_seul_option": list(parser_leveaux("paquets")),
            "paquets_explicite": list(parser_leveaux(NOUVEAU)),
            "aucune": list(parser_leveaux("aucune")),
        }

        out["activation"] = test_activation()
        ok &= out["activation"]["ok"]

        out["executions"] = {}
        for n in (1, 5, 20):
            base = executer("aucune", n, snapshot, corpus)
            new = executer(NOUVEAU, n, snapshot, corpus)
            cmp = comparer(base, new)
            out["executions"][f"N={n}"] = {
                "aucune": _resume(base), "paquets_explicite": _resume(new), "comparaison": cmp}
            ok &= cmp["tout_identique"]
            if n == 5:
                for nom, lev, brut in (
                        ("delta-ctm,gru-fusion,stats", ANCIEN, False),
                        ("paquets_seul_option", "paquets", False),
                        ("paquets_brut_sans_deps", "paquets", True)):
                    alt = executer(lev, 5, snapshot, corpus, brut_paquets_sans_deps=brut)
                    cmpa = comparer(base, alt)
                    out["executions"][f"N=5_{nom}"] = {
                        "leveaux": _resume(alt), "comparaison": cmpa}
                    ok &= cmpa["tout_identique"]
                    del alt
            del base, new
            gc.collect()

        out["reprise_cli"] = test_reprise_cli(tmp, snapshot, corpus_root)
        ok &= out["reprise_cli"]["ok"]

        out["mesures_agent"] = verifier_mesures()

        out["verdict_identite"] = "PASS" if ok else "FAIL"
        out["mesure_temps"] = (
            "Aucune mesure propre refaite : phase1_train.py (tranche 2/5) etait actif.")
        print(json.dumps(out, ensure_ascii=False, indent=2))
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
