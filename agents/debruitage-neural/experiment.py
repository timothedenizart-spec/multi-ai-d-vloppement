"""Orchestration des experiences du chantier debruitage-neural.

Chaque commande est un run court (~1-3 min sur CPU) :
  python experiment.py stage1   # etape 1 : gaussien 0 dB
  python experiment.py stage2   # etape 2 : reprise poids etape 1, gaussien 5 dB
  python experiment.py stage3   # etape 3 : reprise poids etape 2, 5 conditions
  python experiment.py single   # reseau une etape, 3x le budget de pas d'une etape
  python experiment.py diag0|diag5|diag10  # diagonale : un modele par niveau
  python experiment.py compare  # classiques, cascade, sortie anticipee, assemblage final
  python experiment.py all      # enchaine tout (long)
"""
import json
import os
import sys
import time

import numpy as np
import torch

import baselines
import signals
from config import RESULTS_DIR, SINGLE_STEPS, STEPS_PER_STAGE, TAU_EXIT, TEST_SEEDS
from eval_core import evaluate_all, run_neural, snr_db, test_data
from train import (build_model, load_checkpoint, model_info, save_checkpoint, snapshot_metrics, train_steps)


def write_json(name, obj):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"[ecrit] results/{name}", flush=True)


def read_json(name):
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


STAGE_PLAN = {
    "etape1": {"prev": None, "cible": ["gauss_0"], "description": "etape 1 : fort bruit (gaussien 0 dB)", "seed": 101},
    "etape2": {"prev": "etape1", "cible": ["gauss_5"], "description": "etape 2 : reprise, bruit moyen (gaussien 5 dB)", "seed": 102},
    "etape3": {"prev": "etape2", "cible": list(signals.CONDITIONS),
               "description": "etape 3 : reprise, raffinement multi-niveaux (5 conditions)", "seed": 103},
}


def run_stage(name):
    spec = STAGE_PLAN[name]
    out = read_json("stages.json") or {"etapes": {}, "info_modele": None}
    print(f"=== {name} : {spec['description']} ({STEPS_PER_STAGE} pas) ===", flush=True)
    model = build_model()
    if spec["prev"] is not None:
        prev = load_checkpoint(spec["prev"])
        model.load_state_dict(prev.state_dict())
        init = f"reprise des poids de {spec['prev']}"
    else:
        init = "initialisation aleatoire"
    history, wall = train_steps(model, spec["cible"], STEPS_PER_STAGE, seed=spec["seed"])
    meta = {
        "nom": name, "init": init, "cible": spec["cible"], "description": spec["description"],
        "pas": STEPS_PER_STAGE, "temps_entrainement_s": round(wall, 2), "historique": history,
    }
    save_checkpoint(name, {k: v.detach().clone() for k, v in model.state_dict().items()}, meta)
    print(f"  evaluation test ({name}, 3 graines x 5 conditions)...", flush=True)
    t0 = time.perf_counter()
    meta["eval_test"] = snapshot_metrics(model)
    meta["info_modele"] = model_info(model)
    meta["temps_eval_s"] = round(time.perf_counter() - t0, 2)
    out["etapes"][name] = meta
    out["info_modele"] = meta["info_modele"]
    write_json("stages.json", out)


def cmd_single():
    print(f"=== single : une etape, {SINGLE_STEPS} pas, 5 conditions ===", flush=True)
    model = build_model()
    history, wall = train_steps(model, list(signals.CONDITIONS), SINGLE_STEPS, seed=200)
    meta = {
        "nom": "single_total", "init": "initialisation aleatoire", "cible": list(signals.CONDITIONS),
        "description": f"une seule etape, {SINGLE_STEPS} pas, melange des 5 conditions",
        "pas": SINGLE_STEPS, "temps_entrainement_s": round(wall, 2), "historique": history,
    }
    save_checkpoint("single_total", {k: v.detach().clone() for k, v in model.state_dict().items()}, meta)
    print("  evaluation test...", flush=True)
    meta["eval_test"] = snapshot_metrics(model)
    meta["info_modele"] = model_info(model)
    write_json("single.json", meta)


def cmd_diag(snr):
    cond = f"gauss_{snr}"
    name = f"diag_{snr}"
    out = read_json("diag.json") or {}
    print(f"=== {name} : un seul niveau ({cond}), {STEPS_PER_STAGE} pas ===", flush=True)
    model = build_model()
    history, wall = train_steps(model, [cond], STEPS_PER_STAGE, seed=300 + int(snr))
    meta = {
        "nom": name, "init": "initialisation aleatoire", "cible": [cond],
        "description": f"modele entraine uniquement a {snr} dB ({STEPS_PER_STAGE} pas)",
        "pas": STEPS_PER_STAGE, "temps_entrainement_s": round(wall, 2), "historique": history,
    }
    save_checkpoint(name, {k: v.detach().clone() for k, v in model.state_dict().items()}, meta)
    print(f"  evaluation test ({name}, 3 graines, 5 conditions)...", flush=True)
    meta["eval_test"] = snapshot_metrics(model)
    meta["info_modele"] = model_info(model)
    out[name] = meta
    write_json("diag.json", out)


def cascade_denoise(models, noisy, early_exit=False):
    """Cascade : sortie de l'etape k passee a l'etape k+1. Si early_exit, on s'arrete des que
    l'ecart-type de bruit estime (MAD de la difference d'ordre 4) est <= TAU_EXIT. Retourne (est, nb_etapes)."""
    x = noisy.copy()
    n = noisy.shape[0]
    stages_used = np.zeros(n, dtype=np.int32)
    for k, m in enumerate(models):
        active = np.ones(n, dtype=bool) if k == 0 else (stages_used == k)
        if not np.any(active):
            continue
        idx_active = np.where(active)[0]
        x[idx_active] = run_neural(m, x[idx_active])
        stages_used[idx_active] = k + 1
        if early_exit and k < len(models) - 1:
            sig = baselines.sigma_mad_diff4(x[idx_active])
            done = sig <= TAU_EXIT
            stages_used[idx_active[done]] = -(k + 1)  # marqueur : sorti apres k+1 etapes
    return x, np.abs(stages_used)


def evaluate_cascade(models, early_exit, conds=signals.CONDITIONS):
    res = {}
    for cond in conds:
        per_seed = {"snr_in": [], "snr_out": [], "gain": [], "rmse": [], "nb_etapes_moyen": []}
        for seed in TEST_SEEDS:
            clean, noisy = test_data(cond, seed)
            est, used = cascade_denoise(models, noisy, early_exit=early_exit)
            si = snr_db(clean, noisy)
            so = snr_db(clean, est)
            per_seed["snr_in"].append(float(np.mean(si)))
            per_seed["snr_out"].append(float(np.mean(so)))
            per_seed["gain"].append(float(np.mean(so - si)))
            per_seed["rmse"].append(float(np.mean(np.sqrt(np.mean((est - clean) ** 2, axis=-1)))))
            per_seed["nb_etapes_moyen"].append(float(np.mean(used)))

        def stat(v):
            a = np.asarray(v, dtype=np.float64)
            return {"moyenne": float(np.mean(a)), "ecart_type": float(np.std(a, ddof=0)), "par_graine": [float(z) for z in a]}

        res[cond] = {k: stat(v) for k, v in per_seed.items()}
    return res


def cmd_compare():
    out = read_json("compare.json") or {}
    m1 = load_checkpoint("etape1")
    m2 = load_checkpoint("etape2")
    m3 = load_checkpoint("etape3")
    out["info_modele"] = model_info(m3)

    print("classiques...", flush=True)
    out["classiques"] = {}
    for name, fn in baselines.CLASSICAL.items():
        m = evaluate_all(fn)
        out["classiques"][name] = {"metriques": m}
        write_json("compare.json", out)

    print("cascade complete...", flush=True)
    out["cascade_complete"] = evaluate_cascade([m1, m2, m3], early_exit=False)
    print("cascade sortie anticipee...", flush=True)
    out["cascade_anticipee"] = evaluate_cascade([m1, m2, m3], early_exit=True)
    out["tau_exit"] = TAU_EXIT

    print("temps d'inference...", flush=True)
    noisy = test_data("gauss_5", 0)[1][:64]
    x = torch.from_numpy(noisy).unsqueeze(1)
    with torch.no_grad():
        m3(x)  # echauffement
        t0 = time.perf_counter()
        for _ in range(10):
            m3.denoise(x)
        t_neural = (time.perf_counter() - t0) / 10 / 64 * 1000.0
    times = {}
    for name, fn in baselines.CLASSICAL.items():
        fn(noisy)
        t0 = time.perf_counter()
        for _ in range(10):
            fn(noisy)
        times[name] = (time.perf_counter() - t0) / 10 / 64 * 1000.0
    out["couts"] = {
        "neural_ms_par_segment_batch64": round(float(t_neural), 4),
        "classiques_ms_par_segment_batch64": {k: round(float(v), 4) for k, v in times.items()},
        "nb_threads_torch": int(torch.get_num_threads()),
    }
    write_json("compare.json", out)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    cmd = sys.argv[1]
    if cmd.startswith("stage"):
        run_stage("etape" + cmd.replace("stage", ""))
    elif cmd == "single":
        cmd_single()
    elif cmd in ("diag0", "diag5", "diag10"):
        cmd_diag(cmd.replace("diag", ""))
    elif cmd == "compare":
        cmd_compare()
    elif cmd == "all":
        for c in ["stage1", "stage2", "stage3", "diag0", "diag5", "diag10", "single"]:
            if len(sys.argv) > 2 and c not in sys.argv[2:]:
                continue
            if c.startswith("stage"):
                run_stage("etape" + c.replace("stage", ""))
            elif c == "single":
                cmd_single()
            else:
                cmd_diag(c.replace("diag", ""))
        cmd_compare()
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
