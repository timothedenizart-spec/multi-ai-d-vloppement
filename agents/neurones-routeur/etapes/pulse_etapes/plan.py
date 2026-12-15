"""Construction du plan d'etapes pour un graine du bras full v1."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pulse_etapes.common import GUARD_BYTES  # noqa: E402


def build_plan(run_dir, seed=0):
    stages = []
    stages.append({
        "id": "init", "label": "initialisation du modele",
        "module": "pulse_etapes.stages", "func": "stage_init",
        "args": {"seed": seed}, "inputs": {}, "outputs": ["state.pt"],
        "free_inputs": False,
    })
    prev = "ckpt/init/state.pt"
    for ti in range(8):
        sid = f"train_T{ti+1}"
        stages.append({
            "id": sid, "label": f"tache T{ti+1} : entrainement, etiquettes, evaluation",
            "module": "pulse_etapes.stages", "func": "stage_train_task",
            "args": {"seed": seed, "task_idx": ti},
            "inputs": {"state": prev},
            "outputs": ["state.pt", "task.json", f"pred_task_T{ti+1}.npy"],
            "free_inputs": False,
        })
        prev = f"ckpt/{sid}/state.pt"
    stages.append({
        "id": "retention", "label": "retention des 8 taches",
        "module": "pulse_etapes.stages", "func": "stage_retention",
        "args": {"seed": seed}, "inputs": {"state": prev},
        "outputs": ["retention.json", "retention_preds.npz"],
        "free_inputs": False,
    })
    stages.append({
        "id": "router_train", "label": "entrainement du routeur",
        "module": "pulse_etapes.stages", "func": "stage_router_train",
        "args": {"seed": seed}, "inputs": {},
        "outputs": ["router.pt", "router_train.json"],
        "free_inputs": False,
    })
    stages.append({
        "id": "router_eval", "label": "evaluation du routeur et decisions",
        "module": "pulse_etapes.stages", "func": "stage_router_eval",
        "args": {"seed": seed},
        "inputs": {"state": prev, "router": "ckpt/router_train/router.pt"},
        "outputs": ["router.json", "pipeline_preds.npz"],
        "free_inputs": False,
    })
    stages.append({
        "id": "finalize", "label": "assemblage final",
        "module": "pulse_etapes.stages", "func": "stage_finalize",
        "args": {"seed": seed}, "inputs": {"state": prev},
        "outputs": ["result.json", "predictions.npz"],
        "free_inputs": False,
    })
    return {
        "name": f"pulse_full_s{seed}",
        "run_dir": run_dir,
        "guard_bytes": GUARD_BYTES,
        "stages": stages,
        "meta": {"seed": seed, "brick": "neurones_tagges_routeur", "arm": "full_v1"},
    }
