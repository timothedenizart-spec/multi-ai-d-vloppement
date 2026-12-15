"""Etape 4b (controle): etiquettes seules, mais embeddings geles pendant les taches.
But: donner a la brique sa meilleure chance. Sans gel, la matrice d'embedding partagee (liee a la
sortie) derive et detruit la langue, ce qui masque l'effet des etiquettes."""
import json
import numpy as np
from pulse import train as T, curriculum as CU


if __name__ == "__main__":
    out = []
    for s in (0, 1, 2):
        log = CU.run_curriculum(s, use_labels=True, use_replay=False, use_growth=True,
                                use_router=False, steps_text=300, steps_task=2000,
                                freeze_emb=True)
        r = {"seed": s, "arm": "labels+emb_geles", "retB": log["retention"]["B_rappel"],
             "retC": log["retention"]["C_comptage"], "bpcA_end": log["bpcA_end"],
             "forget_A": log["forget_A"], "d_end": log["d_end"],
             "sec_per_step": log["sec_per_step_mean"], "params": log["params_end"]}
        print(json.dumps(r), flush=True)
        out.append(r)
    T.save_run("step4b", out)
    print("retB", [round(r["retB"], 3) for r in out],
          "mean", round(float(np.mean([r["retB"] for r in out])), 4),
          "forgetA", [round(r["forget_A"], 3) for r in out])
