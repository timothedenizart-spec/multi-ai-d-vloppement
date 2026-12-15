"""Etape 4: question croisee. 3 bras x 3 graines. La mesure qui decide est la retention de la
tache INTERMEDIAIRE (B_rappel), mesuree apres avoir appris C_comptage."""
import argparse, json
import numpy as np
from pulse import train as T, curriculum as CU, tasks


def run(seed, arm, steps_text=300, steps_task=2000, lr=0.2):
    labels = arm in ("labels", "both")
    replay = arm in ("replay", "both")
    log = CU.run_curriculum(seed, use_labels=labels, use_replay=replay, use_growth=True,
                            use_router=False, steps_text=steps_text, steps_task=steps_task, lr=lr)
    out = {"seed": seed, "arm": arm,
           "retB": log["retention"]["B_rappel"],
           "retC": log["retention"]["C_comptage"],
           "bpcA_end": log["bpcA_end"], "forget_A": log["forget_A"],
           "bpcA_after_A": log["bpcA_after_A"],
           "sec_per_step": log["sec_per_step_mean"], "sec_text": log["sec_text"],
           "params": log["params_end"], "d_end": log["d_end"],
           "replay_bytes": log["replay_bytes"], "n_labeled": log["n_labeled"],
           "accB_phase": log["phases"][0]["acc_after_phase"],
           "accC_phase": log["phases"][1]["acc_after_phase"],
           "grew": [p["grew"] for p in log["phases"]]}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--steps_task", type=int, default=2000)
    p.add_argument("--tag", default="step4")
    a = p.parse_args()
    out = []
    for s in [int(x) for x in a.seeds.split(",")]:
        for arm in ("labels", "replay", "both"):
            r = run(s, arm, steps_task=a.steps_task)
            print(json.dumps(r), flush=True)
            out.append(r)
    T.save_run(a.tag, out)
    print("\n=== ETAPE 4 ===")
    for arm in ("labels", "replay", "both"):
        rows = [r for r in out if r["arm"] == arm]
        print(arm,
              "retB", [round(r["retB"], 3) for r in rows],
              "mean", round(float(np.mean([r["retB"] for r in rows])), 4),
              "retC", [round(r["retC"], 3) for r in rows],
              "forgetA", [round(r["forget_A"], 3) for r in rows],
              "sec/step", round(float(np.mean([r["sec_per_step"] for r in rows])), 5))
