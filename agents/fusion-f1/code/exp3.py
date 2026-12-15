"""Etape 3: curriculum 8 taches, pile complete (croissance + etiquettes + phase 2 + routeur)."""
import argparse, json
import numpy as np
from pulse import train as T, curriculum as CU, tasks


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--steps_task", type=int, default=1200)
    p.add_argument("--steps_text", type=int, default=400)
    p.add_argument("--tag", default="step3")
    a = p.parse_args()
    out = []
    for s in [int(x) for x in a.seeds.split(",")]:
        r = CU.run_curriculum(s, steps_task=a.steps_task, steps_text=a.steps_text, verbose=True)
        print(json.dumps({k: v for k, v in r.items() if k != "phases"}), flush=True)
        out.append(r)
    T.save_run(a.tag, out)
    print("\n=== ETAPE 3 ===")
    print("retention mean", [round(r["retention_mean"], 3) for r in out])
    print("retention min ", [round(r["retention_min"], 3) for r in out])
    for n in tasks.TASK_NAMES[1:]:
        print(n, [round(r["retention"][n], 3) for r in out])
    print("d_end", [r["d_end"] for r in out], "params", [r["params_end"] for r in out])
    print("forgetA", [round(r["forget_A"], 3) for r in out])
    print("router", [r["router"] for r in out])
    print("capacity (acc at end of own phase)", [{p["task"]: round(p["acc_after_phase"], 2)
                                                  for p in r["phases"]} for r in out])
