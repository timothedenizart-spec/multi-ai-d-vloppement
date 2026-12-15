"""Dump the task->symbol->neuron label table for one run, as evidence for the tagging rule."""
import csv

from pulse.harness import ArmCfg, run_arm
from pulse.tasks import build_tasks

tasks = build_tasks(0)
r = run_arm(ArmCfg("full"), tasks, seed=0, verbose=False)
model = r["model"]

with open("results/tags_full_s0.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["symbol", "neuron_id", "label", "is_core", "core_rank"])
    for t in tasks:
        core = model.core.get(t.idx, [])
        for nid, label in model.tags.get(t.idx, []):
            rank = core.index(nid) + 1 if nid in core else ""
            w.writerow([t.symbol, nid, label, int(nid in core), rank])

print("exemple pour T3 :", [lbl for _, lbl in model.tags[2]][:8])
print("core T3 :", [f"T3-{i:03d}" for i in model.core[2]])
print("total neurones:", model.n_neurons(), "| total étiquetés:",
      sum(len(v) for v in model.tags.values()))
