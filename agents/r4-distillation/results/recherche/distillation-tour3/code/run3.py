#!/usr/bin/env python3
"""Tour-3 driver: through put bench before each pair, fixed step budgets everywhere.

Every arm trains for a fixed NUMBER OF STEPS, so a slow machine cannot be mistaken
for a worse method. The bench records the real throughput of the machine right
before each pair.
"""
import subprocess
import sys
import time

PY = ".venv/bin/python"
LAB = "results/recherche/distillation-tour3/code/lab3.py"
BENCH = "results/recherche/distillation-tour3/code/bench3.py"
OUT = "results/recherche/distillation-tour3"
OLDC = "data/teacher_logits.f16.npy"
NEWC = "results/recherche/distillation-tour3/teacher_logits_t3.f16.npy"
BASE = "--d 64 --layers 2 --heads 4 --ctx 64 --batch 32 --lr 3e-3 --threads 1"
STEP = 5000
STEP3 = 7200  # same step count as the turn-2 kdc/ce pair, for a matched comparison

ARMS = []


def add(name, args):
    ARMS.append((name, f"--name {name} --outdir {OUT} {args}"))


# Point 5 bis - synthetic text at equal number of steps (100/75/50/25 % real)
for mix, nm in [(0.75, "75"), (0.5, "50"), (0.25, "25")]:
    for s in range(3):
        add(f"q_syn{nm}_s{s}", f"--mode synth {BASE} --max-steps {STEP} --minutes 30 --seed {s} --synth-file data/synth_mix.txt --synth-mix {mix}")
for s in range(3):
    add(f"q_ce_s{s}", f"--mode ce {BASE} --max-steps {STEP} --minutes 30 --seed {s}")
# Point 3 - stronger teacher vs turn-2 teacher vs text alone, same steps, 3 seeds
for s in range(3):
    add(f"q_newkd_s{s}", f"--mode kdc {BASE} --max-steps {STEP3} --minutes 30 --seed {s} --cache {NEWC} --temp 1 --lam 1")

PHASES = {"p5": [a for a in ARMS if a[0].startswith(("q_syn", "q_ce"))],
          "t3s": [a for a in ARMS if a[0].startswith("q_newkd")]}

phase = sys.argv[1]
todo = list(PHASES[phase])
print(f"{len(todo)} arms to run in phase {phase}", flush=True)
running = []


def bench(tag):
    subprocess.run([PY, BENCH, "--tag", tag, "--threads", "2", "--steps", "30"], check=False)


while todo or running:
    while todo and len(running) < 2:
        if not running:
            bench(f"{phase}_{todo[0][0]}")
        name, args = todo.pop(0)
        log = open(f"{OUT}/{name}.log", "w")
        p = subprocess.Popen([PY, LAB, "train"] + args.split(), stdout=log, stderr=subprocess.STDOUT)
        running.append((name, p, time.time()))
        print(f"start {name} at {time.strftime('%H:%M:%S')}", flush=True)
    time.sleep(5)
    for r in list(running):
        if r[1].poll() is not None:
            print(f"done {r[0]} rc={r[1].returncode} {time.time() - r[2]:.0f}s", flush=True)
            running.remove(r)
print("phase done", flush=True)
