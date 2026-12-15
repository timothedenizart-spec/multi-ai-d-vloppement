#!/usr/bin/env python3
"""Tour 2 driver: 2 runs at a time (2 cores, 1 torch thread per run).

Order = the five open points, cheap parts first, so that a run-out of machine time
leaves a usable partial answer for each point.
"""
import subprocess
import sys
import time

PY = ".venv/bin/python"
LAB = "results/recherche/distillation-tour2/code/lab2.py"
OUT = "results/recherche/distillation-tour2"
T = "results/recherche/distillation/teacher_d224.pt"
CACHE = "data/teacher_logits.f16.npy"
BASE = "--d 64 --layers 2 --heads 4 --ctx 64 --batch 32 --lr 3e-3 --threads 1"
BIG = "--d 112 --layers 2 --heads 4 --ctx 64 --batch 32 --lr 3e-3 --threads 1"
SYN = "data/synth_mix.txt"

ARMS = []


def add(name, args):
    ARMS.append((name, f"--name {name} --outdir {OUT} {args}"))


# P0 - turn-1 reference reproduced on this machine (text only, 5 min, 3 seeds)
for s in range(3):
    add(f"ce5_s{s}", f"--mode ce {BASE} --minutes 5 --seed {s}")

# P1 - cached soft targets (T=1, lambda=1) against text only, bpc vs number of steps
for n in (3600, 7200, 10800):
    for s in range(3):
        add(f"p1c{n}_s{s}", f"--mode kdc {BASE} --max-steps {n} --minutes 30 --seed {s} --cache {CACHE} --temp 1 --lam 1")
    for s in range(3):
        add(f"p1t{n}_s{s}", f"--mode ce {BASE} --max-steps {n} --minutes 30 --seed {s}")

# P2 - student size: 300k parameters (0.3M), text only vs cached soft targets
for s in range(3):
    add(f"p2ce_s{s}", f"--mode ce {BIG} --minutes 5 --seed {s}")
    add(f"p2kd_s{s}", f"--mode kdc {BIG} --minutes 5 --seed {s} --cache {CACHE} --temp 1 --lam 1")

# P3 - temperature 1 / 2 / 4 at an equal number of steps, cached and live
for temp in (2, 4):
    for s in range(3):
        add(f"p3c_T{temp}_s{s}", f"--mode kdc {BASE} --max-steps 7200 --minutes 30 --seed {s} --cache {CACHE} --temp {temp} --lam 1")
for temp in (1, 2, 4):
    for s in range(3):
        add(f"p3d_T{temp}_s{s}", f"--mode kd {BASE} --max-steps 1800 --minutes 30 --seed {s} --teacher {T} --temp {temp} --lam 1")

# P4 - soft targets mixed with the real-text loss
for lam in (0.1, 0.3, 0.5):
    for s in range(3):
        add(f"p4_l{lam}_s{s}", f"--mode kdc {BASE} --minutes 5 --seed {s} --cache {CACHE} --temp 1 --lam {lam}")

# P5 - synthetic text at equal total cost: 2.5 min of generation charged, 2.5 min to learn
for mix, nm in [(0.75, "75"), (0.5, "50"), (0.25, "25")]:
    for s in range(3):
        add(f"p5_syn{nm}_s{s}", f"--mode synth {BASE} --minutes 2.5 --seed {s} --synth-file {SYN} --synth-mix {mix}")
for s in range(3):
    add(f"p5_ce_s{s}", f"--mode ce {BASE} --minutes 2.5 --seed {s}")

# P1 (suite) - 6x the 5-minute step count, if machine time is left
for s in range(3):
    add(f"p1c21600_s{s}", f"--mode kdc {BASE} --max-steps 21600 --minutes 40 --seed {s} --cache {CACHE} --temp 1 --lam 1")

only = sys.argv[1:] if len(sys.argv) > 1 else None
todo = [a for a in ARMS if only is None or a[0] in only]
print(f"{len(todo)} arms to run", flush=True)
running = []
while todo or running:
    while todo and len(running) < 2:
        name, args = todo.pop(0)
        log = open(f"{OUT}/{name}.log", "w")
        p = subprocess.Popen([PY, LAB, "train"] + args.split(), stdout=log, stderr=subprocess.STDOUT)
        running.append((name, p, time.time()))
        print(f"start {name}", flush=True)
    time.sleep(5)
    for r in list(running):
        if r[1].poll() is not None:
            print(f"done {r[0]} rc={r[1].returncode} {time.time() - r[2]:.0f}s", flush=True)
            running.remove(r)
print("all arms done", flush=True)
