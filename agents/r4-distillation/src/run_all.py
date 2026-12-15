#!/usr/bin/env python3
"""Run the student arms two at a time (2 cores, 1 torch thread per run)."""
import subprocess
import sys
import time

PY = ".venv/bin/python"
LAB = "src/distill_lab.py"
OUT = "results/recherche/distillation"
T = f"{OUT}/teacher_d224.pt"
CACHE = "data/teacher_logits.f16.npy"
COM = f"--d 64 --layers 2 --heads 4 --ctx 64 --batch 32 --lr 3e-3 --minutes 5 --threads 1"

ARMS = []
# 1. control: text only, same budget (protocol reference, 3 seeds)
for s in range(3):
    ARMS.append((f"ce_s{s}", f"--name ce_s{s} --outdir {OUT} --mode ce {COM} --seed {s}"))
# 2. equal-number-of-updates control: same steps as the live-teacher KD runs
for s in range(3):
    ARMS.append((f"ce2k_s{s}", f"--name ce2k_s{s} --outdir {OUT} --mode ce --d 64 --layers 2 --heads 4 --ctx 64 --batch 32 --lr 3e-3 --minutes 1 --threads 1 --seed {s}"))
# 3. live teacher, KL temperature 1 and 2 (3 seeds each)
for temp in (1, 2):
    for s in range(3):
        ARMS.append((f"kdT{temp}_s{s}", f"--name kdT{temp}_s{s} --outdir {OUT} --mode kd {COM} --seed {s} --teacher {T} --temp {temp}"))
# 4. precomputed soft targets, no teacher in the loop (3 seeds each)
for s in range(3):
    ARMS.append((f"kdc_s{s}", f"--name kdc_s{s} --outdir {OUT} --mode kdc {COM} --seed {s} --cache {CACHE} --temp 2"))
for s in range(3):
    ARMS.append((f"kdcH_s{s}", f"--name kdcH_s{s} --outdir {OUT} --mode kdc {COM} --seed {s} --cache {CACHE} --temp 2 --kd-alpha 0.5"))
# 5. teacher-generated text, share of real text (1 seed, screening pass)
for mix, nm in [(0.0, "00"), (0.25, "25"), (0.5, "50"), (1.0, "100")]:
    ARMS.append((f"synth{nm}", f"--name synth{nm} --outdir {OUT} --mode synth {COM} --seed 0 --synth-file data/synth_mix.txt --synth-mix {mix}"))
# 6. curriculum easy->hard vs random order, same sentences (1 seed each)
ARMS.append(("currEasy", f"--name currEasy --outdir {OUT} --mode curr {COM} --seed 0 --stream data/stream_easy.txt"))
ARMS.append(("currRand", f"--name currRand --outdir {OUT} --mode curr {COM} --seed 0 --stream data/stream_random.txt"))
# 7. tiny 30k student: distilled vs text only (3 seeds, 2.5 min)
TINY = "--d 44 --layers 1 --heads 4 --ctx 64 --batch 32 --lr 3e-3 --minutes 2.5 --threads 1"
for s in range(3):
    ARMS.append((f"tiny_ce_s{s}", f"--name tiny_ce_s{s} --outdir {OUT} --mode ce {TINY} --seed {s}"))
for s in range(3):
    ARMS.append((f"tiny_kd_s{s}", f"--name tiny_kd_s{s} --outdir {OUT} --mode kdc {TINY} --seed {s} --cache {CACHE} --temp 2"))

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
