"""Plan et execution de la brique R1 (donnees + BPE + encodage) par etapes.

Usage :
  python3 run_r1.py --tok bpe1024 --chars 10000000 --tokchars 3000000 --seed 0 \
      --corpus-dir /chemin/corpus --run-dir /chemin/run_10M
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from pulse_essaim.engine import run_plan
from pulse_essaim import r1_stages

GUARD_BYTES = 5_800_000_000        # marge 0,41 Go sous le plafond 6,21 Go


def build_plan(run_dir, corpus_dir, vocab_size, chars, tokchars, seed,
               packet_chars=2_000_000, guard_bytes=GUARD_BYTES,
               min_free_bytes=None, max_run_bytes=None):
    run_dir = os.path.abspath(run_dir)
    corpus_dir = os.path.abspath(corpus_dir)
    packet_chars = int(packet_chars)
    if packet_chars != r1_stages.SLICE:
        raise SystemExit(
            f"paquet={packet_chars} refuse : tokexp encode par tranches de "
            f"{r1_stages.SLICE} caracteres ; toute autre taille casse l'invariance")
    base_args = {}
    if min_free_bytes is not None:
        base_args["min_free_bytes"] = int(min_free_bytes)
    if max_run_bytes is not None:
        base_args["max_run_bytes"] = int(max_run_bytes)
    stages = []
    stages.append({
        "id": "prep_train", "label": "corpus train + toktext (flux par livre)",
        "module": "pulse_essaim.r1_stages", "func": "prep_train",
        "args": {"corpus_dir": corpus_dir, "chars": chars, "tokchars": tokchars,
                 **base_args},
        "inputs": {}, "outputs": ["train.txt", "toktext.txt"], "free_inputs": False,
    })
    stages.append({
        "id": "prep_valid", "label": "validation 100 k (livre 17489)",
        "module": "pulse_essaim.r1_stages", "func": "prep_valid",
        "args": {"corpus_dir": corpus_dir, **base_args},
        "inputs": {}, "outputs": ["valid.txt"], "free_inputs": False,
    })
    stages.append({
        "id": "train_bpe", "label": f"BPE {vocab_size} sur toktext",
        "module": "pulse_essaim.r1_stages", "func": "train_bpe",
        "args": {"vocab_size": vocab_size, **base_args},
        "inputs": {"toktext": "ckpt/prep_train/toktext.txt"},
        "outputs": ["bpe.json", "bpe_meta.json"],
        "free_inputs": False,
    })
    n_packets = int(math.ceil(chars / r1_stages.SLICE))
    for k in range(n_packets):
        start = k * r1_stages.SLICE
        end = min(start + r1_stages.SLICE, chars)
        stages.append({
            "id": f"encode_{k:02d}",
            "label": f"encodage paquet {k} ({start}..{end})",
            "module": "pulse_essaim.r1_stages", "func": "encode_packet",
            "args": {"index": k, "start": start, "end": end, **base_args},
            "inputs": {"tokenizer": "ckpt/train_bpe/bpe.json",
                       "text": "ckpt/prep_train/train.txt"},
            "outputs": ["ids.npy"], "free_inputs": False,
        })
    concat_inputs = {f"packet_{k:03d}": f"ckpt/encode_{k:02d}/ids.npy"
                     for k in range(n_packets)}
    stages.append({
        "id": "concat_train", "label": "concatenation ordonnee train (memmap)",
        "module": "pulse_essaim.r1_stages", "func": "concat_train",
        "args": {"chars": chars, **base_args},
        "inputs": concat_inputs, "outputs": ["train_ids.npy"], "free_inputs": True,
    })
    stages.append({
        "id": "encode_valid", "label": "encodage validation (100 k)",
        "module": "pulse_essaim.r1_stages", "func": "encode_valid",
        "args": {**base_args},
        "inputs": {"tokenizer": "ckpt/train_bpe/bpe.json",
                   "text": "ckpt/prep_valid/valid.txt"},
        "outputs": ["valid_ids.npy"], "free_inputs": False,
    })
    stages.append({
        "id": "manifest", "label": "manifeste SHA-256 de sortie",
        "module": "pulse_essaim.r1_stages", "func": "manifest",
        "args": {"vocab_size": vocab_size, "chars": chars, "tokchars": tokchars},
        "inputs": {"tokenizer": "ckpt/train_bpe/bpe.json",
                   "meta": "ckpt/train_bpe/bpe_meta.json",
                   "train": "ckpt/prep_train/train.txt",
                   "toktext": "ckpt/prep_train/toktext.txt",
                   "valid": "ckpt/prep_valid/valid.txt",
                   "train_ids": "ckpt/concat_train/train_ids.npy",
                   "valid_ids": "ckpt/encode_valid/valid_ids.npy"},
        "outputs": ["manifest.json"], "free_inputs": False,
    })
    return {
        "name": f"r1_{vocab_size}_{chars}_{tokchars}",
        "run_dir": run_dir,
        "guard_bytes": int(guard_bytes),
        "stages": stages,
        "meta": {"vocab_size": vocab_size, "chars": chars, "tokchars": tokchars,
                 "seed": seed, "packet_chars": packet_chars,
                 "n_packets": n_packets, "corpus_dir": corpus_dir},
    }


def preflight(run_dir, corpus_dir, chars, tokchars, min_free_bytes=None,
              max_run_bytes=None):
    """Controle disque et sources avant de lancer le premier worker."""
    if not os.path.isdir(corpus_dir):
        raise SystemExit(f"corpus introuvable: {corpus_dir}")
    # Borne large : texte x4 + jetons x32 (8 o par jeton, <= 4 jetons/car).
    need = 4 * (chars + max(chars, tokchars) + r1_stages.N_VALID) + 32 * chars + 10_000_000
    info = r1_stages.disk_check(run_dir, need, min_free=min_free_bytes,
                                max_run=max_run_bytes)
    info["estimated_need_bytes"] = need
    info["corpus_dir"] = corpus_dir
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "preflight.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="bpe1024", help="bpeN uniquement")
    ap.add_argument("--chars", type=int, default=10_000_000)
    ap.add_argument("--tokchars", type=int, default=3_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--packet-chars", type=int, default=r1_stages.SLICE)
    ap.add_argument("--guard-bytes", type=int, default=GUARD_BYTES)
    ap.add_argument("--min-free-bytes", type=int, default=None)
    ap.add_argument("--max-run-bytes", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    if not a.tok.startswith("bpe"):
        raise SystemExit("R1 etapes : --tok doit etre bpeN (ex. bpe1024)")
    V = int(a.tok[3:])
    run_dir = os.path.abspath(a.run_dir)
    corpus_dir = os.path.abspath(a.corpus_dir)
    if not a.force:
        preinfo = preflight(run_dir, corpus_dir, a.chars, a.tokchars,
                            a.min_free_bytes, a.max_run_bytes)
        if not a.quiet:
            print("preflight:", json.dumps(preinfo), flush=True)
    plan = build_plan(run_dir, corpus_dir, V, a.chars, a.tokchars, a.seed,
                      packet_chars=a.packet_chars, guard_bytes=a.guard_bytes,
                      min_free_bytes=a.min_free_bytes, max_run_bytes=a.max_run_bytes)
    summary = run_plan(plan, force=a.force, quiet=a.quiet)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    sys.exit(0 if summary["failed_stage"] is None else 1)


if __name__ == "__main__":
    main()
