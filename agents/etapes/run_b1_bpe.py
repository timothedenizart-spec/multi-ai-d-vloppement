"""Plan et execution de la brique 1a : BPE 1024 en etapes."""
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim.engine import run_plan
from pulse_essaim import bpe


def build_plan(run_dir, vocab_size=1024, n_chunks=4, merge_block=64):
    shared = os.path.join(run_dir, "shared")
    os.makedirs(shared, exist_ok=True)
    for s in ("train", "val", "test"):
        shutil.copyfile(os.path.join(ROOT, "data", f"{s}.txt"), os.path.join(shared, f"{s}.txt"))
    train_path = os.path.join(shared, "train.txt")
    text = open(train_path, encoding="utf-8").read()
    n = len(text)
    base = len(bpe.base_vocab_of(text))
    to_do = vocab_size - base
    stages = []
    # 1) comptage des mots types par blocs de texte
    for c in range(n_chunks):
        a, b = (c * n) // n_chunks, ((c + 1) * n) // n_chunks
        stages.append({
            "id": f"count_{c}", "label": f"comptage mots {a}..{b}",
            "module": "pulse_essaim.bpe_stages", "func": "count_chunk",
            "args": {"path": train_path, "start": a, "end": b},
            "inputs": {}, "outputs": ["counts.pkl"], "free_inputs": False,
        })
    counts = [os.path.join(run_dir, "ckpt", f"count_{c}", "counts.pkl") for c in range(n_chunks)]
    stages.append({
        "id": "count_merge", "label": "fusion des compteurs + vocab de base",
        "module": "pulse_essaim.bpe_stages", "func": "merge_counts",
        "args": {"count_files": counts, "vocab_size": vocab_size},
        "inputs": {}, "outputs": ["bpe_state.pkl"], "free_inputs": False,
    })
    prev = "ckpt/count_merge/bpe_state.pkl"
    left = to_do
    b = 0
    while left > 0:
        k = min(merge_block, left)
        sid = f"merge_{b:02d}"
        stages.append({
            "id": sid, "label": f"fusions BPE {b*merge_block}..{b*merge_block+k}",
            "module": "pulse_essaim.bpe_stages", "func": "merge_block",
            "args": {"n_merges": k},
            "inputs": {"state": prev}, "outputs": ["bpe_state.pkl"], "free_inputs": True,
        })
        prev = f"ckpt/{sid}/bpe_state.pkl"
        left -= k
        b += 1
    # 3) encodage des trois splits + controle du vocabulaire
    for split in ("train", "val", "test"):
        stages.append({
            "id": f"encode_{split}", "label": f"encodage BPE {split}",
            "module": "pulse_essaim.bpe_stages", "func": "encode_split",
            "args": {"split": split},
            "inputs": {"state": prev}, "outputs": [f"{split}_ids.npy"], "free_inputs": False,
        })
    stages.append({
        "id": "vocab_check", "label": "controle vocabulaire 1024",
        "module": "pulse_essaim.bpe_stages", "func": "vocab_check",
        "args": {}, "inputs": {"state": prev}, "outputs": [], "free_inputs": False,
    })
    stages.append({
        "id": "tok_chars", "label": "longueurs en caracteres des jetons",
        "module": "pulse_essaim.b1_stages", "func": "export_vocab_chars",
        "args": {}, "inputs": {"state": prev}, "outputs": ["tok_chars.npy"], "free_inputs": False,
    })
    return {
        "name": "b1a_bpe_1024", "run_dir": run_dir, "guard_bytes": 5_800_000_000,
        "stages": stages,
        "meta": {"vocab_size": vocab_size, "base_vocab": base, "merges": to_do,
                 "train_chars": n, "merge_block": merge_block},
    }


if __name__ == "__main__":
    run_dir = os.path.join(ROOT, "runs", "b1_bpe")
    plan = build_plan(run_dir)
    summary = run_plan(plan)
    print(summary)
