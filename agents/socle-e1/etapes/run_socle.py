"""Construit le plan et lance le moteur d'etapes sur le socle E1."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ETAPES_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ETAPES_ROOT.parent
for _p in (str(ETAPES_ROOT), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pulse.corpus import load_manifest
from pulse_essaim import engine

GUARD_BYTES = 5_800_000_000
DISK_RESERVE_BYTES = 256_000_000


def build_plan(run_dir: Path, data_dir: Path, *, steps: int, blocks: int,
               batch_size: int, seq_len: int, seed: int,
               norm_packets: int, bpe_packets: int) -> dict:
    run_dir = run_dir.resolve()
    data_dir = data_dir.resolve()
    if steps % blocks != 0 or blocks < 1:
        raise ValueError("steps doit etre divisible par blocks")
    if norm_packets < 1 or bpe_packets < 1:
        raise ValueError("norm_packets et bpe_packets doivent etre >= 1")
    manifest_path = data_dir / "sources.csv"
    raw_dir = data_dir / "raw"
    sources = load_manifest(manifest_path)
    missing_raw = [s.filename for s in sources if not (raw_dir / s.filename).exists()]
    if missing_raw:
        raise FileNotFoundError(
            "fichiers bruts absents de %s : %s. Telecharger les sources du manifeste "
            "(domaine public, URLs dans %s) avant de lancer la normalisation."
            % (raw_dir, ", ".join(missing_raw[:5]), manifest_path)
        )
    n_sources = len(sources)
    stages = []

    def add(stage_id, label, module, func, inputs=None, outputs=None, args=None,
            free_inputs=False):
        stages.append({
            "id": stage_id,
            "label": label,
            "module": module,
            "func": func,
            "inputs": inputs or {},
            "outputs": outputs or [],
            "args": args or {},
            "free_inputs": free_inputs,
        })

    # 1. Normalisation : livres bruts par paquets contigus, ordre du manifeste.
    for i in range(norm_packets):
        start = (i * n_sources) // norm_packets
        end = ((i + 1) * n_sources) // norm_packets
        add(
            f"norm_packet_{i:02d}",
            f"Normalisation livres [{start}:{end}]",
            "socle_stages", "norm_packet",
            outputs=["packet.pkl"],
            args={"manifest_path": str(manifest_path), "raw_dir": str(raw_dir),
                  "start": start, "end": end, "ratio": 0.9, "min_chars": 1000,
                  "dedupe": True},
        )
    add(
        "norm_assemble", "Assemblage corpus normalise (ordre exact)",
        "socle_stages", "norm_assemble",
        inputs={f"packet_{i:02d}": f"ckpt/norm_packet_{i:02d}/packet.pkl"
                for i in range(norm_packets)},
        outputs=["train.txt", "val.txt", "corpus.txt", "corpus_meta.json"],
        args={"ratio": 0.9, "min_chars": 1000, "dedupe": True},
    )

    # 2. BPE 1024 + repli caractere, train en gros paquets.
    add(
        "bpe_prepare", "BPE 1024 (troncature BPE 4000)",
        "socle_stages", "bpe_prepare",
        inputs={"bpe_source": str(data_dir / "bpe.json")},
        outputs=["bpe1024.json"],
    )
    add(
        "bpe_known", "Vocabulaire connu + repli caractere",
        "socle_stages", "bpe_known",
        inputs={"train_txt": "ckpt/norm_assemble/train.txt",
                "bpe_json": "ckpt/bpe_prepare/bpe1024.json"},
        outputs=["fallback.json"],
    )
    for i in range(bpe_packets):
        add(
            f"bpe_encode_train_{i:02d}", f"Encodage BPE train paquet {i + 1}/{bpe_packets}",
            "socle_stages", "bpe_encode_packet",
            inputs={"text": "ckpt/norm_assemble/train.txt",
                    "bpe_json": "ckpt/bpe_prepare/bpe1024.json",
                    "fallback_json": "ckpt/bpe_known/fallback.json"},
            outputs=["ids.npy", "lens.npy"],
            args={"split": "train", "packet_index": i, "n_packets": bpe_packets},
        )
    add(
        "bpe_encode_val", "Encodage BPE validation",
        "socle_stages", "bpe_encode_packet",
        inputs={"text": "ckpt/norm_assemble/val.txt",
                "bpe_json": "ckpt/bpe_prepare/bpe1024.json",
                "fallback_json": "ckpt/bpe_known/fallback.json"},
        outputs=["ids.npy", "lens.npy"],
        args={"split": "val", "packet_index": 0, "n_packets": 1},
    )
    add(
        "bpe_encode_test", "Encodage BPE phrases test",
        "socle_stages", "bpe_encode_test",
        inputs={"test_csv": str(data_dir / "e10_test_phrases.csv"),
                "bpe_json": "ckpt/bpe_prepare/bpe1024.json",
                "fallback_json": "ckpt/bpe_known/fallback.json"},
        outputs=["test_ids.npy", "test_lens.npy", "test_phrases.pt"],
    )
    assemble_inputs = {}
    for i in range(bpe_packets):
        assemble_inputs[f"train_{i:02d}_ids"] = f"ckpt/bpe_encode_train_{i:02d}/ids.npy"
        assemble_inputs[f"train_{i:02d}_lens"] = f"ckpt/bpe_encode_train_{i:02d}/lens.npy"
    assemble_inputs.update({
        "val_ids": "ckpt/bpe_encode_val/ids.npy",
        "val_lens": "ckpt/bpe_encode_val/lens.npy",
        "test_ids": "ckpt/bpe_encode_test/test_ids.npy",
        "test_lens": "ckpt/bpe_encode_test/test_lens.npy",
    })
    add(
        "bpe_assemble", "Assemblage tokens BPE 1024",
        "socle_stages", "bpe_assemble",
        inputs=assemble_inputs,
        outputs=["e10_tok.pt", "token_counts.json"],
        args={"n_packets": bpe_packets},
    )
    add(
        "bpe_payload", "Mesures E10 (OOV, trigrammes)",
        "socle_stages", "bpe_payload",
        inputs={"train_txt": "ckpt/norm_assemble/train.txt",
                "val_txt": "ckpt/norm_assemble/val.txt",
                "bpe_json": "ckpt/bpe_prepare/bpe1024.json",
                "fallback_json": "ckpt/bpe_known/fallback.json",
                "test_csv": str(data_dir / "e10_test_phrases.csv"),
                "test_ids": "ckpt/bpe_encode_test/test_ids.npy",
                "test_lens": "ckpt/bpe_encode_test/test_lens.npy",
                "token_counts": "ckpt/bpe_assemble/token_counts.json"},
        outputs=["e10_data.json"],
    )

    # 3. Preparation des signaux : 5 gros blocs de 20 pas + val + test.
    train_signals = [f"signals_train_{b:02d}.pt" for b in range(blocks)]
    add(
        "prep_signals", f"Preparation signaux ({steps} pas, {blocks} blocs)",
        "socle_stages", "prep_signals",
        inputs={"tok": "ckpt/bpe_assemble/e10_tok.pt",
                "test_phrases": "ckpt/bpe_encode_test/test_phrases.pt"},
        outputs=train_signals + ["signals_val.pt", "signals_test.pt", "signals_meta.json"],
        args={"steps": steps, "blocks": blocks, "batch_size": batch_size,
              "seq_len": seq_len, "seed": seed, "val_seq_len": 128,
              "val_batches": 64},
    )

    # 4. Modele PULSE 605 538 parametres : init, blocs, eval, export.
    add(
        "init_model", "Initialisation PULSE d48/BPE1024 (605 538 params)",
        "socle_stages", "init_model",
        outputs=["state.pt"],
        args={"d_model": 48, "adapter_hidden": 4842, "seed": seed,
              "minutes": 15.0, "steps": steps, "seq_len": seq_len,
              "batch_size": batch_size},
    )
    block_steps = steps // blocks
    for b in range(blocks):
        prev_state = "ckpt/init_model/state.pt" if b == 0 else f"ckpt/train_{b - 1:02d}/state.pt"
        s0 = b * block_steps + 1
        s1 = (b + 1) * block_steps
        add(
            f"train_{b:02d}", f"Entrainement pas {s0}-{s1}",
            "socle_stages", "train_block",
            inputs={"state": prev_state,
                    "signals": f"ckpt/prep_signals/signals_train_{b:02d}.pt"},
            outputs=["state.pt"],
            args={"block_index": b, "block_steps": block_steps},
        )
    final_state = f"ckpt/train_{blocks - 1:02d}/state.pt"
    add(
        "eval_val", "Evaluation val (64 fenetres) + phrases test",
        "socle_stages", "eval_val",
        inputs={"state": final_state,
                "signals_val": "ckpt/prep_signals/signals_val.pt",
                "signals_test": "ckpt/prep_signals/signals_test.pt"},
        outputs=["eval_val.json"],
    )
    add(
        "export_model", "Export poids du modele final",
        "socle_stages", "export_model",
        inputs={"state": final_state},
        outputs=["model.pt", "model_meta.json"],
    )
    return {
        "name": "socle-e1-normalisation-bpe1024-signaux-modele-605538",
        "run_dir": str(run_dir),
        "guard_bytes": GUARD_BYTES,
        "disk_reserve_bytes": DISK_RESERVE_BYTES,
        "stages": stages,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Execute le socle E1 par etapes")
    ap.add_argument("--run-dir", default="/tmp/socle_etapes_run")
    ap.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "corpus2"))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--norm-packets", type=int, default=4)
    ap.add_argument("--bpe-packets", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    plan = build_plan(Path(a.run_dir), Path(a.data_dir), steps=a.steps,
                      blocks=a.blocks, batch_size=a.batch_size, seq_len=a.seq_len,
                      seed=a.seed, norm_packets=a.norm_packets,
                      bpe_packets=a.bpe_packets)
    plan["plan_build_s"] = time.time() - t0
    summary = engine.run_plan(plan, force=a.force, quiet=a.quiet)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if summary["failed_stage"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
