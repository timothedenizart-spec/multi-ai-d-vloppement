"""Verifie l'invariance bit-a-bit et produit les mesures avant/apres."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

ETAPES_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ETAPES_ROOT.parent
for _p in (str(ETAPES_ROOT), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from pulse_essaim import ckpt
from pulse_essaim.ckpt import DiskGuardError
from pulse_essaim.measure import (CEILING_BYTES, DISK_RESERVE_BYTES, GUARD_BYTES,
                                  GUARD_MARGIN_BYTES, OOM_OBSERVED_BYTES)
from socle_stages import EXPECTED_PARAMS, state_dict_digest


def _last_rows(trace_path: Path):
    rows = []
    if trace_path.exists():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    by_id = {}
    order = []
    for row in rows:
        sid = row["stage_id"]
        if sid not in by_id:
            order.append(sid)
        if row.get("status") == "ok" and not row.get("resumed"):
            by_id[sid] = row
        elif sid not in by_id:
            by_id[sid] = row
    return [by_id[s] for s in order]


def main() -> int:
    ap = argparse.ArgumentParser(description="Verifie invariance et collecte les mesures")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--mesures-dir", default=str(ETAPES_ROOT / "mesures"))
    a = ap.parse_args()
    run_dir = Path(a.run_dir).resolve()
    ref_dir = Path(a.ref_dir).resolve()
    mesures_dir = Path(a.mesures_dir).resolve()
    mesures_dir.mkdir(parents=True, exist_ok=True)
    data_dir = PROJECT_ROOT / "data" / "corpus2"
    ref = json.loads((ref_dir / "normal_result.json").read_text(encoding="utf-8"))

    rows = _last_rows(run_dir / "trace.jsonl")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    by_id = {r["stage_id"]: r for r in rows}
    all_ok = bool(rows) and all(r.get("status") == "ok" for r in rows) and summary.get("failed_stage") is None

    # 1. Normalisation : fichiers identiques aux fichiers suivis de la branche.
    norm_ok = True
    norm_details = {}
    for fn in ("train.txt", "val.txt", "corpus.txt"):
        staged = (run_dir / "ckpt" / "norm_assemble" / fn).read_bytes()
        tracked = (data_dir / fn).read_bytes()
        norm_details[fn] = {
            "staged_sha256": ckpt.sha256_file(str(run_dir / "ckpt" / "norm_assemble" / fn)),
            "tracked_sha256": ckpt.sha256_file(str(data_dir / fn)),
            "equal": staged == tracked,
        }
        norm_ok = norm_ok and staged == tracked
    staged_meta = json.loads((run_dir / "ckpt" / "norm_assemble" / "corpus_meta.json").read_text(encoding="utf-8"))
    tracked_meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    meta_equal = staged_meta == tracked_meta
    norm_ok = norm_ok and meta_equal
    norm_metrics = by_id["norm_assemble"]["metrics"]
    norm_shas_match = all(norm_metrics[k] == ref["normalized"][k]
                          for k in ("clean_sha256", "train_sha256", "val_sha256"))
    norm_ok = norm_ok and norm_shas_match

    # 2. BPE 1024, repli caractere, payload E10, tokens.
    bpe_ok = True
    bpe_files = {
        "bpe1024.json": run_dir / "ckpt" / "bpe_prepare" / "bpe1024.json",
        "fallback.json": run_dir / "ckpt" / "bpe_known" / "fallback.json",
        "e10_bpe1024.json": data_dir / "e10_bpe1024.json",
        "e10_bpe1024_oov.json": data_dir / "e10_bpe1024_oov.json",
    }
    bpe_bytes_equal = {
        "e10_bpe1024.json": bpe_files["bpe1024.json"].read_bytes() == bpe_files["e10_bpe1024.json"].read_bytes(),
        "e10_bpe1024_oov.json": bpe_files["fallback.json"].read_bytes() == bpe_files["e10_bpe1024_oov.json"].read_bytes(),
    }
    bpe_ok = bpe_ok and all(bpe_bytes_equal.values())
    staged_payload = json.loads((run_dir / "ckpt" / "bpe_payload" / "e10_data.json").read_text(encoding="utf-8"))
    tracked_payload = json.loads((PROJECT_ROOT / "results" / "e10_data.json").read_text(encoding="utf-8"))
    payload_equal = staged_payload == tracked_payload == ref["bpe"]["payload"]
    bpe_ok = bpe_ok and payload_equal
    staged_counts = json.loads((run_dir / "ckpt" / "bpe_assemble" / "token_counts.json").read_text(encoding="utf-8"))
    token_equal = (staged_counts["tokenized_sha256"] == ref["bpe"]["tokenized_sha256"]
                   and staged_counts["train_tokens"] == ref["bpe"]["payload"]["train_tokens"]
                   and staged_counts["val_tokens"] == ref["bpe"]["payload"]["val_tokens"])
    bpe_ok = bpe_ok and token_equal

    # 3. Signaux.
    staged_signals = json.loads((run_dir / "ckpt" / "prep_signals" / "signals_meta.json").read_text(encoding="utf-8"))
    signals_ok = staged_signals == ref["signals_meta"]

    # 4. Modele 605 538 parametres + poids identiques au bit pres.
    init_metrics = by_id["init_model"]["metrics"]
    params_ok = (init_metrics["params"] == EXPECTED_PARAMS == ref["params"]
                 and by_id["export_model"]["metrics"]["params"] == EXPECTED_PARAMS)
    init_ok = init_metrics["initial_model_sha256"] == ref["initial_model_sha256"]
    staged_weights = torch.load(run_dir / "ckpt" / "export_model" / "model.pt",
                                map_location="cpu", weights_only=False)
    normal_weights = torch.load(ref_dir / "normal_model.pt",
                                map_location="cpu", weights_only=False)
    keys_equal = sorted(staged_weights) == sorted(normal_weights)
    tensor_equal = keys_equal
    bitwise_equal = keys_equal
    if keys_equal:
        for key in staged_weights:
            a = staged_weights[key]
            b = normal_weights[key]
            if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
                tensor_equal = False
            if a.detach().contiguous().numpy().tobytes() != b.detach().contiguous().numpy().tobytes():
                bitwise_equal = False
    staged_model_sha = state_dict_digest(staged_weights)
    model_ok = (tensor_equal and bitwise_equal and
                staged_model_sha == ref["model_sha256"] and
                by_id["export_model"]["metrics"]["model_sha256"] == staged_model_sha)

    # 5. Evaluation (tolerance 1e-12 sur flottants).
    staged_eval = json.loads((run_dir / "ckpt" / "eval_val" / "eval_val.json").read_text(encoding="utf-8"))
    eval_keys = ["val_loss", "val_bpc", "test_nll_nats", "test_bpc",
                 "test_ppl_char", "test_ppl_token"]
    eval_diffs = {k: abs(float(staged_eval[k]) - float(ref["eval"][k])) for k in eval_keys}
    eval_int_equal = all(staged_eval[k] == ref["eval"][k] for k in
                         ("val_tokens", "val_chars", "test_chars", "test_tokens", "test_phrases", "step"))
    eval_ok = all(d <= 1e-12 for d in eval_diffs.values()) and eval_int_equal
    eval_exact = all(d == 0.0 for d in eval_diffs.values()) and eval_int_equal

    # 6. Gardes memoire/disque.
    guard_ok = (GUARD_BYTES == 5_800_000_000 and GUARD_MARGIN_BYTES == 240_000_000
                and OOM_OBSERVED_BYTES == 6_040_000_000 and CEILING_BYTES == 6_210_000_000
                and int(summary.get("guard_bytes", 0)) == GUARD_BYTES
                and int(summary.get("disk_reserve_bytes", 0)) == DISK_RESERVE_BYTES)
    try:
        ckpt.ensure_disk_space(str(run_dir), needed_bytes=10 ** 18)
        disk_guard_ok = False
    except DiskGuardError:
        disk_guard_ok = True

    invariance_ok = all([all_ok, norm_ok, bpe_ok, signals_ok, params_ok, init_ok,
                         model_ok, eval_ok, guard_ok, disk_guard_ok])
    invariance = {
        "invariance_ok": invariance_ok,
        "all_stages_ok": all_ok,
        "normalisation": {
            "ok": norm_ok, "files": norm_details, "meta_equal": meta_equal,
            "shas_match_reference": norm_shas_match,
        },
        "bpe": {
            "ok": bpe_ok, "bytes_equal_to_tracked": bpe_bytes_equal,
            "payload_equal_tracked_and_reference": payload_equal,
            "tokenized_sha256_equal": token_equal,
            "tokenized_sha256": staged_counts["tokenized_sha256"],
            "train_tokens": staged_counts["train_tokens"],
            "val_tokens": staged_counts["val_tokens"],
        },
        "signaux": {"ok": signals_ok, "meta_equal": signals_ok},
        "modele": {
            "ok": model_ok, "params_ok": params_ok, "params": init_metrics["params"],
            "expected_params": EXPECTED_PARAMS, "init_sha_equal": init_ok,
            "keys_equal": keys_equal, "tensors_bitwise_equal": bitwise_equal,
            "model_sha256": staged_model_sha,
            "model_sha256_reference": ref["model_sha256"],
        },
        "evaluation": {
            "ok": eval_ok, "exact": eval_exact,
            "max_abs_diff": max(eval_diffs.values()),
            "diffs": eval_diffs, "int_fields_equal": eval_int_equal,
            "staged": staged_eval, "reference": ref["eval"],
        },
        "gardes": {
            "ok": guard_ok, "disk_guard_ok": disk_guard_ok,
            "guard_bytes": GUARD_BYTES,
            "oom_observed_bytes": OOM_OBSERVED_BYTES,
            "guard_margin_bytes": GUARD_MARGIN_BYTES,
            "ceiling_bytes": CEILING_BYTES,
            "disk_reserve_bytes": DISK_RESERVE_BYTES,
        },
    }
    (mesures_dir / "invariance.json").write_text(
        json.dumps(invariance, ensure_ascii=False, indent=2), encoding="utf-8")

    # Mesures avant / apres et par etape.
    stages_out = []
    for r in rows:
        outputs = r.get("outputs", [])
        out_bytes = sum(int(o.get("bytes", 0)) for o in outputs)
        stages_out.append({
            "index": r.get("index"),
            "stage_id": r["stage_id"],
            "label": r.get("label", ""),
            "status": r.get("status"),
            "wall_s": r.get("wall_s"),
            "compute_s": r.get("compute_s"),
            "peak_rss_bytes": r.get("child_peak_rss"),
            "peak_rss_mb": (r.get("child_peak_rss") or 0) / 1e6,
            "vmhwm_bytes": r.get("vmhwm"),
            "input_bytes": r.get("input_bytes"),
            "output_bytes": out_bytes,
            "freed_bytes": r.get("freed_bytes", 0),
            "disk_free_before": r.get("disk_free_before"),
            "disk_free_after": r.get("disk_free_after"),
            "guard_bytes": r.get("guard_bytes", GUARD_BYTES),
            "metrics": r.get("metrics", {}),
        })
    max_row = max(stages_out, key=lambda x: x["peak_rss_bytes"] or 0) if stages_out else None
    staged_peak = max_row["peak_rss_bytes"] if max_row else 0
    normal_peak = int(ref["peak_rss_bytes"])
    normal_wall = float(ref["wall_total_s"])
    staged_wall = float(summary.get("wall_total_s", sum(s["wall_s"] or 0 for s in stages_out)))
    sum_stage_wall = sum(float(s["wall_s"] or 0) for s in stages_out)
    comparaison = {
        "peak_rss_avant_bytes": normal_peak,
        "peak_rss_avant_mb": normal_peak / 1e6,
        "peak_rss_apres_bytes": int(staged_peak),
        "peak_rss_apres_mb": staged_peak / 1e6,
        "peak_rss_apres_etape": max_row["stage_id"] if max_row else None,
        "peak_rss_delta_bytes": int(staged_peak) - normal_peak,
        "peak_rss_ratio_apres_sur_avant": (staged_peak / normal_peak) if normal_peak else None,
        "temps_avant_s": normal_wall,
        "temps_apres_s": staged_wall,
        "temps_somme_etapes_s": sum_stage_wall,
        "temps_delta_s": staged_wall - normal_wall,
        "temps_ratio_apres_sur_avant": staged_wall / normal_wall if normal_wall else None,
        "guard_bytes": GUARD_BYTES,
        "oom_observed_bytes": OOM_OBSERVED_BYTES,
        "guard_margin_bytes": GUARD_MARGIN_BYTES,
        "ceiling_bytes": CEILING_BYTES,
        "disk_reserve_bytes": DISK_RESERVE_BYTES,
    }
    mesures = {
        "normal": {
            "wall_total_s": normal_wall,
            "peak_rss_bytes": normal_peak,
            "peak_rss_mb": normal_peak / 1e6,
            "component_times_s": ref.get("component_times_s", {}),
            "eval": ref.get("eval"),
            "params": ref.get("params"),
        },
        "staged": {
            "wall_total_s": staged_wall,
            "sum_stage_wall_s": sum_stage_wall,
            "max_stage_peak_rss_bytes": int(staged_peak),
            "max_stage_peak_rss_mb": staged_peak / 1e6,
            "max_stage_id": max_row["stage_id"] if max_row else None,
            "stages_ok": summary.get("stages_ok"),
            "stages_total": summary.get("stages_total"),
            "stages_resumed": summary.get("stages_resumed"),
            "run_dir_bytes": ckpt.dir_bytes(str(run_dir)),
            "guard_bytes": GUARD_BYTES,
            "disk_reserve_bytes": DISK_RESERVE_BYTES,
            "stages": stages_out,
        },
        "comparaison": comparaison,
        "invariance_ok": invariance_ok,
    }
    (mesures_dir / "mesures.json").write_text(
        json.dumps(mesures, ensure_ascii=False, indent=2), encoding="utf-8")
    with (mesures_dir / "etapes.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = ["index", "stage_id", "label", "status", "wall_s", "compute_s",
                  "peak_rss_bytes", "peak_rss_mb", "input_bytes", "output_bytes",
                  "freed_bytes", "disk_free_before", "disk_free_after"]
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for s in stages_out:
            w.writerow(s)
    if (run_dir / "trace.jsonl").exists():
        shutil.copyfile(run_dir / "trace.jsonl", mesures_dir / "trace.jsonl")
    print(json.dumps({
        "invariance_ok": invariance_ok,
        "all_stages_ok": all_ok,
        "normalisation_ok": norm_ok, "bpe_ok": bpe_ok,
        "signaux_ok": signals_ok, "modele_ok": model_ok,
        "params": init_metrics["params"], "eval_ok": eval_ok,
        "eval_max_abs_diff": max(eval_diffs.values()),
        "model_sha256": staged_model_sha,
        "gardes_ok": guard_ok and disk_guard_ok,
        "peak_rss_avant_mb": comparaison["peak_rss_avant_mb"],
        "peak_rss_apres_mb": comparaison["peak_rss_apres_mb"],
        "peak_rss_apres_etape": comparaison["peak_rss_apres_etape"],
        "temps_avant_s": comparaison["temps_avant_s"],
        "temps_apres_s": comparaison["temps_apres_s"],
    }, ensure_ascii=False, indent=2))
    return 0 if invariance_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
