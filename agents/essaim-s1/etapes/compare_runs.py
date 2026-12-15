#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare l'execution normale et l'execution par etapes/paquets S1, et
produit les mesures publiees (mesures/mesures.json, mesures/etapes.csv).

Usage : .venv/bin/python compare_runs.py [--run-root runs]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

OUT_DIR = os.path.join(ROOT, "mesures")
FILES_CORPUS = [
    "s1_long/train.txt", "s1_long/val.txt", "s1_long/test.txt",
    "s1_short/train.txt", "s1_short/val.txt", "s1_short/test.txt",
    "s1_corpus_stats.csv", "s1_corpus_stats.json",
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_trace(path: str) -> list[dict]:
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def compare_states(base_path: str, staged_path: str) -> dict:
    import torch

    a = torch.load(base_path, map_location="cpu", weights_only=False)
    b = torch.load(staged_path, map_location="cpu", weights_only=False)
    out = {
        "model_tensors": 0, "model_equal": True, "max_abs_diff": 0.0,
        "opt_equal": True, "sched_equal": a.get("sched") == b.get("sched"),
        "rng_equal": a.get("rng") == b.get("rng"),
        "step_equal": a.get("step") == b.get("step"),
        "step": [a.get("step"), b.get("step")],
    }
    for k in a["model"]:
        out["model_tensors"] += 1
        ta, tb = a["model"][k], b["model"][k]
        if ta.shape != tb.shape or ta.dtype != tb.dtype:
            out["model_equal"] = False
            continue
        if not torch.equal(ta, tb):
            out["model_equal"] = False
            diff = (ta.float() - tb.float()).abs().max().item()
            out["max_abs_diff"] = max(out["max_abs_diff"], float(diff))
    for k in a["opt"]["state"]:
        for kk in a["opt"]["state"][k]:
            x, y = a["opt"]["state"][k][kk], b["opt"]["state"][k][kk]
            if torch.is_tensor(x):
                if not torch.equal(x, y):
                    out["opt_equal"] = False
            elif x != y:
                out["opt_equal"] = False
    if set(a["opt"]["state"]) != set(b["opt"]["state"]):
        out["opt_equal"] = False
    return out


def compare_model_weights(a_path: str, b_path: str) -> dict:
    import torch

    a = torch.load(a_path, map_location="cpu", weights_only=False)
    b = torch.load(b_path, map_location="cpu", weights_only=False)
    equal = True
    max_diff = 0.0
    n = 0
    for k in a["model"]:
        n += 1
        if not torch.equal(a["model"][k], b["model"][k]):
            equal = False
            max_diff = max(max_diff, float(
                (a["model"][k].float() - b["model"][k].float()).abs().max()))
    return {"tensors": n, "equal": equal, "max_abs_diff": max_diff,
            "step": [a.get("step"), b.get("step")]}


def tensor_digest(path: str) -> str:
    import torch

    st = torch.load(path, map_location="cpu", weights_only=False)
    h = hashlib.sha256()
    for k in sorted(st["model"]):
        t = st["model"][k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default=os.path.join(ROOT, "runs"))
    args = ap.parse_args()
    rr = os.path.abspath(args.run_root)
    os.makedirs(OUT_DIR, exist_ok=True)

    baseline_dir = os.path.join(rr, "baseline")
    corpus_dir = os.path.join(rr, "corpus")
    train_dir = os.path.join(rr, "train")
    b_corpus = read_json(os.path.join(baseline_dir, "baseline_corpus_metrics.json"))
    b_train = read_json(os.path.join(baseline_dir, "baseline_metrics.json"))
    s_corpus_sum = read_json(os.path.join(corpus_dir, "summary.json"))
    s_corpus_trace = read_trace(os.path.join(corpus_dir, "trace.jsonl"))
    s_train_sum = read_json(os.path.join(train_dir, "summary.json"))
    s_train_trace = read_trace(os.path.join(train_dir, "trace.jsonl"))
    d_train = {r["stage_id"]: r for r in s_train_trace}
    d_corpus = {r["stage_id"]: r for r in s_corpus_trace}

    # ---------------- invariance ----------------
    b_corpus_files = os.path.join(baseline_dir, "corpus")
    staged_corpus_files = os.path.join(corpus_dir, "ckpt", "merge_corpus")
    corpus_cmp = {}
    for rel in FILES_CORPUS:
        a = os.path.join(b_corpus_files, rel)
        b = os.path.join(staged_corpus_files, rel)
        ha, hb = sha256_file(a), sha256_file(b)
        corpus_cmp[rel] = {"baseline_sha256": ha, "etapes_sha256": hb,
                           "identique": ha == hb}
    corpus_equal = all(v["identique"] for v in corpus_cmp.values())

    token_cmp = {}
    for split in ("train", "val", "test"):
        base_tok = b_train["token_hashes"][split]
        enc = d_train[f"encode_{split}"]["metrics"]
        token_cmp[split] = {
            "baseline_tokens": base_tok["tokens"], "etapes_tokens": enc["tokens"],
            "baseline_sha256": base_tok["sha256_bytes"],
            "etapes_sha256": enc["output_sha256"],
            "identique": (base_tok["tokens"] == enc["tokens"]
                          and base_tok["sha256_bytes"] == enc["output_sha256"]),
        }
    tokens_equal = all(v["identique"] for v in token_cmp.values())

    eval_cmp = {}
    eval_fields = ("bpc", "top1", "top5", "exact4_rate", "tokens",
                   "loss_sum", "loss_sum_hex")
    for split in ("val", "test"):
        base = b_train[split]
        st = d_train[f"eval_{split}"]["metrics"]
        fields = {k: {"baseline": base.get(k), "etapes": st.get(k),
                      "identique": base.get(k) == st.get(k)}
                  for k in eval_fields}
        eval_cmp[split] = {
            "champs": fields,
            "identique": all(v["identique"] for v in fields.values()),
        }
    evals_equal = all(v["identique"] for v in eval_cmp.values())

    def rpath(rel: str) -> str:
        return rel if os.path.isabs(rel) else os.path.join(train_dir, rel)

    last_train = max((r for r in s_train_trace if r["stage_id"].startswith("train_")),
                     key=lambda r: r["stage_id"])
    staged_state_path = rpath(last_train["outputs"][0]["path"])
    state_cmp = compare_states(
        os.path.join(baseline_dir, "final_state.pt"), staged_state_path)
    exp_row = d_train["export_model"]
    export_cmp = compare_model_weights(
        os.path.join(baseline_dir, "model.pt"), rpath(exp_row["outputs"][0]["path"]))

    b_grid = read_json(os.path.join(baseline_dir, "baseline_grid_b.json"))
    s_grid = read_json(rpath(d_train["grid_b"]["outputs"][0]["path"]))
    grid_equal = b_grid == s_grid
    b_four = read_json(os.path.join(baseline_dir, "baseline_fourgram.json"))
    s_four = read_json(rpath(d_train["fourgram"]["outputs"][0]["path"]))
    four_equal = b_four == s_four
    four_summary_equal = (
        {k: v for k, v in b_four.items() if k != "details"}
        == {k: d_train["fourgram"]["metrics"][k] for k in ("echantillons",
                                                            "avec_au_moins_une_suite4",
                                                            "avec_4_exacts_au_debut")})
    loss_last100_equal = (
        b_train["final_train_loss"]
        == round(last_train["metrics"]["loss_last100_mean"], 4)
    )
    gen_equal = (b_train["generated_word_in_vocab"] == d_train["grid_b"]["metrics"]["generated_word_in_vocab"]
                 and b_train["generated_words"] == d_train["grid_b"]["metrics"]["generated_words"]
                 and b_train["grid_b"]["corrects"] == d_train["grid_b"]["metrics"]["corrects"])

    base_digest = tensor_digest(os.path.join(baseline_dir, "final_state.pt"))
    staged_digest = tensor_digest(staged_state_path)
    invariance = {
        "corpus": {"identique": corpus_equal, "fichiers": corpus_cmp},
        "tokenisation": {"identique": tokens_equal, "splits": token_cmp},
        "evaluations": {"identique": evals_equal, "splits": eval_cmp},
        "etat_final_modele": state_cmp,
        "modele_exporte": export_cmp,
        "grille_b": {"identique": grid_equal},
        "fourgram": {"identique": four_equal, "resume_identique": four_summary_equal},
        "loss_last100": {"baseline": b_train["final_train_loss"],
                         "etapes": round(last_train["metrics"]["loss_last100_mean"], 4),
                         "identique": loss_last100_equal},
        "mots_generes": {"identique": gen_equal},
        "hash_poids": {"baseline": base_digest, "etapes": staged_digest,
                       "identique": base_digest == staged_digest},
        "exacte_au_bit": bool(corpus_equal and tokens_equal and evals_equal
                              and state_cmp["model_equal"] and state_cmp["opt_equal"]
                              and state_cmp["sched_equal"] and state_cmp["rng_equal"]
                              and export_cmp["equal"] and grid_equal and four_equal
                              and loss_last100_equal and gen_equal
                              and base_digest == staged_digest),
        "max_abs_diff_modele": state_cmp["max_abs_diff"],
    }

    # ---------------- mesures avant / apres ----------------
    def trace_row(r: dict) -> dict:
        out_bytes = sum(o.get("bytes", 0) for o in r.get("outputs", []))
        metrics = r.get("metrics") or {}
        return {
            "plan": r.get("plan", ""),
            "stage_id": r["stage_id"],
            "label": r.get("label", ""),
            "status": r["status"],
            "wall_s": r.get("wall_s"),
            "worker_compute_s": r.get("compute_s"),
            "loop_compute_s": metrics.get("compute_s"),
            "child_peak_rss_bytes": r.get("child_peak_rss"),
            "worker_vmhwm_bytes": r.get("vmhwm"),
            "alloc_bytes": r.get("alloc_bytes"),
            "input_bytes": r.get("input_bytes"),
            "output_bytes": out_bytes,
            "freed_bytes": r.get("freed_bytes"),
            "resumed": bool(r.get("resumed")),
        }

    stages_table = []
    for r in s_corpus_trace:
        x = trace_row(r)
        x["plan"] = "corpus"
        x["output_bytes"] = sum(o.get("bytes", 0) for o in r.get("outputs", []))
        stages_table.append(x)
    for r in s_train_trace:
        x = trace_row(r)
        x["plan"] = "train"
        stages_table.append(x)

    with open(os.path.join(OUT_DIR, "etapes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stages_table[0].keys()))
        w.writeheader()
        w.writerows(stages_table)

    # Avant : execution directe (corpus puis train), deux processus normaux.
    b_corpus_peak = max(b_corpus["process_peak"]["vmhwm_bytes"],
                        b_corpus["process_peak"]["ru_maxrss_bytes"])
    b_train_peak = max(b_train["process_peak"]["vmhwm_bytes"],
                       b_train["process_peak"]["ru_maxrss_bytes"])
    b_peak = max(b_corpus_peak, b_train_peak)
    b_corpus_wall = b_corpus["wall_total_s"]
    b_train_wall = b_train["wall_total_s"]
    b_total_wall = b_corpus_wall + b_train_wall
    b_training_phase = next(p for p in b_train["phases"] if p["phase"] == "entrainement")
    b_train_compute_s = b_training_phase["wall_s"]

    # Apres : etapes/paquets (processus separes), corpus puis train.
    s_peaks = [r.get("child_peak_rss") or 0 for r in s_corpus_trace + s_train_trace]
    s_peak = max(s_peaks)
    s_corpus_wall = s_corpus_sum["wall_total_s"]
    s_train_wall = s_train_sum["wall_total_s"]
    s_total_wall = s_corpus_wall + s_train_wall
    train_stages = [r for r in s_train_trace if r["stage_id"].startswith("train_")]
    s_train_compute_s = sum(r["metrics"]["compute_s"] for r in train_stages)
    s_train_wall_stage_sum = sum(r["wall_s"] for r in train_stages)
    steps = b_train["steps_done"]

    # Paquets : details d'encodage/evaluation.
    packet_info = {
        "encode_train": {k: d_train["encode_train"]["metrics"].get(k) for k in (
            "lines", "tokens", "packets", "max_packet_units", "min_packet_units",
            "part_files_written", "disk_output_bytes", "disk_bytes_per_unit",
            "bytes_per_unit_declared", "vmhwm", "oom_retries", "pending_final")},
        "encode_val": {k: d_train["encode_val"]["metrics"].get(k) for k in (
            "lines", "tokens", "packets", "max_packet_units", "part_files_written",
            "disk_output_bytes", "disk_bytes_per_unit", "vmhwm")},
        "encode_test": {k: d_train["encode_test"]["metrics"].get(k) for k in (
            "lines", "tokens", "packets", "max_packet_units", "part_files_written",
            "disk_output_bytes", "disk_bytes_per_unit", "vmhwm")},
        "eval_val": d_train["eval_val"]["metrics"]["packets_info"],
        "eval_test": d_train["eval_test"]["metrics"]["packets_info"],
    }

    avant_apres = {
        "avant_direct": {
            "processus": 2,
            "pic_memoire_octets": b_peak,
            "pic_memoire_mo": round(b_peak / 1e6, 2),
            "pic_corpus_octets": b_corpus_peak,
            "pic_train_octets": b_train_peak,
            "temps_total_s": b_total_wall,
            "temps_corpus_s": b_corpus_wall,
            "temps_train_s": b_train_wall,
            "temps_chauffe_train_s": b_train_compute_s,
            "temps_par_pas_moyen_s": round(b_train_compute_s / steps, 5),
            "phases_train": b_train["phases"],
            "phase_corpus": b_corpus["phases"],
        },
        "apres_etapes_paquets": {
            "processus": len(s_corpus_trace) + len(s_train_trace),
            "etapes_corpus": len(s_corpus_trace),
            "etapes_train": len(s_train_trace),
            "pic_memoire_octets": s_peak,
            "pic_memoire_mo": round(s_peak / 1e6, 2),
            "pic_corpus_octets": max(r.get("child_peak_rss") or 0 for r in s_corpus_trace),
            "pic_train_octets": max(r.get("child_peak_rss") or 0 for r in s_train_trace),
            "temps_total_s": s_total_wall,
            "temps_corpus_s": s_corpus_wall,
            "temps_train_s": s_train_wall,
            "temps_calcul_train_s": s_train_compute_s,
            "temps_par_pas_moyen_s": round(s_train_compute_s / steps, 5),
            "temps_par_bloc_wall_moyen_s": round(s_train_wall_stage_sum / len(train_stages), 4),
            "blocs_train": len(train_stages),
            "pas_par_bloc": b_train["steps_done"] // len(train_stages),
            "surcout_wall_s": round(s_total_wall - b_total_wall, 2),
        },
        "gain_pic_memoire_octets": b_peak - s_peak,
        "gain_pic_memoire_pourcent": round(100.0 * (b_peak - s_peak) / b_peak, 2),
        "paquets": packet_info,
        "table_etapes": stages_table,
    }

    mesures = {
        "invariance": invariance,
        "avant_apres": avant_apres,
        "reference_execution": {
            "params": b_train["params"],
            "steps": b_train["steps_done"],
            "val": b_train["val"],
            "test": b_train["test"],
            "final_train_loss": b_train["final_train_loss"],
            "grid_b_corrects": b_train["grid_b"]["corrects"],
            "grid_b_echantillons": b_train["grid_b"]["echantillons"],
            "generated_word_in_vocab": b_train["generated_word_in_vocab"],
        },
    }
    for name in ("corrections.json", "resume.json", "seq_probe.json"):
        p = os.path.join(OUT_DIR, name)
        if os.path.exists(p):
            mesures[name[:-5]] = read_json(p)

    # Comparaison avec les mesures d'origine de la brique S1 (si presentes).
    orig = os.path.abspath(os.path.join(ROOT, "..", "..", "..",
                                        "results", "s1_run_s1_long_s1234.json"))
    if os.path.exists(orig):
        o = read_json(orig)
        mesures["reference_originale_s1"] = {
            "chemin": "results/s1_run_s1_long_s1234.json",
            "bpc_val": o["val"]["bpc"], "bpc_test": o["test"]["bpc"],
            "top1_test": o["test"]["top1"], "top5_test": o["test"]["top5"],
            "grid_b_corrects": o["grid_b"]["corrects"],
            "reproduit_exactement": (
                o["val"]["bpc"] == b_train["val"]["bpc"]
                and o["test"]["bpc"] == b_train["test"]["bpc"]
                and o["test"]["top1"] == b_train["test"]["top1"]
                and o["grid_b"]["corrects"] == b_train["grid_b"]["corrects"]
            ),
        }

    with open(os.path.join(OUT_DIR, "mesures.json"), "w", encoding="utf-8") as f:
        json.dump(mesures, f, ensure_ascii=False, indent=1)

    # Copies des traces (petites) pour preuve.
    for src, dst in ((os.path.join(corpus_dir, "trace.jsonl"), "trace_corpus.jsonl"),
                     (os.path.join(train_dir, "trace.jsonl"), "trace_train.jsonl"),
                     (os.path.join(corpus_dir, "summary.json"), "summary_corpus.json"),
                     (os.path.join(train_dir, "summary.json"), "summary_train.json"),
                     (os.path.join(baseline_dir, "baseline_metrics.json"),
                      "baseline_metrics.json"),
                     (os.path.join(baseline_dir, "baseline_corpus_metrics.json"),
                      "baseline_corpus_metrics.json")):
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(OUT_DIR, dst))

    print(json.dumps({
        "invariance_exacte": invariance["exacte_au_bit"],
        "max_abs_diff_modele": invariance["max_abs_diff_modele"],
        "hash_poids_identiques": invariance["hash_poids"]["identique"],
        "corpus_identique": invariance["corpus"]["identique"],
        "tokens_identiques": invariance["tokenisation"]["identique"],
        "evals_identiques": invariance["evaluations"]["identique"],
        "grille_b_identique": invariance["grille_b"]["identique"],
        "fourgram_identique": invariance["fourgram"]["identique"],
        "avant_pic_MB": avant_apres["avant_direct"]["pic_memoire_mo"],
        "apres_pic_MB": avant_apres["apres_etapes_paquets"]["pic_memoire_mo"],
        "avant_wall_s": round(avant_apres["avant_direct"]["temps_total_s"], 1),
        "apres_wall_s": round(avant_apres["apres_etapes_paquets"]["temps_total_s"], 1),
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
