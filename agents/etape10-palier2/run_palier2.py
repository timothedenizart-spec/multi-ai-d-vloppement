"""Palier 2 par 2 (etape 10.2) : une seule commande, reprise sur disque.

Commande de production (bloquante) :
  python run_palier2.py --run-dir runs/palier2 \
      --palier1-dir <dossier poids palier 1> --tok-pt <e10_tok.pt> \
      [--test-ext <test_ext_v6.csv>] [--pairs ...] [--seeds 0,1,2]

Essai a blanc (2 pas geles + 2 pas conjoints sur socle+r1, cablage des 4
autres paires sur 2 pas) :
  python run_palier2.py --dry-run --run-dir runs/palier2_dryrun
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import sys
import time

AGENT_ROOT = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(AGENT_ROOT, "vendor")
for _p in (AGENT_ROOT, VENDOR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from palier2 import ASSETS  # noqa: E402
from palier2 import ckpt  # noqa: E402
from palier2 import engine  # noqa: E402
from palier2.measure import (DISK_RESERVE_BYTES, GUARD_BYTES,  # noqa: E402
                             disk_free_bytes, free_mem_bytes, peak_rss_bytes,
                             total_mem_bytes)

DEFAULT_PAIRS = "socle+r1,socle+r2,socle+reseau,socle+memoire,socle+regles"
ALL_PARTS = ("r1", "r2", "reseau", "memoire", "regles")


def _slug(pair: str) -> str:
    return pair.replace("+", "_")


def common_cfg_args(a, accum=None) -> dict:
    return {
        "assets_dir": os.path.abspath(a.assets_dir),
        "reseau_layers": int(a.reseau_layers),
        "reseau_width": int(a.reseau_width),
        "reseau_links": int(a.reseau_links),
        "micro_batch": int(a.micro_batch),
        "accum": int(a.accum if accum is None else accum),
        "seq_len": int(a.seq_len),
        "lr_link": float(a.lr_link),
        "lr_part_ratio": float(a.lr_part_ratio),
        "r2_sgd_lr": float(a.r2_sgd_lr),
        "ema_decay": float(a.ema_decay),
        "replay_every": 5,
        "kd_weight": float(a.kd_weight),
        "temperature": float(a.temperature),
        "aux_weight": float(a.aux_weight),
        "threads": int(a.threads),
        "accelerateur": bool(getattr(a, "accelerateur", False)),
    }


def build_plan(run_dir: str, cfg: dict, pairs: list[str], seeds: list[int],
               frozen_steps: int, joint_steps: int, checkpoint_every: int,
               tok_pt: str, test_ext: str | None, palier1_dir: str,
               allow_init_missing: bool, include_controls: bool = True,
               only_pair_tuple: tuple[str, int] | None = None) -> dict:
    run_dir = os.path.abspath(run_dir)
    stages = []
    if only_pair_tuple is not None:
        pairs = [only_pair_tuple[0]]
        seeds = [only_pair_tuple[1]]
        include_controls = False
    for pair in pairs:
        slug = _slug(pair)
        for seed in seeds:
            base_id = f"{slug}_s{seed}"
            init_id = f"{base_id}_init"
            frozen_id = f"{base_id}_frozen"
            joint_id = f"{base_id}_joint"
            eval_id = f"{base_id}_eval"
            base_args = {**cfg, "pair": pair, "seed": int(seed),
                         "palier1_dir": palier1_dir,
                         "allow_init_missing": bool(allow_init_missing)}
            stages.append({
                "id": init_id,
                "label": f"{pair} seed {seed} init + porte 0",
                "module": "palier2.stages", "func": "init_pair",
                "inputs": {}, "outputs": ["state.pt"],
                "free_inputs": False, "args": base_args,
            })
            stages.append({
                "id": frozen_id,
                "label": f"{pair} seed {seed} gele {frozen_steps} pas",
                "module": "palier2.stages", "func": "train_phase",
                "inputs": {"state": f"ckpt/{init_id}/state.pt"},
                "outputs": ["state.pt", "steps.jsonl"],
                "free_inputs": False,
                "args": {"phase": "frozen", "n_steps": int(frozen_steps),
                         "checkpoint_every": int(checkpoint_every),
                         "tok_pt": tok_pt, "threads": int(cfg["threads"])},
            })
            stages.append({
                "id": joint_id,
                "label": f"{pair} seed {seed} conjoint {joint_steps} pas",
                "module": "palier2.stages", "func": "train_phase",
                "inputs": {"state": f"ckpt/{frozen_id}/state.pt"},
                "outputs": ["state.pt", "steps.jsonl"],
                "free_inputs": False,
                "args": {"phase": "joint", "n_steps": int(joint_steps),
                         "checkpoint_every": int(checkpoint_every),
                         "tok_pt": tok_pt, "threads": int(cfg["threads"])},
            })
            stages.append({
                "id": eval_id,
                "label": f"{pair} seed {seed} evaluation + export",
                "module": "palier2.stages", "func": "eval_pair",
                "inputs": {"state": f"ckpt/{joint_id}/state.pt"},
                "outputs": ["eval.json", "model.pt", "model_meta.json"],
                "free_inputs": False,
                "args": {"tok_pt": tok_pt, "test_ext": test_ext,
                         "threads": int(cfg["threads"])},
            })
    # Controles : d'abord le controle a budget egal (socle seul, 1000 pas : memes
    # graines, meme flux, meme perte CE+KD, lr socle 3e-4 que la phase conjointe),
    # puis le controle statique (poids palier 1). Les evaluations n'influencent
    # jamais l'entrainement.
    if include_controls:
        for seed in seeds:
            btrain = f"ctrl_budget_s{seed}_train"
            beval = f"ctrl_budget_s{seed}_eval"
            stages.append({
                "id": btrain,
                "label": f"controle a budget egal socle seul seed {seed} (1000 pas)",
                "module": "palier2.stages", "func": "train_control_budget",
                "inputs": {}, "outputs": ["state.pt", "steps.jsonl"],
                "free_inputs": False,
                "args": {**cfg, "seed": int(seed), "palier1_dir": palier1_dir,
                         "allow_init_missing": bool(allow_init_missing),
                         "tok_pt": tok_pt, "n_steps": int(frozen_steps) + int(joint_steps),
                         "checkpoint_every": int(checkpoint_every),
                         "threads": int(cfg["threads"])},
            })
            stages.append({
                "id": beval,
                "label": f"evaluation controle a budget egal seed {seed}",
                "module": "palier2.stages", "func": "eval_control_budget",
                "inputs": {"state": f"ckpt/{btrain}/state.pt"},
                "outputs": ["eval.json"],
                "free_inputs": False,
                "args": {"tok_pt": tok_pt, "test_ext": test_ext,
                         "threads": int(cfg["threads"])},
            })
    for seed in seeds:
        if not include_controls:
            break
        sid = f"ctrl_s{seed}_eval"
        stages.append({
            "id": sid,
            "label": f"controle socle seul seed {seed}",
            "module": "palier2.stages", "func": "eval_control",
            "inputs": {},
            "outputs": ["eval.json"],
            "free_inputs": False,
            "args": {**cfg, "pair": "ctrl", "seed": int(seed),
                     "palier1_dir": palier1_dir,
                     "allow_init_missing": bool(allow_init_missing),
                     "tok_pt": tok_pt, "test_ext": test_ext},
        })
    return {
        "name": "etape10-palier2-2-par-2",
        "run_dir": run_dir,
        "guard_bytes": min(int(GUARD_BYTES), 5_800_000_000),
        "disk_reserve_bytes": int(DISK_RESERVE_BYTES),
        "stages": stages,
        "meta": {"pairs": pairs, "seeds": seeds,
                 "frozen_steps": int(frozen_steps), "joint_steps": int(joint_steps),
                 "accelerateur": bool(cfg.get("accelerateur", False)),
                 "tok_pt": tok_pt, "test_ext": test_ext,
                 "palier1_dir": palier1_dir},
    }


def _create_fake_palier1(palier1_dir: str, seed: int, cfg: dict, pairs: list[str]) -> dict:
    """Poids palier 1 factices deterministes pour l'essai a blanc uniquement."""
    from palier2.model import build_pair
    os.makedirs(palier1_dir, exist_ok=True)
    manifest = {}
    ctrl = build_pair("ctrl", seed, cfg)
    socle_path = os.path.join(palier1_dir, f"socle_s{seed}.pt")
    ckpt.save_torch(socle_path, ctrl.socle.state_dict(), estimate_bytes=20_000_000)
    manifest[f"socle_s{seed}"] = f"socle_s{seed}.pt"
    for pair in pairs:
        part = pair.split("+", 1)[1]
        model = build_pair(pair, seed, cfg)
        p = os.path.join(palier1_dir, f"{part}_s{seed}.pt")
        ckpt.save_torch(p, model.state_dict(), estimate_bytes=20_000_000)
        manifest[f"{part}_s{seed}"] = f"{part}_s{seed}.pt"
    ckpt.save_json(os.path.join(palier1_dir, "manifest.json"), manifest)
    return manifest


def _read_steps_jsonl(path: str) -> list[dict]:
    rows = []
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def run_dry_run(a) -> int:
    t_all = time.time()
    t_imp = time.time()
    import torch
    import palier2.model as model_mod
    import palier2.stages as stages_mod
    import palier2.data as data_mod
    from pulse.tokenizer import TokenizedCorpus
    torch_import_s = time.time() - t_imp

    torch.set_num_threads(1)
    dry_dir = os.path.abspath(a.run_dir)
    if a.force and os.path.exists(dry_dir):
        shutil.rmtree(dry_dir)
    os.makedirs(dry_dir, exist_ok=True)
    tiny_dir = os.path.join(dry_dir, "data")
    tok_path = os.path.join(tiny_dir, "e10_tok_tiny.pt")
    os.makedirs(tiny_dir, exist_ok=True)
    t0 = time.time()
    tiny_info = data_mod.build_tiny_tokenized_from_assets(
        tok_path, os.path.abspath(a.assets_dir), n_train_rows=30, n_val_rows=8)
    tiny_build_s = time.time() - t0
    data = TokenizedCorpus.load(tok_path)

    cfg_main = common_cfg_args(a, accum=2)
    cfg_other = common_cfg_args(a, accum=1)
    pairs_all = [p.strip() for p in a.pairs.split(",") if p.strip()]
    fake_dir = os.path.join(dry_dir, "palier1_fake")
    _create_fake_palier1(fake_dir, 0, cfg_other, pairs_all)

    # 1) Essai a blanc principal (socle+r1) : 2 pas geles + 2 pas conjoints
    main_pair = a.dry_run_pair
    main_seed = 0
    plan_dir = os.path.join(dry_dir, "staged_main")
    plan = build_plan(plan_dir, cfg_main, [main_pair], [main_seed],
                      a.dry_run_frozen, a.dry_run_joint, checkpoint_every=1,
                      tok_pt=tok_path, test_ext=None, palier1_dir=fake_dir,
                      allow_init_missing=False, include_controls=False)
    t_staged = time.time()
    summary = engine.run_plan(plan, resume=True, force=False, quiet=False)
    staged_wall = time.time() - t_staged
    trace_path = os.path.join(plan_dir, "trace.jsonl")
    trace_rows = engine._load_trace(trace_path)
    # reprise : relancer le meme plan -> tout doit etre saute
    digest_before = ckpt.sha256_file(os.path.join(
        plan_dir, "ckpt", f"{_slug(main_pair)}_s{main_seed}_joint", "state.pt"))
    summary_resume = engine.run_plan(plan, resume=True, force=False, quiet=True)
    digest_after = ckpt.sha256_file(os.path.join(
        plan_dir, "ckpt", f"{_slug(main_pair)}_s{main_seed}_joint", "state.pt"))

    # 2) Moteur direct : meme init, memes 4 pas, dans un seul processus
    direct_args = {**cfg_main, "pair": main_pair, "seed": main_seed,
                   "palier1_dir": fake_dir, "allow_init_missing": False,
                   "threads": 1}
    t_direct = time.time()
    d_state = stages_mod.init_pair_state(direct_args)
    d_state_f, rows_f = stages_mod.run_phase(d_state, data, "frozen",
                                             a.dry_run_frozen, out_dir=None,
                                             checkpoint_every=0)
    d_state_j, rows_j = stages_mod.run_phase(d_state_f, data, "joint",
                                             a.dry_run_joint, out_dir=None,
                                             checkpoint_every=0)
    direct_wall = time.time() - t_direct
    direct_state = os.path.join(dry_dir, "direct_state.pt")
    ckpt.save_torch(direct_state, d_state_j, estimate_bytes=40_000_000)
    direct_rows = rows_f + rows_j

    # 3) Comparaison etat final et pertes
    staged_state = ckpt.load_torch(os.path.join(
        plan_dir, "ckpt", f"{_slug(main_pair)}_s{main_seed}_joint", "state.pt"))
    max_diff = 0.0
    n_tensors = 0
    for k in sorted(staged_state["model"]):
        t_a = staged_state["model"][k].float()
        t_b = d_state_j["model"][k].float()
        if t_a.shape != t_b.shape:
            raise RuntimeError(f"shape mismatch {k}")
        d = float((t_a - t_b).abs().max().item()) if t_a.numel() else 0.0
        max_diff = max(max_diff, d)
        n_tensors += 1
    ema_diff = 0.0
    if staged_state.get("ema") and d_state_j.get("ema"):
        for n in staged_state["ema"]["shadow"]:
            ta = staged_state["ema"]["shadow"][n].float()
            tb = d_state_j["ema"]["shadow"][n].float()
            ema_diff = max(ema_diff, float((ta - tb).abs().max().item()))
    staged_f = _read_steps_jsonl(os.path.join(
        plan_dir, "ckpt", f"{_slug(main_pair)}_s{main_seed}_frozen", "steps.jsonl"))
    staged_j = _read_steps_jsonl(os.path.join(
        plan_dir, "ckpt", f"{_slug(main_pair)}_s{main_seed}_joint", "steps.jsonl"))
    staged_rows = staged_f + staged_j
    loss_diffs = {}
    fields = ("ce", "kd", "aux", "loss", "grad_norm")
    for fld in fields:
        diffs = []
        for r1, r2 in zip(staged_rows, direct_rows):
            v1 = float(r1.get(fld, 0.0))
            v2 = float(r2.get(fld, 0.0))
            diffs.append(abs(v1 - v2))
        loss_diffs[fld] = max(diffs) if diffs else None
    st = {
        "pair": main_pair, "seed": main_seed,
        "steps_frozen": a.dry_run_frozen, "steps_joint": a.dry_run_joint,
        "n_tensors_compared": n_tensors,
        "weights_max_abs_diff": max_diff,
        "ema_max_abs_diff": ema_diff,
        "loss_max_abs_diff": loss_diffs,
        "tolerance": 1e-6,
        "weights_identical_tol": max_diff <= 1e-6,
        "losses_identical_tol": all((v is not None and v <= 1e-6)
                                    for v in loss_diffs.values()),
        "staged_rows": staged_rows,
        "direct_rows": direct_rows,
        "staged_state_sha256": digest_before,
        "direct_state_model_sha256": model_mod.state_dict_digest(d_state_j["model"]),
        "staged_state_model_sha256": model_mod.state_dict_digest(staged_state["model"]),
    }
    st["identical"] = bool(st["weights_identical_tol"] and st["losses_identical_tol"])
    st["resume"] = {
        "stages_total": summary_resume["stages_total"],
        "stages_resumed": summary_resume["stages_resumed"],
        "failed_stage": summary_resume["failed_stage"],
        "state_sha256_before": digest_before,
        "state_sha256_after": digest_after,
        "state_unchanged": digest_before == digest_after,
        "resume_ok": (summary_resume["stages_resumed"] == summary_resume["stages_total"]
                      and summary_resume["failed_stage"] is None
                      and digest_before == digest_after),
    }

    # 4) Controle = socle seul exactement (PairModel ctrl vs PULSE)
    ctrl_args = {**cfg_other, "pair": "ctrl", "seed": main_seed,
                 "palier1_dir": fake_dir, "allow_init_missing": False,
                 "tok_pt": tok_path, "test_ext": None, "threads": 1}
    ctrl_state_path = os.path.join(dry_dir, "ctrl_state.pt")
    ctrl_check = {}
    try:
        ctrl_model = model_mod.build_pair("ctrl", main_seed, cfg_other)
        payload = ckpt.load_torch(os.path.join(fake_dir, "socle_s0.pt"))
        payload = stages_mod._load_payload_sd(os.path.join(fake_dir, "socle_s0.pt"))
        ctrl_model.socle.load_state_dict(stages_mod._extract_socle_sd(payload), strict=True)
        ctrl_model.eval()
        probe = torch.randint(0, 1024, (2, 32), generator=torch.Generator().manual_seed(3))
        with torch.no_grad():
            l1 = ctrl_model(probe)["logits"]
            l2 = ctrl_model.socle(probe)["logits"]
        ctrl_check = {"max_abs_diff": float((l1 - l2).abs().max().item()),
                      "equals_pulse": bool(float((l1 - l2).abs().max().item()) <= 1e-7)}
        ctrl_res = stages_mod.eval_control({
            "args": ctrl_args,
            "inputs": {},
            "out_dir": os.path.join(dry_dir, "ctrl_eval"),
            "run_dir": dry_dir,
        })
        ctrl_check["eval_ok"] = True
        ctrl_check["val_full_bpc"] = ctrl_res["metrics"].get("val_full_bpc")
        ctrl_check["test_large_bpc"] = ctrl_res["metrics"].get("test_large_bpc")
        ctrl_check["test40_bpc"] = ctrl_res["metrics"].get("test40_bpc")
    except Exception as e:  # noqa: BLE001
        ctrl_check = {"error": f"{type(e).__name__}: {e}"}

    # 5) Cablage des 4 autres paires (2 pas chacune : 1 gele + 1 conjoint)
    wiring = {}
    for pair in pairs_all:
        if pair == main_pair:
            continue
        try:
            t_p = time.time()
            args_p = {**cfg_other, "pair": pair, "seed": main_seed,
                      "palier1_dir": fake_dir, "allow_init_missing": False,
                      "threads": 1}
            s0 = stages_mod.init_pair_state(args_p)
            s1, r_f = stages_mod.run_phase(s0, data, "frozen", 1, out_dir=None,
                                           checkpoint_every=0)
            pth = os.path.join(dry_dir, f"wiring_{_slug(pair)}_state.pt")
            ckpt.save_torch(pth, s1, estimate_bytes=40_000_000)
            s1b = ckpt.load_torch(pth)
            s2, r_j = stages_mod.run_phase(s1b, data, "joint", 1, out_dir=None,
                                           checkpoint_every=0)
            rows_p = r_f + r_j
            wiring[pair] = {
                "ok": all(math.isfinite(float(r["loss"])) for r in rows_p),
                "init_link_delta_logits_max": s0.get("init_link_delta_logits_max"),
                "params": s0.get("params"),
                "frozen_step_s": r_f[0].get("elapsed_s") if r_f else None,
                "joint_step_s": r_j[0].get("elapsed_s") if r_j else None,
                "frozen_loss": r_f[0].get("loss") if r_f else None,
                "joint_loss": r_j[0].get("loss") if r_j else None,
                "link_gate_norm_after": float(s2.get("gates", {}).get("link_gate_norm", 0.0)),
                "link_gate_initial": float(s0.get("gates", {}).get("link_gate_norm", 0.0)),
                "wall_s": time.time() - t_p,
            }
            if not wiring[pair]["ok"]:
                wiring[pair]["ok"] = False
        except Exception as e:  # noqa: BLE001
            import traceback
            wiring[pair] = {"ok": False, "error": f"{type(e).__name__}: {e}",
                            "traceback": traceback.format_exc()}
    # paires restantes si dry_run_pairs ne couvre pas tout
    for pair in pairs_all:
        wiring.setdefault(pair, {"ok": True, "skipped": "paire principale ou non testee"})

    # 6) Chiffrage : temps par micro-lot et extrapolation production
    def stage_rows_by_id():
        out = {}
        for r in trace_rows:
            out[r["stage_id"]] = r
        return out

    by_id = stage_rows_by_id()
    main_steps_frozen = _read_steps_jsonl(os.path.join(
        plan_dir, "ckpt", f"{_slug(main_pair)}_s{main_seed}_frozen", "steps.jsonl"))
    main_steps_joint = _read_steps_jsonl(os.path.join(
        plan_dir, "ckpt", f"{_slug(main_pair)}_s{main_seed}_joint", "steps.jsonl"))

    def per_step(times, n):
        if not times:
            return None
        diffs = []
        prev = 0.0
        for t in times[:n]:
            diffs.append(max(0.0, t - prev))
            prev = t
        return sum(diffs) / len(diffs) if diffs else None

    elapsed_f = [float(r["elapsed_s"]) for r in main_steps_frozen]
    elapsed_j = [float(r["elapsed_s"]) for r in main_steps_joint]
    # elapsed_s est cumule depuis le debut de la phase : on prend la pente
    f_step_s = elapsed_f[-1] / max(1, len(elapsed_f)) if elapsed_f else None
    j_step_s = (elapsed_j[-1] - elapsed_j[0]) / max(1, len(elapsed_j) - 1) if len(elapsed_j) > 1 else (elapsed_j[0] if elapsed_j else None)
    per_micro_f = f_step_s / max(1, cfg_main["accum"]) if f_step_s else None
    per_micro_j = j_step_s / max(1, cfg_main["accum"]) if j_step_s else None
    prod_accum = int(a.accum)
    prod_f = (per_micro_f or 0.0) * prod_accum
    prod_j = (per_micro_j or 0.0) * prod_accum
    pair_estimates = {}
    for pair in pairs_all:
        if pair == main_pair:
            tf, tj = prod_f, prod_j
            accum_used = cfg_main["accum"]
        else:
            w = wiring.get(pair, {})
            tf = (float(w.get("frozen_step_s") or 0.0)) * (prod_accum / max(1, cfg_other["accum"]))
            tj = (float(w.get("joint_step_s") or 0.0)) * (prod_accum / max(1, cfg_other["accum"]))
            accum_used = cfg_other["accum"]
        pair_seed_s = int(a.frozen_steps) * tf + int(a.joint_steps) * tj
        pair_estimates[pair] = {
            "frozen_step_s_dry": tf / (prod_accum / accum_used) if accum_used else None,
            "joint_step_s_dry": tj / (prod_accum / accum_used) if accum_used else None,
            "frozen_step_s_prod_est": tf, "joint_step_s_prod_est": tj,
            "accum_dry": accum_used, "accum_prod": prod_accum,
            "pair_seed_train_s_est": pair_seed_s,
            "pair_3seeds_train_s_est": pair_seed_s * len([s for s in a.seeds.split(",") if s.strip()]),
        }
    import_measure = None
    for sid, r in by_id.items():
        if sid.endswith("_init"):
            import_measure = r.get("wall_s")
            break
    eval_row = None
    for sid, r in by_id.items():
        if sid.endswith("_eval"):
            eval_row = r
    eval_assets = eval_row.get("metrics", {}) if eval_row else {}
    eval_seconds = eval_assets.get("eval_seconds")
    tokens_eval_dry = ((eval_assets.get("val_full_tokens") or 0)
                       + (eval_assets.get("test40_tokens") or 0)
                       + (eval_assets.get("test_large_tokens") or 0))
    throughput = (tokens_eval_dry / eval_seconds) if (eval_seconds and tokens_eval_dry) else None
    full_eval_tokens = 523_000 + 550 + 24_827 + 40_620
    eval_full_s = (full_eval_tokens / throughput) if throughput else None
    stages_prod = len(pairs_all) * len([s for s in a.seeds.split(",") if s.strip()]) * 4 + 3
    init_wall = import_measure
    # init_wall inclut import + creation modele ; on garde une borne haute
    overhead_prod = stages_prod * torch_import_s
    train_total = sum(v["pair_3seeds_train_s_est"] for v in pair_estimates.values())
    eval_total = 3 * (eval_full_s or 0.0) + len(pairs_all) * 3 * (eval_full_s or 0.0)
    total_est = train_total + eval_total + overhead_prod
    peaks = [r.get("child_peak_rss") or r.get("peak_rss") or 0 for r in trace_rows]
    max_peak = max(peaks) if peaks else None
    out = {
        "timestamp": time.time(),
        "dry_run": True,
        "environment": {
            "platform": platform.platform(), "python": sys.version.split()[0],
            "torch": torch.__version__, "cpu_count_logical": os.cpu_count(),
            "total_mem_bytes": total_mem_bytes(), "free_mem_bytes": free_mem_bytes(),
            "disk_free_bytes": disk_free_bytes(dry_dir),
            "threads": 1, "note": "PC partage avec 3 autres agents pendant la mesure",
            "torch_import_s": torch_import_s,
        },
        "tiny_data": tiny_info, "tiny_build_s": tiny_build_s,
        "config": {
            "pairs": pairs_all, "main_pair": main_pair,
            "dry_run_frozen": a.dry_run_frozen, "dry_run_joint": a.dry_run_joint,
            "micro_batch": int(a.micro_batch), "accum_main": 2, "accum_other": 1,
            "seq_len": int(a.seq_len), "reseau_layers": int(a.reseau_layers),
            "reseau_width": int(a.reseau_width), "reseau_links": int(a.reseau_links),
        },
        "staged": {
            "wall_s": staged_wall, "summary": summary,
            "trace": [{k: r.get(k) for k in ("stage_id", "status", "wall_s", "compute_s",
                                             "peak_rss", "child_peak_rss", "rss_end",
                                             "killed_by_guard", "resumed")}
                      for r in trace_rows],
            "max_child_peak_rss": max_peak,
            "wall_by_stage": {r["stage_id"]: r.get("wall_s") for r in trace_rows},
            "eval_metrics": eval_assets,
        },
        "resume": st["resume"],
        "equivalence": {k: v for k, v in st.items() if k not in ("staged_rows", "direct_rows")},
        "equivalence_rows": {"staged": st["staged_rows"], "direct": st["direct_rows"]},
        "control": ctrl_check,
        "wiring_other_pairs": wiring,
        "direct": {"wall_s": direct_wall, "peak_rss_bytes": peak_rss_bytes()},
        "extrapolation": {
            "frozen_step_s_dry_main": f_step_s, "joint_step_s_dry_main": j_step_s,
            "per_micro_s_frozen": per_micro_f, "per_micro_s_joint": per_micro_j,
            "prod_accum": prod_accum,
            "prod_frozen_step_s_est": prod_f, "prod_joint_step_s_est": prod_j,
            "pairs": pair_estimates,
            "train_total_s_est": train_total,
            "eval_seconds_dry": eval_seconds,
            "eval_tokens_dry": tokens_eval_dry,
            "eval_throughput_tokens_s": throughput,
            "full_eval_tokens_est": full_eval_tokens,
            "eval_full_s_est": eval_full_s,
            "eval_total_s_est": eval_total,
            "stages_prod_count": stages_prod,
            "init_stage_wall_s": init_wall,
            "torch_import_s": torch_import_s,
            "stage_overhead_total_s_est": overhead_prod,
            "total_s_est": total_est,
            "total_h_est": total_est / 3600.0 if total_est else None,
            "peak_rss_bytes_measured": max_peak,
            "peak_rss_gb_measured": max_peak / 1e9 if max_peak else None,
        },
        "total_wall_s": time.time() - t_all,
    }
    mesures_dir = os.path.join(AGENT_ROOT, "mesures")
    os.makedirs(mesures_dir, exist_ok=True)
    out_path = os.path.join(mesures_dir, "dry_run.json")
    ckpt.save_json(out_path, out)
    ckpt.save_json(os.path.join(dry_dir, "dry_run.json"), out)
    ok = bool(st["identical"] and st["resume"]["resume_ok"]
              and ctrl_check.get("equals_pulse") and ctrl_check.get("eval_ok")
              and all(v.get("ok", False) for v in wiring.values()))
    print(json.dumps({
        "dry_run_ok": ok,
        "equivalent": st["identical"],
        "weights_max_abs_diff": max_diff,
        "loss_max_abs_diff": loss_diffs,
        "resume_ok": st["resume"]["resume_ok"],
        "control_equals_pulse": ctrl_check.get("equals_pulse"),
        "wiring_ok": {k: v.get("ok") for k, v in wiring.items()},
        "staged_wall_s": staged_wall, "direct_wall_s": direct_wall,
        "total_wall_s": out["total_wall_s"],
        "out": out_path,
    }, ensure_ascii=False, indent=1))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Palier 2 par 2 (etape 10.2)")
    ap.add_argument("--run-dir", default=os.path.join(AGENT_ROOT, "runs", "palier2"))
    ap.add_argument("--palier1-dir", default="")
    ap.add_argument("--tok-pt", default="")
    ap.add_argument("--train-txt", default="")
    ap.add_argument("--val-txt", default="")
    ap.add_argument("--test-ext", default="")
    ap.add_argument("--build-data", action="store_true")
    ap.add_argument("--build-test-ext", action="store_true")
    ap.add_argument("--assets-dir", default=ASSETS)
    ap.add_argument("--pairs", default=DEFAULT_PAIRS)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--frozen-steps", type=int, default=400)
    ap.add_argument("--joint-steps", type=int, default=600)
    ap.add_argument("--checkpoint-every", type=int, default=50)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--lr-link", type=float, default=3e-3)
    ap.add_argument("--lr-part-ratio", type=float, default=10.0)
    ap.add_argument("--r2-sgd-lr", type=float, default=0.5)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--kd-weight", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--aux-weight", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--accelerateur", action="store_true",
                    help="activer l'accelerateur bit-exact (desactive par defaut)")
    ap.add_argument("--reseau-layers", type=int, default=350)
    ap.add_argument("--reseau-width", type=int, default=8)
    ap.add_argument("--reseau-links", type=int, default=8)
    ap.add_argument("--allow-init-missing", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-run-pair", default="socle+r1")
    ap.add_argument("--dry-run-frozen", type=int, default=2)
    ap.add_argument("--dry-run-joint", type=int, default=2)
    a = ap.parse_args()
    if a.dry_run:
        return run_dry_run(a)
    if a.batch != a.micro_batch * a.accum:
        raise SystemExit("lot effectif --batch doit valoir --micro-batch * --accum")
    run_dir = os.path.abspath(a.run_dir)
    if a.build_data:
        if not a.train_txt or not a.val_txt:
            raise SystemExit("--build-data exige --train-txt et --val-txt")
        prep_tok = os.path.join(run_dir, "ckpt", "prepare_data", "e10_tok.pt")
        tok_pt = prep_tok
        test_ext = os.path.join(run_dir, "ckpt", "prepare_data", "test_ext.csv") \
            if a.build_test_ext else (os.path.abspath(a.test_ext) if a.test_ext else None)
    else:
        if not a.tok_pt or not os.path.exists(a.tok_pt):
            raise SystemExit("--tok-pt existant requis (ou --build-data)")
        tok_pt = os.path.abspath(a.tok_pt)
        test_ext = os.path.abspath(a.test_ext) if a.test_ext and os.path.exists(a.test_ext) else None
    palier1_dir = os.path.abspath(a.palier1_dir) if a.palier1_dir else ""
    pairs = [p.strip() for p in a.pairs.split(",") if p.strip()]
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    cfg = common_cfg_args(a)
    plan = build_plan(run_dir, cfg, pairs, seeds, a.frozen_steps, a.joint_steps,
                      a.checkpoint_every, tok_pt, test_ext, palier1_dir,
                      a.allow_init_missing, include_controls=True)
    if a.build_data:
        prep_stage = {
            "id": "prepare_data",
            "label": "preparation corpus tokenise + test externe",
            "module": "palier2.stages", "func": "prepare_data",
            "inputs": {}, "outputs": ["e10_tok.pt"] + (["test_ext.csv"] if a.build_test_ext else []),
            "free_inputs": False,
            "args": {"tok_pt": "", "train_txt": os.path.abspath(a.train_txt),
                     "val_txt": os.path.abspath(a.val_txt),
                     "assets_dir": os.path.abspath(a.assets_dir),
                     "build_test_ext": bool(a.build_test_ext)},
        }
        plan["stages"].insert(0, prep_stage)
    summary = engine.run_plan(plan, resume=not a.force, force=a.force, quiet=a.quiet)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if summary["failed_stage"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
