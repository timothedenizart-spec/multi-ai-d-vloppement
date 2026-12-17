"""Etapes du palier 2 par 2.

Stages :
  prepare_data : construit e10_tok.pt (et eventuellement test_ext.csv)
  init_pair    : charge les poids du palier 1, cree la liaison (porte 0),
                 verifie delta logits = 0.0, sauve state.pt
  train_phase  : phase "frozen" (400 pas, liaison seule) ou "joint"
                 (600 pas, tout degelé) ; batch effectif 64 par accumulation
                 (8 micro-lots de 8) ; rejeu 20 % (1 pas sur 5) ; distillation
                 du 1-par-1 (T=1.0, poids 0.5) ; lr liaison 10x partie ;
                 recette r2 = SGD Nesterov + EMA 0.999 ; checkpoints disque
  eval_pair    : val_full, test40, test elargi 24 827 j, test externe 40 620 j,
                 selection (paires avec routage), pic RSS et temps via trace
  eval_control : meme evaluation pour le controle socle seul (poids palier 1)
  export_pair  : exporte les poids finaux et leur SHA-256
"""
from __future__ import annotations

import copy
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from palier2 import ASSETS
from palier2 import ckpt
from palier2 import data as data_mod
from palier2.model import (D_MODEL, PAIRS, apply_ema, build_pair, init_ema,
                           update_ema)
from pulse.tokenizer import TokenizedCorpus, token_batch  # noqa: E402

EMPTY_SHA = ""


def _pair_part(pair: str) -> str | None:
    return None if pair == "ctrl" else pair.split("+", 1)[1]


def _config_of(args: dict, state: dict | None = None) -> dict:
    cfg = {
        "pair": args.get("pair", "socle+r1"),
        "seed": int(args.get("seed", 0)),
        "assets_dir": args.get("assets_dir", ASSETS),
        "reseau_layers": int(args.get("reseau_layers", 350)),
        "reseau_width": int(args.get("reseau_width", 8)),
        "reseau_links": int(args.get("reseau_links", 8)),
        "reseau_seed": int(args.get("reseau_seed", args.get("seed", 0))),
        "micro_batch": int(args.get("micro_batch", 8)),
        "accum": int(args.get("accum", 8)),
        "seq_len": int(args.get("seq_len", 128)),
        "lr_link": float(args.get("lr_link", 3e-3)),
        "lr_part_ratio": float(args.get("lr_part_ratio", 10.0)),
        "r2_sgd_lr": float(args.get("r2_sgd_lr", 0.5)),
        "ema_decay": float(args.get("ema_decay", 0.999)),
        "replay_every": int(args.get("replay_every", 5)),
        "kd_weight": float(args.get("kd_weight", 0.5)),
        "temperature": float(args.get("temperature", 1.0)),
        "aux_weight": float(args.get("aux_weight", 1.0)),
        "threads": int(args.get("threads", 1)),
        # Drapeau opt-in : accélérateur bit-exact, désactivé par défaut.
        "accelerateur": bool(args.get("accelerateur", False)),
    }
    return cfg


def _resolve_weight(palier1_dir: str, name: str, seed: int,
                    manifest: dict | None = None) -> str | None:
    if not palier1_dir:
        return None
    if manifest is None:
        mpath = os.path.join(palier1_dir, "manifest.json")
        if os.path.exists(mpath):
            try:
                manifest = ckpt.load_json(mpath)
            except Exception:
                manifest = {}
        else:
            manifest = {}
    keys = [f"{name}_s{seed}", f"{seed}/{name}", name]
    for k in keys:
        if k in manifest:
            p = manifest[k]
            if not os.path.isabs(p):
                p = os.path.join(palier1_dir, p)
            if os.path.exists(p):
                return p
    candidates = [
        f"{name}_s{seed}.pt",
        os.path.join(f"seed{seed}", f"{name}.pt"),
        os.path.join("palier1", f"{name}_s{seed}.pt"),
        f"{name}.pt",
    ]
    for c in candidates:
        p = os.path.join(palier1_dir, c)
        if os.path.exists(p):
            return p
    return None


def _load_payload_sd(path: str) -> dict:
    payload = ckpt.load_torch(path)
    if isinstance(payload, dict):
        if "socle" in payload and isinstance(payload["socle"], dict):
            return payload
        if "state_dict" in payload and isinstance(payload["state_dict"], dict):
            return payload["state_dict"]
        if "model" in payload and isinstance(payload["model"], dict) and \
                any(isinstance(v, torch.Tensor) for v in payload["model"].values()):
            return payload["model"]
        if any(isinstance(v, torch.Tensor) for v in payload.values()):
            return payload
    raise ValueError(f"format de poids non reconnu: {path}")


def _extract_socle_sd(payload: dict) -> dict:
    if "socle" in payload and isinstance(payload["socle"], dict):
        return payload["socle"]
    if any(k.startswith("socle.") for k in payload):
        return {k[len("socle."):]: v for k, v in payload.items()
                if k.startswith("socle.")}
    return payload


def _extract_part_sd(payload: dict, part: str) -> dict:
    out = {}
    for k, v in payload.items():
        if k.startswith("partner.") or k.startswith("aux_head."):
            out[k] = v
    if out:
        return out
    if part in ("reseau",) and any(k.startswith("out.") or k.startswith("inp.")
                                   or k.startswith("weight") or k.startswith("wbias")
                                   or k == "link_idx" for k in payload):
        return {f"partner.{k}": v for k, v in payload.items()
                if not k.startswith("socle.")}
    if part == "r2" and any(k in payload for k in ("kernel", "bias", "ema_logit")):
        return {f"partner.{k}": v for k, v in payload.items() if not k.startswith("socle.")}
    if part == "memoire" and any(k.startswith("mem.") or k == "gate" for k in payload):
        return {f"partner.{k}": v for k, v in payload.items() if not k.startswith("socle.")}
    return {}


def init_pair_state(args: dict) -> dict:
    pair = args["pair"]
    seed = int(args["seed"])
    cfg = _config_of(args)
    model = build_pair(pair, seed, cfg)
    palier1_dir = args.get("palier1_dir") or ""
    allow_init = bool(args.get("allow_init_missing", False))
    pack_sd = None
    socle_path = _resolve_weight(palier1_dir, "socle", seed)
    if socle_path:
        payload = _load_payload_sd(socle_path)
        socle_sd = _extract_socle_sd(payload)
        model.socle.load_state_dict(socle_sd, strict=True)
    elif not allow_init:
        raise FileNotFoundError(f"poids socle palier 1 introuvable (seed {seed}, dir={palier1_dir})")
    part = _pair_part(pair)
    part_path = None
    if part is not None:
        part_path = _resolve_weight(palier1_dir, part, seed)
        if part_path:
            payload = _load_payload_sd(part_path)
            psd = _extract_part_sd(payload, part)
            if psd:
                own = model.state_dict()
                loaded = 0
                for k, v in psd.items():
                    if k in own and tuple(own[k].shape) == tuple(v.shape):
                        own[k].copy_(v)
                        loaded += 1
                model.load_state_dict(own)
            else:
                pack_sd = payload
        elif part in ("r2", "reseau", "memoire") and not allow_init:
            raise FileNotFoundError(
                f"poids partie {part} introuvable pour la paire {pair} seed {seed} (dir={palier1_dir})")
    # Verification porte a zero : delta logits exactement 0.0
    probe_tokens = args.get("probe_tokens")
    if probe_tokens is None:
        probe_tokens = [((i * 37) % 1024) for i in range(16)]
    x = torch.tensor([probe_tokens], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        on = model(x, use_link=True)["logits"]
        off = model(x, use_link=False)["logits"]
        delta = float((on - off).abs().max().item())
    if delta > 1e-7:
        raise RuntimeError(f"porte de liaison non nulle au depart: delta={delta}")
    teacher_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    state = {
        "pair": pair, "seed": seed, "config": cfg,
        "model": model.state_dict(),
        "teacher": teacher_sd,
        "optimizers": {"adam": None, "sgd": None},
        "phase": None, "step_in_phase": 0, "global_step": 0,
        "counters": {"fresh": 0, "replay": 0},
        "ema": init_ema(model),
        "params": model.param_counts(),
        "gates": model.gates_info(),
        "init_link_delta_logits_max": delta,
        "palier1": {"socle_path": socle_path, "part_path": part_path},
    }
    return state


def init_pair(ctx):
    a = ctx["args"]
    torch.set_num_threads(int(a.get("threads", 1)))
    state = init_pair_state(a)
    out = os.path.join(ctx["out_dir"], "state.pt")
    size = ckpt.save_torch(out, state, estimate_bytes=40_000_000)
    metrics = {
        "pair": state["pair"], "seed": state["seed"], "params": state["params"],
        "gates_init": state["gates"],
        "init_link_delta_logits_max": state["init_link_delta_logits_max"],
        "palier1": state["palier1"], "state_bytes": size,
    }
    return {"outputs": ["state.pt"], "metrics": metrics,
            "alloc_bytes": 50_000_000,
            "note": "poids palier 1 + liaison MLP dense 384, porte a zero verifiee"}


def _make_optimizers(model, phase: str, cfg: dict, state: dict):
    link_params = [p for p in model.link_params()]
    part_params = model.part_params()
    socle_params = list(model.socle.parameters())
    lr_link = cfg["lr_link"]
    lr_part = lr_link / max(1e-9, cfg["lr_part_ratio"])
    opts = {}
    names = {}
    if phase == "frozen":
        if link_params:
            opts["adam"] = torch.optim.AdamW(
                [{"params": link_params, "lr": lr_link}], weight_decay=0.01)
            names["adam"] = [{"kind": "link", "lr": lr_link}]
        opts["sgd"] = None
        return opts, names
    adam_groups = []
    desc = []
    if link_params:
        adam_groups.append({"params": link_params, "lr": lr_link})
        desc.append({"kind": "link", "n": sum(p.numel() for p in link_params), "lr": lr_link})
    r2_params = [p for p in part_params if p.requires_grad] if model.part == "r2" else []
    other_part = []
    if model.part == "r2":
        socle_and_aux = socle_params + ([p for p in (model.aux_head.parameters()
                                                     if model.aux_head is not None else [])])
    else:
        socle_and_aux = socle_params + [p for p in part_params if p.requires_grad]
    if socle_and_aux:
        adam_groups.append({"params": socle_and_aux, "lr": lr_part})
        desc.append({"kind": "socle+partie", "n": sum(p.numel() for p in socle_and_aux),
                     "lr": lr_part})
    if adam_groups:
        opts["adam"] = torch.optim.AdamW(adam_groups, weight_decay=0.01)
        names["adam"] = desc
    else:
        opts["adam"] = None
    if r2_params:
        opts["sgd"] = torch.optim.SGD(
            r2_params, lr=cfg["r2_sgd_lr"], momentum=0.9, nesterov=True,
            weight_decay=0.0)
        names["sgd"] = [{"kind": "r2_sgd_nesterov", "n": sum(p.numel() for p in r2_params),
                         "lr": cfg["r2_sgd_lr"]}]
    else:
        opts["sgd"] = None
    return opts, names


def _pack_state(model, state: dict, opts: dict, ema: dict | None,
                phase: str, step_in_phase: int, global_step: int,
                counters: dict) -> dict:
    st = dict(state)
    st["model"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    st["optimizers"] = {
        "adam": opts["adam"].state_dict() if opts.get("adam") is not None else None,
        "sgd": opts["sgd"].state_dict() if opts.get("sgd") is not None else None,
    }
    st["ema"] = ema
    st["phase"] = phase
    st["step_in_phase"] = int(step_in_phase)
    st["global_step"] = int(global_step)
    st["counters"] = dict(counters)
    st["gates"] = model.gates_info()
    return st


def run_phase(state: dict, data: TokenizedCorpus, phase: str, n_steps: int,
              out_dir: str | None = None, checkpoint_every: int = 0,
              log_path: str | None = None, log_mode: str = "w",
              force_phase_reset: bool = False) -> tuple[dict, list[dict]]:
    """Coeur de l'entrainement d'une phase ; identique en direct et en etape."""
    torch.set_num_threads(int(state["config"].get("threads", 1)))
    cfg = state["config"]
    pair = state["pair"]
    seed = int(state["seed"])
    model = build_pair(pair, seed, cfg)
    model.load_state_dict(state["model"])
    teacher = build_pair(pair, seed, cfg)
    teacher.load_state_dict(state["teacher"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # Gel / degel
    for p in model.socle.parameters():
        p.requires_grad = (phase == "joint")
    if model.partner is not None:
        for p in model.partner.parameters():
            p.requires_grad = (phase == "joint")
    if model.aux_head is not None:
        for p in model.aux_head.parameters():
            p.requires_grad = (phase == "joint")
    if model.link is not None:
        for p in model.link.parameters():
            p.requires_grad = True

    trainable = [p for p in model.parameters() if p.requires_grad]
    opts, opt_desc = _make_optimizers(model, phase, cfg, state)
    if state.get("phase") == phase and not force_phase_reset and state.get("optimizers"):
        if opts.get("adam") is not None and state["optimizers"].get("adam") is not None:
            opts["adam"].load_state_dict(state["optimizers"]["adam"])
        if opts.get("sgd") is not None and state["optimizers"].get("sgd") is not None:
            opts["sgd"].load_state_dict(state["optimizers"]["sgd"])
    ema = state.get("ema")
    model.train()
    accum = max(1, int(cfg["accum"]))
    micro_bs = int(cfg["micro_batch"])
    seq_len = int(cfg["seq_len"])
    replay_every = max(1, int(cfg["replay_every"]))
    kd_weight = float(cfg["kd_weight"])
    temperature = float(cfg["temperature"])
    aux_weight = float(cfg["aux_weight"])
    ema_decay = float(cfg["ema_decay"])
    # Accélérateur opt-in (drapeau dans la config) : mêmes maths, repli
    # automatique sur le chemin d'origine hors des formes DeltaNet validées.
    actif_acc = bool(cfg.get("accelerateur", False))
    flux = None
    if actif_acc:
        from palier2 import accelerateur as acc
        acc.activer_modele(model)
        acc.activer_modele(teacher)
        flux = acc.FluxLots(data, micro_bs, seq_len)
    counters = dict(state.get("counters") or {"fresh": 0, "replay": 0})
    global_step = int(state.get("global_step", 0))
    step_in_phase = int(state.get("step_in_phase", 0)) if state.get("phase") == phase else 0
    if state.get("phase") != phase:
        counters = dict(state.get("counters") or counters)
    task_labels = None
    if model.aux_head is not None:
        task_labels = data_mod.load_task_labels(cfg.get("assets_dir", ASSETS))

    rows: list[dict] = []
    log_fh = None
    if log_path:
        log_fh = open(log_path, log_mode, encoding="utf-8")
    t_phase = time.time()
    step_local = step_in_phase
    while step_local < n_steps:
        replay = ((global_step + 1) % replay_every == 0)
        used_counters = dict(counters)
        opt_ce = opt_kd = opt_aux = 0.0
        for mb in range(accum):
            if replay:
                used_counters["replay"] += 1
                if flux is not None:
                    x, y, yl = flux.lot(used_counters["replay"], seed=seed)
                else:
                    x, y, yl = token_batch(data, micro_bs, seq_len,
                                           used_counters["replay"], seed=seed)
            else:
                used_counters["fresh"] += 1
                if flux is not None:
                    x, y, yl = flux.lot(used_counters["fresh"], seed=seed + 1000)
                else:
                    x, y, yl = token_batch(data, micro_bs, seq_len,
                                           used_counters["fresh"], seed=seed + 1000)
            use_aux = model.aux_head is not None
            out = model(x, use_link=True, return_internals=use_aux)
            logits = out["logits"]
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            with torch.no_grad():
                t_logits = teacher(x, use_link=False)["logits"]
                T = max(1e-6, temperature)
                log_pt = F.log_softmax(t_logits / T, dim=-1)
                pt = log_pt.exp()
                log_ps = F.log_softmax(logits / T, dim=-1)
                kd = (pt * (log_pt - log_ps)).sum(dim=-1).mean() * (T * T)
            aux_ce = logits.new_zeros(())
            if use_aux:
                tgt = task_labels[y]
                aux_ce = F.cross_entropy(out["task_logits"].reshape(-1, 10),
                                         tgt.reshape(-1))
            loss = ce + kd_weight * kd + (aux_weight * aux_ce if use_aux else 0.0)
            (loss / accum).backward()
            opt_ce += float(ce.detach()) / accum
            opt_kd += float(kd.detach()) / accum
            if use_aux:
                opt_aux += float(aux_ce.detach()) / accum
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        if opts.get("adam") is not None:
            opts["adam"].step()
        if opts.get("sgd") is not None:
            opts["sgd"].step()
        if opts.get("adam") is not None:
            opts["adam"].zero_grad(set_to_none=True)
        if opts.get("sgd") is not None:
            opts["sgd"].zero_grad(set_to_none=True)
        if ema is not None:
            update_ema(model, ema, decay=ema_decay)
        counters = used_counters
        global_step += 1
        step_local += 1
        row = {
            "phase": phase, "step_in_phase": step_local, "global_step": global_step,
            "replay": bool(replay), "ce": opt_ce, "kd": opt_kd, "aux": opt_aux,
            "loss": opt_ce + kd_weight * opt_kd + (aux_weight * opt_aux if model.aux_head else 0.0),
            "grad_norm": gnorm, "elapsed_s": time.time() - t_phase,
            "rss_gb": 0.0,
        }
        try:
            from palier2.measure import rss_bytes
            row["rss_gb"] = rss_bytes() / 1e9
        except Exception:
            pass
        rows.append(row)
        if log_fh is not None:
            log_fh.write(json.dumps(row) + "\n")
            log_fh.flush()
        if out_dir and checkpoint_every and step_local < n_steps and \
                (step_local % checkpoint_every == 0):
            st = _pack_state(model, state, opts, ema, phase, step_local,
                             global_step, counters)
            ckpt.save_torch(os.path.join(out_dir, "state_internal.pt"), st,
                            estimate_bytes=40_000_000)
    if log_fh is not None:
        log_fh.close()
    new_state = _pack_state(model, state, opts, ema, phase, step_local,
                            global_step, counters)
    new_state["optimizer_desc"] = opt_desc
    return new_state, rows


def train_phase(ctx):
    a = ctx["args"]
    torch.set_num_threads(int(a.get("threads", 1)))
    phase = a["phase"]
    n_steps = int(a["n_steps"])
    checkpoint_every = int(a.get("checkpoint_every", 0))
    out_dir = ctx["out_dir"]
    tok_pt = a["tok_pt"]
    data = TokenizedCorpus.load(tok_pt)
    state = ckpt.load_torch(ctx["inputs"]["state"])
    internal = os.path.join(out_dir, "state_internal.pt")
    resumed_internal = False
    if os.path.exists(internal):
        try:
            st_int = ckpt.load_torch(internal)
            if st_int.get("phase") == phase and int(st_int.get("step_in_phase", 0)) < n_steps:
                state = st_int
                resumed_internal = True
        except Exception:
            resumed_internal = False
    if state.get("phase") == phase and int(state.get("step_in_phase", 0)) >= n_steps:
        # deja complet (rejeu manuel) : ne rien refaire
        rows = []
        out_state = state
    else:
        if state.get("phase") != phase:
            state = dict(state)
            state["optimizers"] = {"adam": None, "sgd": None}
        log_path = os.path.join(out_dir, "steps.jsonl")
        out_state, rows = run_phase(
            state, data, phase, n_steps, out_dir=out_dir,
            checkpoint_every=checkpoint_every, log_path=log_path,
            log_mode="a" if resumed_internal else "w")
    if os.path.exists(internal):
        try:
            os.remove(internal)
        except OSError:
            pass
    out = os.path.join(out_dir, "state.pt")
    size = ckpt.save_torch(out, out_state, estimate_bytes=40_000_000)
    losses = [r["loss"] for r in rows]
    metrics = {
        "phase": phase, "n_steps": n_steps,
        "step_in_phase": out_state["step_in_phase"],
        "global_step": out_state["global_step"],
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_mean": (sum(losses) / len(losses)) if losses else None,
        "replay_steps": sum(1 for r in rows if r["replay"]),
        "grad_norm_last": rows[-1]["grad_norm"] if rows else None,
        "gates": out_state.get("gates"),
        "optimizer_desc": out_state.get("optimizer_desc"),
        "state_bytes": size,
        "resumed_from_internal": resumed_internal,
        "steps": rows if len(rows) <= 8 else rows[:2] + rows[-2:],
    }
    return {"outputs": ["state.pt", "steps.jsonl"], "metrics": metrics,
            "alloc_bytes": 80_000_000,
            "note": f"phase {phase}: {n_steps} pas, lot effectif "
                    f"{int(out_state['config']['micro_batch']) * int(out_state['config']['accum'])}"}


def eval_pair(ctx):
    a = ctx["args"]
    torch.set_num_threads(int(a.get("threads", 1)))
    state = ckpt.load_torch(ctx["inputs"]["state"])
    cfg = state["config"]
    model = build_pair(state["pair"], int(state["seed"]), cfg)
    model.load_state_dict(state["model"])
    ema = state.get("ema")
    if ema is not None:
        apply_ema(model, ema)
    model.eval()
    t0 = time.time()
    metrics = data_mod.evaluate_all(
        model, cfg.get("assets_dir", ASSETS), a["tok_pt"], a.get("test_ext"))
    metrics.update({
        "pair": state["pair"], "seed": int(state["seed"]),
        "step": int(state.get("global_step", 0)),
        "params": state.get("params"),
        "gates": model.gates_info(),
        "ema_applied": ema is not None,
        "eval_seconds": time.time() - t0,
        "init_link_delta_logits_max": state.get("init_link_delta_logits_max"),
    })
    ckpt.save_json(os.path.join(ctx["out_dir"], "eval.json"), metrics)
    # export des poids bruts (l'EMA n'est appliquee que pour l'evaluation)
    out_model = os.path.join(ctx["out_dir"], "model.pt")
    payload = {
        "pair": state["pair"], "seed": int(state["seed"]),
        "step": int(state.get("global_step", 0)),
        "config": cfg, "model": state["model"],
        "ema": state.get("ema"), "params": state.get("params"),
        "gates": state.get("gates"),
        "init_link_delta_logits_max": state.get("init_link_delta_logits_max"),
    }
    size = ckpt.save_torch(out_model, payload, estimate_bytes=40_000_000)
    meta = {
        "pair": state["pair"], "seed": int(state["seed"]),
        "step": int(state.get("global_step", 0)),
        "model_sha256": ckpt.sha256_file(out_model), "bytes": size,
        "params": state.get("params"), "gates": state.get("gates"),
    }
    ckpt.save_json(os.path.join(ctx["out_dir"], "model_meta.json"), meta)
    return {"outputs": ["eval.json", "model.pt", "model_meta.json"],
            "metrics": metrics, "alloc_bytes": 200_000_000,
            "note": "evaluation val_full/test40/test elargi/test externe + export poids"}


def eval_control(ctx):
    a = ctx["args"]
    torch.set_num_threads(int(a.get("threads", 1)))
    seed = int(a["seed"])
    cfg = _config_of(a)
    model = build_pair("ctrl", seed, cfg)
    palier1_dir = a.get("palier1_dir") or ""
    socle_path = _resolve_weight(palier1_dir, "socle", seed)
    if socle_path:
        payload = _load_payload_sd(socle_path)
        model.socle.load_state_dict(_extract_socle_sd(payload), strict=True)
    elif not a.get("allow_init_missing", False):
        raise FileNotFoundError(f"poids socle palier 1 introuvable (seed {seed})")
    model.eval()
    t0 = time.time()
    metrics = data_mod.evaluate_all(
        model, cfg.get("assets_dir", ASSETS), a["tok_pt"], a.get("test_ext"))
    metrics.update({
        "pair": "ctrl", "seed": seed, "step": int(a.get("palier1_step", 2800)),
        "params": model.param_counts(), "eval_seconds": time.time() - t0,
        "socle_path": socle_path,
    })
    ckpt.save_json(os.path.join(ctx["out_dir"], "eval.json"), metrics)
    return {"outputs": ["eval.json"], "metrics": metrics,
            "alloc_bytes": 200_000_000, "note": "controle socle seul (poids palier 1)"}


def export_pair(ctx):
    state = ckpt.load_torch(ctx["inputs"]["state"])
    out = os.path.join(ctx["out_dir"], "model.pt")
    payload = {
        "pair": state["pair"], "seed": int(state["seed"]),
        "step": int(state.get("global_step", 0)),
        "config": state.get("config"), "model": state["model"],
        "ema": state.get("ema"), "params": state.get("params"),
        "gates": state.get("gates"),
        "init_link_delta_logits_max": state.get("init_link_delta_logits_max"),
    }
    size = ckpt.save_torch(out, payload, estimate_bytes=40_000_000)
    meta = {
        "pair": state["pair"], "seed": int(state["seed"]),
        "step": int(state.get("global_step", 0)),
        "model_sha256": ckpt.sha256_file(out), "bytes": size,
        "params": state.get("params"), "gates": state.get("gates"),
    }
    ckpt.save_json(os.path.join(ctx["out_dir"], "model_meta.json"), meta)
    return {"outputs": ["model.pt", "model_meta.json"], "metrics": meta,
            "alloc_bytes": 50_000_000, "note": "export des poids finaux (pas dans git)"}


def train_control_budget(ctx):
    """Controle a budget egal : socle seul, 1000 pas (meme flux, meme perte
    CE+KD, meme lr socle 3e-4 que la phase conjointe de la paire), sans lien
    ni partenaire. Reprise interne tous les 50 pas."""
    a = ctx["args"]
    torch.set_num_threads(int(a.get("threads", 1)))
    cfg = _config_of(a)
    seed = int(a["seed"])
    n_steps = int(a.get("n_steps", 1000))
    out_dir = ctx["out_dir"]
    model = build_pair("ctrl", seed, cfg)
    socle_path = _resolve_weight(a.get("palier1_dir") or "", "socle", seed)
    if socle_path:
        payload = _load_payload_sd(socle_path)
        model.socle.load_state_dict(_extract_socle_sd(payload), strict=True)
    elif not a.get("allow_init_missing", False):
        raise FileNotFoundError(f"poids socle palier 1 introuvable (seed {seed})")
    teacher = build_pair("ctrl", seed, cfg)
    teacher.load_state_dict(model.state_dict())
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    for p in model.parameters():
        p.requires_grad = True
    lr_part = float(cfg["lr_link"]) / max(1e-9, float(cfg["lr_part_ratio"]))
    opt = torch.optim.AdamW(model.parameters(), lr=lr_part, weight_decay=0.01)
    data = TokenizedCorpus.load(a["tok_pt"])
    internal = os.path.join(out_dir, "state_internal.pt")
    step0 = 0
    counters = {"fresh": 0, "replay": 0}
    elapsed0 = 0.0
    if os.path.exists(internal):
        try:
            st = ckpt.load_torch(internal)
            if int(st.get("n_steps", -1)) == n_steps:
                model.load_state_dict(st["model"])
                opt.load_state_dict(st["opt"])
                step0 = int(st["step"])
                counters = dict(st.get("counters") or counters)
                elapsed0 = float(st.get("elapsed_s", 0.0))
        except Exception:
            step0 = 0
    accum = max(1, int(cfg["accum"]))
    micro_bs = int(cfg["micro_batch"])
    seq_len = int(cfg["seq_len"])
    replay_every = max(1, int(cfg["replay_every"]))
    kd_weight = float(cfg["kd_weight"])
    temperature = max(1e-6, float(cfg["temperature"]))
    log_path = os.path.join(out_dir, "steps.jsonl")
    model.train()
    t0 = time.time()
    log_fh = open(log_path, "a" if step0 > 0 else "w", encoding="utf-8")
    try:
        for global_step in range(step0 + 1, n_steps + 1):
            replay = (global_step % replay_every == 0)
            used = dict(counters)
            opt_ce = opt_kd = 0.0
            for _mb in range(accum):
                if replay:
                    used["replay"] += 1
                    x, y, _yl = token_batch(data, micro_bs, seq_len, used["replay"], seed=seed)
                else:
                    used["fresh"] += 1
                    x, y, _yl = token_batch(data, micro_bs, seq_len, used["fresh"], seed=seed + 1000)
                opt.zero_grad(set_to_none=True)
                logits = model(x)["logits"]
                ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                with torch.no_grad():
                    tl = teacher(x)["logits"]
                    log_pt = F.log_softmax(tl / temperature, dim=-1)
                    pt = log_pt.exp()
                    log_ps = F.log_softmax(logits / temperature, dim=-1)
                    kd = (pt * (log_pt - log_ps)).sum(dim=-1).mean() * (temperature * temperature)
                loss = ce + kd_weight * kd
                (loss / accum).backward()
                opt_ce += float(ce.detach()) / accum
                opt_kd += float(kd.detach()) / accum
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            counters = used
            row = {"phase": "ctrl_budget", "global_step": global_step, "replay": bool(replay),
                   "ce": opt_ce, "kd": opt_kd, "loss": opt_ce + kd_weight * opt_kd,
                   "grad_norm": gnorm, "elapsed_s": elapsed0 + (time.time() - t0)}
            log_fh.write(json.dumps(row) + "\n")
            log_fh.flush()
            if global_step % 50 == 0 and global_step < n_steps:
                ckpt.save_torch(internal, {
                    "model": {k: v.detach().clone() for k, v in model.state_dict().items()},
                    "opt": opt.state_dict(), "step": global_step, "n_steps": n_steps,
                    "counters": counters, "elapsed_s": elapsed0 + (time.time() - t0),
                }, estimate_bytes=20_000_000)
    finally:
        log_fh.close()
    out_state = {
        "pair": "ctrl_budget", "seed": seed, "config": cfg,
        "model": {k: v.detach().clone() for k, v in model.state_dict().items()},
        "step": n_steps, "socle_path": socle_path, "counters": counters,
    }
    size = ckpt.save_torch(os.path.join(out_dir, "state.pt"), out_state,
                           estimate_bytes=20_000_000)
    if os.path.exists(internal):
        try:
            os.remove(internal)
        except OSError:
            pass
    rows = []
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    losses = [r["loss"] for r in rows]
    metrics = {
        "pair": "ctrl_budget", "seed": seed, "n_steps": n_steps,
        "step": n_steps, "lr_part": lr_part, "socle_path": socle_path,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_mean": (sum(losses) / len(losses)) if losses else None,
        "replay_steps": sum(1 for r in rows if r.get("replay")),
        "state_bytes": size,
    }
    return {"outputs": ["state.pt", "steps.jsonl"], "metrics": metrics,
            "alloc_bytes": 50_000_000,
            "note": "controle a budget egal : socle seul 1000 pas, CE+KD, lr 3e-4"}


def eval_control_budget(ctx):
    a = ctx["args"]
    torch.set_num_threads(int(a.get("threads", 1)))
    state = ckpt.load_torch(ctx["inputs"]["state"])
    cfg = state["config"]
    seed = int(state["seed"])
    model = build_pair("ctrl", seed, cfg)
    model.load_state_dict(state["model"])
    model.eval()
    t0 = time.time()
    metrics = data_mod.evaluate_all(
        model, cfg.get("assets_dir", ASSETS), a["tok_pt"], a.get("test_ext"))
    metrics.update({
        "pair": "ctrl_budget", "seed": seed, "step": int(state.get("step", 0)),
        "params": model.param_counts(), "eval_seconds": time.time() - t0,
        "socle_path": state.get("socle_path"),
    })
    ckpt.save_json(os.path.join(ctx["out_dir"], "eval.json"), metrics)
    return {"outputs": ["eval.json"], "metrics": metrics,
            "alloc_bytes": 200_000_000,
            "note": "evaluation controle a budget egal (socle seul 1000 pas)"}


def prepare_data(ctx):
    a = ctx["args"]
    tok_pt = a.get("tok_pt")
    outputs = []
    metrics = {}
    if not tok_pt or not os.path.exists(tok_pt):
        if not a.get("train_txt") or not a.get("val_txt"):
            raise FileNotFoundError("ni tok_pt existant ni train_txt/val_txt fournis")
        out_tok = os.path.join(ctx["out_dir"], "e10_tok.pt")
        metrics.update(data_mod.build_tokenized_from_texts(
            a["train_txt"], a["val_txt"], out_tok,
            assets_dir=a.get("assets_dir", ASSETS),
            max_train_chars=a.get("max_train_chars"),
            max_val_chars=a.get("max_val_chars")))
        outputs.append("e10_tok.pt")
        tok_pt = out_tok
    if a.get("build_test_ext"):
        out_csv = os.path.join(ctx["out_dir"], "test_ext.csv")
        metrics["test_ext"] = data_mod.build_test_ext_csv(
            a["val_txt"], a["train_txt"], tok_pt,
            a.get("assets_dir", ASSETS), out_csv)
        outputs.append("test_ext.csv")
    if not outputs:
        tmp = os.path.join(ctx["out_dir"], "tok_exists.json")
        ckpt.save_json(tmp, {"tok_pt": tok_pt})
        outputs.append("tok_exists.json")
    return {"outputs": outputs, "metrics": metrics,
            "alloc_bytes": 300_000_000, "note": "preparation corpus tokenise / test externe"}
