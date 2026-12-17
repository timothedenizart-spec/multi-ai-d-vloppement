"""Boucle style palier2 (socle+r1, phase joint, accum 8x8, rejeu 20 %, KD, teacher fige).

Lit l'etat initial du run palier2 en lecture seule (work10/.../run_palier2/ckpt/socle_r1_s0_init/state.pt)
et n'ecrit que sous work/repo/agents/accelerateur-exec/work/palier2_bench/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
WS = HERE.parents[4]
PALIER2_DIR = WS / "work10" / "agents" / "etape10-palier2"
EXEC = AGENT.parent / "etape10-exec"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PALIER2_DIR))
sys.path.insert(0, str(EXEC / "src"))
import accelerateur as acc  # noqa: E402

from pulse.tokenizer import TokenizedCorpus, token_batch  # noqa: E402

from palier2.model import build_pair  # noqa: E402

SOURCE_STATE = PALIER2_DIR / "work" / "run_palier2" / "ckpt" / "socle_r1_s0_init" / "state.pt"
TOK_PT = PALIER2_DIR / "work" / "e10_tok.pt"
BENCH_DIR = AGENT / "work" / "palier2_bench"


def charger_source():
    st = torch.load(SOURCE_STATE, map_location="cpu", weights_only=False)
    # On demarre au pas global 3 pour inclure un pas de rejeu (global 5) dans 2 pas.
    st = dict(st)
    st["phase"] = "joint"
    st["step_in_phase"] = 0
    st["global_step"] = 3
    st["counters"] = {"fresh": 3, "replay": 0}
    st["optimizers"] = {"adam": None, "sgd": None}
    return st


def sauver(st, path):
    t0 = time.perf_counter()
    acc.sauver_atomique(st, path)
    return (time.perf_counter() - t0) * 1000, path.stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ref", "acc"], required=True)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--ckpt-in", default="")
    ap.add_argument("--ckpt-out", default="")
    ap.add_argument("--sortie", default="")
    args = ap.parse_args()
    torch.set_num_threads(1)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    if args.ckpt_in:
        state = torch.load(args.ckpt_in, map_location="cpu", weights_only=False)
    else:
        state = charger_source()
    cfg = state["config"]
    pair = state["pair"]
    seed = int(state["seed"])
    data = TokenizedCorpus.load(TOK_PT)
    model = build_pair(pair, seed, cfg)
    model.load_state_dict(state["model"])
    teacher = build_pair(pair, seed, cfg)
    teacher.load_state_dict(state["teacher"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    for p in model.parameters():
        p.requires_grad = True
    if args.mode == "acc":
        acc.activer_modele(model)
        acc.activer_modele(teacher)
    link_params = list(model.link_params())
    socle_params = list(model.socle.parameters())
    lr_link = float(cfg["lr_link"])
    lr_part = lr_link / max(1e-9, float(cfg["lr_part_ratio"]))
    opt = torch.optim.AdamW(
        [{"params": link_params, "lr": lr_link},
         {"params": socle_params, "lr": lr_part}], weight_decay=0.01)
    if state.get("optimizers", {}).get("adam") is not None:
        opt.load_state_dict(state["optimizers"]["adam"])
    trainable = [p for p in model.parameters() if p.requires_grad]
    accum = max(1, int(cfg["accum"]))
    micro_bs = int(cfg["micro_batch"])
    seq_len = int(cfg["seq_len"])
    replay_every = max(1, int(cfg["replay_every"]))
    kd_weight = float(cfg["kd_weight"])
    temperature = float(cfg["temperature"])
    counters = dict(state.get("counters") or {"fresh": 0, "replay": 0})
    global_step = int(state.get("global_step", 0))
    step_in_phase = int(state.get("step_in_phase", 0))
    flux = acc.FluxLots(data, micro_bs, seq_len) if args.mode == "acc" else None
    model.train()
    rows = []
    pic = acc.PicRSS(f"palier2_{args.mode}").start()
    t_run = time.perf_counter()
    for _ in range(args.steps):
        replay = ((global_step + 1) % replay_every == 0)
        used = dict(counters)
        opt_ce = opt_kd = 0.0
        t_step = time.perf_counter()
        c_step = time.process_time()
        for _mb in range(accum):
            if replay:
                used["replay"] += 1
                cpt, sd = used["replay"], seed
            else:
                used["fresh"] += 1
                cpt, sd = used["fresh"], seed + 1000
            if flux is not None:
                x, y, _ = flux.lot(cpt, seed=sd)
            else:
                x, y, _ = token_batch(data, micro_bs, seq_len, cpt, seed=sd)
            logits = model(x, use_link=True)["logits"]
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            with torch.no_grad():
                t_logits = teacher(x, use_link=False)["logits"]
                T = max(1e-6, temperature)
                log_pt = F.log_softmax(t_logits / T, dim=-1)
                pt = log_pt.exp()
                log_ps = F.log_softmax(logits / T, dim=-1)
                kd = (pt * (log_pt - log_ps)).sum(dim=-1).mean() * (T * T)
            loss = ce + kd_weight * kd
            (loss / accum).backward()
            opt_ce += float(ce.detach()) / accum
            opt_kd += float(kd.detach()) / accum
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        counters = used
        global_step += 1
        step_in_phase += 1
        rows.append({
            "mode": args.mode, "global_step": global_step, "replay": bool(replay),
            "ce": opt_ce, "kd": opt_kd, "loss": opt_ce + kd_weight * opt_kd,
            "grad_norm": gnorm,
            "s_wall": time.perf_counter() - t_step,
            "s_cpu": time.process_time() - c_step,
        })
        print(f"[{args.mode}] pas {global_step} rejeu={replay} ce={opt_ce:.6f} kd={opt_kd:.6f} "
              f"g={gnorm:.4f} wall={rows[-1]['s_wall']:.2f}s", flush=True)
    peak = pic.stop()
    t_total = time.perf_counter() - t_run
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()
             if p.grad is not None}
    out = {
        "mode": args.mode, "pair": pair, "seed": seed, "steps": args.steps,
        "phase": "joint", "accum": accum, "micro_batch": micro_bs,
        "seq_len": seq_len, "replay_every": replay_every, "kd_weight": kd_weight,
        "rows": rows, "total_s_wall": t_total, "rss_pic_gib": peak,
        "hash_modele": acc.hash_etat(model),
        "hash_teacher": acc.hash_etat(teacher),
        "hash_opt": acc.hash_structure(opt.state_dict()),
        "hash_grads": acc.hash_structure(grads),
        "global_step": global_step,
        "counters": counters,
        "hash_init_source": acc.hash_etat({"model": state["model"], "teacher": state["teacher"]}),
    }
    if args.ckpt_out:
        new_state = dict(state)
        new_state["model"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        new_state["teacher"] = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
        new_state["optimizers"] = {"adam": opt.state_dict(), "sgd": None}
        new_state["global_step"] = global_step
        new_state["step_in_phase"] = step_in_phase
        new_state["counters"] = counters
        new_state["phase"] = "joint"
        ms, nbytes = sauver(new_state, Path(args.ckpt_out))
        out["checkpoint_save_ms"] = ms
        out["checkpoint_octets"] = nbytes
    if args.sortie:
        p = Path(args.sortie)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{args.mode}] total {t_total:.2f}s pic RSS {peak:.3f} GiB "
          f"hash {out['hash_modele'][:16]}", flush=True)


if __name__ == "__main__":
    main()
