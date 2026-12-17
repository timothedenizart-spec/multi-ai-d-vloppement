"""Verification bit a bit de la boucle palier 2 reelle avec le drapeau accelerateur.

Utilise palier2.stages.run_phase du worktree d'integration (flag dans
state['config']['accelerateur']), 2+1+1 pas et reprise 1+1, avec/sans.
Mesure aussi une fois le gain avant/apres (memes donnees, 2 pas).

Usage :
  python agents/accelerateur-integration/scripts/verif_palier2_flags.py \
      --out agents/accelerateur-integration/mesures/palier2_flags.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
AGENT = HERE.parents[1]
WT = HERE.parents[3]
WS = WT.parent
PALIER2_DIR = Path(os.environ.get("PALIER2_DIR", str(WT / "agents" / "etape10-palier2")))
STATE_SRC = Path(os.environ.get("PALIER2_STATE", str(
    WS / "work10" / "agents" / "etape10-palier2" / "work" / "run_palier2" / "ckpt"
    / "socle_r1_s0_init" / "state.pt")))
TOK_PT = Path(os.environ.get("PALIER2_TOK", str(
    WS / "work10" / "agents" / "etape10-palier2" / "work" / "e10_tok.pt")))


def tb(t):
    return t.detach().contiguous().cpu().numpy().tobytes()


def hash_obj(o, path: str, h) -> None:
    import torch
    if torch.is_tensor(o):
        h.update(path.encode()); h.update(str(tuple(o.shape)).encode())
        h.update(str(o.dtype).encode()); h.update(tb(o))
    elif isinstance(o, dict):
        for k in sorted(o, key=str):
            hash_obj(o[k], path + "/" + str(k), h)
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            hash_obj(v, path + f"/{i}", h)
    else:
        h.update(path.encode()); h.update(repr(o).encode())


def h_obj(o) -> str:
    h = hashlib.sha256(); hash_obj(o, "", h); return h.hexdigest()


def charger_source(path: str | Path | None = None) -> dict:
    import torch
    st = torch.load(path or STATE_SRC, map_location="cpu", weights_only=False)
    if path is None:
        st = dict(st)
        st["phase"] = "joint"
        st["step_in_phase"] = 0
        st["global_step"] = 3
        st["counters"] = {"fresh": 3, "replay": 0}
        st["optimizers"] = {"adam": None, "sgd": None}
    return st


def worker(mode: str, steps: int, ckpt_in: str, ckpt_out: str) -> dict:
    import torch
    for p in (str(PALIER2_DIR), str(PALIER2_DIR / "vendor")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import palier2.stages as stages
    from palier2 import accelerateur as acc
    from pulse.tokenizer import TokenizedCorpus
    torch.set_num_threads(1)
    state = charger_source(ckpt_in if ckpt_in else None)
    state = dict(state)
    cfg = dict(state.get("config") or {})
    cfg["accelerateur"] = (mode == "acc")
    cfg["threads"] = 1
    state["config"] = cfg
    data = TokenizedCorpus.load(TOK_PT)
    marks: dict = {}

    orig_tb = stages.token_batch
    def tb_wrap(*a, **k):
        if "start" not in marks:
            marks["start"] = (time.perf_counter(), time.process_time())
        return orig_tb(*a, **k)
    stages.token_batch = tb_wrap
    orig_lot = acc.FluxLots.lot
    def lot_wrap(*a, **k):
        if "start" not in marks:
            marks["start"] = (time.perf_counter(), time.process_time())
        return orig_lot(*a, **k)
    acc.FluxLots.lot = lot_wrap
    orig_pack = stages._pack_state
    def pack_wrap(*a, **k):
        if "end" not in marks and "start" in marks:
            marks["end"] = (time.perf_counter(), time.process_time())
        return orig_pack(*a, **k)
    stages._pack_state = pack_wrap

    import psutil
    proc = psutil.Process()
    rss0 = proc.memory_info().rss / 1024**3
    t0 = time.perf_counter(); c0 = time.process_time()
    cible = steps
    if ckpt_in:
        cible = int(state.get("step_in_phase", 0) or 0) + steps
    new_state, rows = stages.run_phase(state, data, "joint", cible)
    wall = time.perf_counter() - t0
    cpu = time.process_time() - c0
    mi = proc.memory_info()
    peak = getattr(mi, "peak_wset", mi.rss) / 1024**3
    loop_wall = marks["end"][0] - marks["start"][0] if "end" in marks and "start" in marks else wall
    loop_cpu = marks["end"][1] - marks["start"][1] if "end" in marks and "start" in marks else cpu
    out = {
        "mode": mode, "steps": steps, "resumed_from": ckpt_in or None,
        "rows": rows, "total_wall_s": wall, "total_cpu_s": cpu,
        "loop_wall_s": loop_wall, "loop_cpu_s": loop_cpu,
        "ms_pas_wall": loop_wall / steps * 1000, "ms_pas_cpu": loop_cpu / steps * 1000,
        "rss_debut_gib": rss0, "rss_pic_gib": peak,
        "hash_modele": h_obj(new_state["model"]),
        "hash_teacher": h_obj(new_state["teacher"]),
        "hash_opt": h_obj(new_state["optimizers"]),
        "hash_ema": h_obj(new_state.get("ema")),
        "global_step": int(new_state.get("global_step", 0)),
        "step_in_phase": int(new_state.get("step_in_phase", 0)),
        "counters": new_state.get("counters"),
    }
    if ckpt_out:
        acc.sauver_atomique(new_state, Path(ckpt_out))
        out["checkpoint_octets"] = Path(ckpt_out).stat().st_size
    return out


def run_worker_sub(mode: str, steps: int, ckpt_in: str, ckpt_out: str, out_json: str) -> dict:
    env = dict(os.environ)
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--mode", mode,
           "--steps", str(steps), "--ckpt-in", ckpt_in, "--ckpt-out", ckpt_out,
           "--out", out_json]
    pr = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800)
    if pr.returncode != 0:
        sys.stderr.write(pr.stderr.decode("utf-8", "replace")[-3000:])
        raise SystemExit(f"worker {mode} rc={pr.returncode}")
    return json.loads(Path(out_json).read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(AGENT / "mesures" / "palier2_flags.json"))
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--mode", choices=["ref", "acc"], default="ref")
    ap.add_argument("--ckpt-in", default="")
    ap.add_argument("--ckpt-out", default="")
    args = ap.parse_args()
    if args.worker:
        res = worker(args.mode, args.steps, args.ckpt_in, args.ckpt_out)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    wdir = AGENT / "work" / "palier2_flags"
    wdir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    ref = run_worker_sub("ref", args.steps, "", "", str(wdir / "ref.json"))
    acc = run_worker_sub("acc", args.steps, "", str(wdir / "acc_ckpt.pt"), str(wdir / "acc.json"))
    keys = ("ce", "kd", "loss", "grad_norm")
    res = {
        "steps": args.steps,
        "ref": ref, "acc": acc,
        "identite": {
            "ce_kd_loss_gnorm_egaux": all(
                all(ref["rows"][i][k] == acc["rows"][i][k] for k in keys)
                for i in range(min(len(ref["rows"]), len(acc["rows"])))),
            "hash_modele_egal": ref["hash_modele"] == acc["hash_modele"],
            "hash_teacher_egal": ref["hash_teacher"] == acc["hash_teacher"],
            "hash_opt_egal": ref["hash_opt"] == acc["hash_opt"],
            "hash_ema_egal": ref["hash_ema"] == acc["hash_ema"],
        },
        "gain_wall_boucle": ref["loop_wall_s"] / acc["loop_wall_s"],
        "gain_cpu_boucle": ref["loop_cpu_s"] / acc["loop_cpu_s"],
        "reprise": {},
    }
    for mode, run in (("ref", ref), ("acc", acc)):
        one = run_worker_sub(mode, 1, "", str(wdir / f"{mode}_1.pt"), str(wdir / f"{mode}_1.json"))
        two = run_worker_sub(mode, 1, str(wdir / f"{mode}_1.pt"), "", str(wdir / f"{mode}_2.json"))
        last = run["rows"][-1]
        last2 = two["rows"][-1]
        res["reprise"][mode] = {
            "loss_egale": all(last[k] == last2[k] for k in keys),
            "hash_modele_egal": run["hash_modele"] == two["hash_modele"],
            "hash_teacher_egal": run["hash_teacher"] == two["hash_teacher"],
            "hash_opt_egal": run["hash_opt"] == two["hash_opt"],
            "etape1_s": one["total_wall_s"], "etape2_s": two["total_wall_s"],
        }
    res["secondes_total"] = time.time() - t_all
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"identite": res["identite"], "reprise": res["reprise"],
                      "gain_wall_boucle": res["gain_wall_boucle"],
                      "gain_cpu_boucle": res["gain_cpu_boucle"],
                      "ref_ms": ref["ms_pas_wall"], "acc_ms": acc["ms_pas_wall"],
                      "ref_ms_cpu": ref["ms_pas_cpu"], "acc_ms_cpu": acc["ms_pas_cpu"],
                      "secondes_total": res["secondes_total"]}, ensure_ascii=False, indent=2))
    return 0 if all(res["identite"].values()) and all(
        all(v for k, v in r.items() if k.startswith(("loss", "hash")))
        for r in res["reprise"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
