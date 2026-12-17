"""Verification independante de la couche accelerateur-exec (branche 875d6b5).

Compare le chemin d'origine (vendor/socle_e1 intact) au chemin active par
drapeau (accelerateur.py) sur des pas reels du socle 10.1 : identite bit a bit
des pertes, normes de gradient, poids, etat optimiseur, gradients ; reprise ;
variantes lr/wd ; lots ; DeltaNet/CTM isoles ; evaluations ; mesure ABBA.

Usage (depuis agents/accelerateur-verif) :
    python scripts/verif_exec.py --out mesures/exec.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F
import psutil

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
WT = AGENT.parents[1]
EXEC_AGENT = Path(os.environ.get("ACCEL_EXEC_ROOT", str(WT / "agents" / "accelerateur-exec")))
ETAPE = EXEC_AGENT.parent / "etape10-exec"
sys.path.insert(0, str(EXEC_AGENT / "src"))
sys.path.insert(0, str(ETAPE / "src"))
sys.path.insert(0, str(ETAPE / "vendor" / "socle_e1"))

import importlib.util  # noqa: E402

import accelerateur as acc  # noqa: E402
from pulse.memory import DeltaNetMemory  # noqa: E402
from pulse.ctm import CTMCore  # noqa: E402

spec = importlib.util.spec_from_file_location("palier101", ETAPE / "src" / "palier101.py")
p101 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p101)


def tb(t: torch.Tensor) -> bytes:
    return t.detach().contiguous().cpu().numpy().tobytes()


def hash_state(sd_or_model) -> str:
    sd = sd_or_model.state_dict() if hasattr(sd_or_model, "state_dict") else sd_or_model
    h = hashlib.sha256()
    for k in sorted(sd):
        v = sd[k]
        if torch.is_tensor(v):
            h.update(k.encode())
            h.update(str(tuple(v.shape)).encode())
            h.update(str(v.dtype).encode())
            h.update(tb(v))
    return h.hexdigest()


def hash_obj(o, path: str, h: hashlib._Hash) -> None:
    if torch.is_tensor(o):
        h.update(path.encode())
        h.update(str(tuple(o.shape)).encode())
        h.update(str(o.dtype).encode())
        h.update(tb(o))
    elif isinstance(o, dict):
        for k in sorted(o, key=str):
            hash_obj(o[k], path + "/" + str(k), h)
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            hash_obj(v, path + f"/{i}", h)
    else:
        h.update(path.encode())
        h.update(repr(o).encode())


def hash_opt(opt) -> str:
    h = hashlib.sha256()
    hash_obj(opt.state_dict(), "opt", h)
    return h.hexdigest()


def hash_grads(model) -> tuple[str, dict]:
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    h = hashlib.sha256()
    hash_obj(grads, "grads", h)
    return h.hexdigest(), grads


def clone_state(model) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def charger_base():
    payload = torch.load(ETAPE / "work" / "base" / "base_s0.pt", map_location="cpu", weights_only=False)
    return payload["model"]


def nouveau_modele(base_state):
    cfg = p101.make_cfg(0)
    m = p101.build_model(cfg)
    m.load_state_dict(base_state, strict=True)
    return m, cfg


def entrainer(steps: int, *, actif: bool, base_state, data, seed: int = 0,
              lr: float = 3e-3, wd: float = 0.01, debut: int = 1,
              checkpoint_at: int | None = None, checkpoint_path: Path | None = None,
              resume: dict | None = None) -> dict:
    cfg = p101.make_cfg(seed)
    model, _ = nouveau_modele(base_state)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    flux = acc.FluxLots(data, cfg.batch_size, cfg.seq_len) if actif else None
    if actif:
        acc.activer_modele(model)
    if resume is not None:
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["opt"])
        debut = int(resume["step"]) + 1
    model.train()
    losses, gnorms, wall, cpu, snaps = [], [], [], [], []
    for step in range(debut, debut + steps):
        t0 = time.perf_counter(); c0 = time.process_time()
        if actif:
            x, y, _ = flux.lot(step, seed=seed)
        else:
            x, y, _ = p101.token_batch(data, cfg.batch_size, cfg.seq_len, step, seed=seed)
        opt.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
        opt.step()
        wall.append(time.perf_counter() - t0)
        cpu.append(time.process_time() - c0)
        losses.append(float(loss.detach()))
        gnorms.append(gnorm)
        snaps.append(hash_state(model))
        if checkpoint_at is not None and step == checkpoint_at and checkpoint_path is not None:
            acc.sauver_atomique({"model": model.state_dict(), "opt": opt.state_dict(),
                                 "step": step, "seed": seed}, checkpoint_path)
    hg, grads = hash_grads(model)
    return {
        "model": model, "opt": opt,
        "losses": losses, "gnorms": gnorms,
        "loss_hex": [x.hex() for x in losses],
        "gnorm_hex": [x.hex() for x in gnorms],
        "snaps": snaps, "wall": wall, "cpu": cpu,
        "hash_modele": hash_state(model), "hash_opt": hash_opt(opt),
        "hash_grads": hg,
        "step_final": debut + steps - 1,
    }


def check_lots(data: dict) -> dict:
    tests = []
    ok_all = True
    for seed, batch, seq in ((0, 8, 128), (3, 8, 128), (0, 1, 128), (0, 64, 128), (2, 8, 64)):
        flux = acc.FluxLots(data, batch, seq)
        steps = list(range(1, 21)) + [500, 2800]
        ok = True
        for s in steps:
            xr, yr, ylr = p101.token_batch(data, batch, seq, s, seed=seed)
            xa, ya, yla = flux.lot(s, seed=seed)
            ok &= torch.equal(xr, xa) and torch.equal(yr, ya) and torch.equal(ylr, yla)
        tests.append({"seed": seed, "batch": batch, "seq": seq, "steps": steps, "egal": bool(ok)})
        ok_all &= ok
    return {"tout_egal": bool(ok_all), "cas": tests}


def check_delta() -> dict:
    cas = [(1, 1, 48, 2, 0), (1, 128, 48, 2, 1), (2, 7, 48, 2, 1),
           (8, 128, 48, 2, 1), (4, 33, 64, 4, 0), (8, 128, 96, 4, 1),
           (3, 5, 16, 1, 0)]
    rows = []
    for i, (b, L, d, heads, shift) in enumerate(cas):
        torch.manual_seed(100 + i)
        m_ref = DeltaNetMemory(d_model=d, n_heads=heads, key_shift=shift)
        m_acc = DeltaNetMemory(d_model=d, n_heads=heads, key_shift=shift)
        m_acc.load_state_dict(m_ref.state_dict())
        m_acc.forward = types.MethodType(acc.delta_forward_accel, m_acc)
        x0 = torch.randn(b, L, d, generator=torch.Generator().manual_seed(200 + i))
        g = torch.randn(b, L, d, generator=torch.Generator().manual_seed(300 + i))
        xr = x0.clone().requires_grad_(True)
        xa = x0.clone().requires_grad_(True)
        out_r = m_ref(xr)["out"]; out_r.backward(g)
        out_a = m_acc(xa)["out"]; out_a.backward(g)
        pr = [p.grad.detach().clone() for p in m_ref.parameters()]
        pa = [p.grad.detach().clone() for p in m_acc.parameters()]
        # return_state=True doit deleguer au chemin d'origine
        with torch.no_grad():
            rs_r = m_ref(x0, return_state=True)
            rs_a = m_acc(x0, return_state=True)
        rs_eq = all(torch.equal(rs_r[k], rs_a[k]) for k in rs_r)
        row = {
            "b": b, "L": L, "d": d, "heads": heads, "key_shift": shift,
            "sortie_egale": bool(torch.equal(out_r, out_a)),
            "grad_x_egal": bool(torch.equal(xr.grad, xa.grad)),
            "grads_params_egaux": bool(all(torch.equal(a, b_) for a, b_ in zip(pr, pa))),
            "return_state_egal": bool(rs_eq),
            "max_diff_sortie": float((out_r.detach() - out_a.detach()).abs().max()),
        }
        rows.append(row)
    return {"cas": rows, "tout_egal": all(r["sortie_egale"] and r["grad_x_egal"]
                                           and r["grads_params_egaux"] and r["return_state_egal"]
                                           for r in rows)}


def check_ctm() -> dict:
    rows = []
    torch.manual_seed(7)
    for d, ticks, b, L, use_sync in ((48, 4, 2, 17, True), (32, 2, 1, 5, False), (48, 1, 3, 4, True)):
        c_ref = CTMCore(d_model=d, n_ticks=ticks, window=4, vocab_size=1024)
        c_acc = CTMCore(d_model=d, n_ticks=ticks, window=4, vocab_size=1024)
        c_acc.load_state_dict(c_ref.state_dict())
        c_acc.forward = types.MethodType(acc.ctm_forward_accel, c_acc)
        x = torch.randn(b, L, d, generator=torch.Generator().manual_seed(11))
        with torch.no_grad():
            r = c_ref(x, use_sync=use_sync)
            a = c_acc(x, use_sync=use_sync)
            rs_r = c_ref(x, return_states=True, use_sync=use_sync)
            rs_a = c_acc(x, return_states=True, use_sync=use_sync)
        eq_keys = set(r) == set(a)
        eq = eq_keys and all(torch.equal(r[k], a[k]) for k in r)
        rs_eq = set(rs_r) == set(rs_a) and all(torch.equal(rs_r[k], rs_a[k]) for k in rs_r)
        rows.append({"d": d, "ticks": ticks, "b": b, "L": L, "use_sync": use_sync,
                     "cles_egales": bool(eq_keys), "sorties_egales": bool(eq),
                     "return_states_egal": bool(rs_eq)})
    return {"cas": rows, "tout_egal": all(r["cles_egales"] and r["sorties_egales"]
                                          and r["return_states_egal"] for r in rows)}


def check_abba(base_state, data, blocs: int, pas_par_bloc: int) -> dict:
    cfg = p101.make_cfg(0)
    modes = {}
    for nom, actif in (("ref", False), ("acc", True)):
        m, _ = nouveau_modele(base_state)
        opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        m.train()
        if actif:
            acc.activer_modele(m)
        modes[nom] = {"model": m, "opt": opt, "actif": actif, "step": 0,
                      "rows": [], "flux": acc.FluxLots(data, cfg.batch_size, cfg.seq_len) if actif else None}
    # echauffement 2 pas chacun
    for nom in ("ref", "acc"):
        st = modes[nom]
        for _ in range(2):
            st["step"] += 1
            x, y, _ = (st["flux"].lot(st["step"], seed=0) if st["actif"]
                       else p101.token_batch(data, cfg.batch_size, cfg.seq_len, st["step"], seed=0))
            st["opt"].zero_grad(set_to_none=True)
            loss = F.cross_entropy(st["model"](x)["logits"].reshape(-1, 1024), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(st["model"].parameters(), 1.0)
            st["opt"].step()
    ordre = []
    for b in range(blocs):
        ordre.extend(["ref", "acc"] if b % 2 == 0 else ["acc", "ref"])
    blocs_res = []
    proc = psutil.Process()
    for b, nom in enumerate(ordre):
        st = modes[nom]
        rss0 = proc.memory_info().rss / 1024**3
        tb0 = time.perf_counter(); tc0 = time.process_time()
        for _ in range(pas_par_bloc):
            st["step"] += 1
            t0 = time.perf_counter(); c0 = time.process_time()
            x, y, _ = (st["flux"].lot(st["step"], seed=0) if st["actif"]
                       else p101.token_batch(data, cfg.batch_size, cfg.seq_len, st["step"], seed=0))
            st["opt"].zero_grad(set_to_none=True)
            logits = st["model"](x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(st["model"].parameters(), 1.0))
            st["opt"].step()
            st["rows"].append({"pas": st["step"], "ms_wall": (time.perf_counter() - t0) * 1000,
                               "ms_cpu": (time.process_time() - c0) * 1000,
                               "perte": float(loss.detach()), "gnorm": gn})
        tt = time.perf_counter() - tb0; tcc = time.process_time() - tc0
        rss1 = proc.memory_info().rss / 1024**3
        blocs_res.append({"bloc": b + 1, "mode": nom, "s_wall": tt, "s_cpu": tcc,
                          "ms_pas_wall": tt / pas_par_bloc * 1000,
                          "ms_pas_cpu": tcc / pas_par_bloc * 1000,
                          "rss_avant_gib": rss0, "rss_apres_gib": rss1})
        print(f"[ABBA] bloc {b+1} {nom}: {tt/pas_par_bloc*1000:.1f} ms wall "
              f"{tcc/pas_par_bloc*1000:.1f} ms cpu RSS {rss1:.3f} GiB", flush=True)

    def stats(nom):
        rows = modes[nom]["rows"]
        w = sorted(r["ms_wall"] for r in rows)
        c = sorted(r["ms_cpu"] for r in rows)
        med = lambda v: v[len(v) // 2] if len(v) % 2 else (v[len(v)//2 - 1] + v[len(v)//2]) / 2
        return {
            "pas": len(rows),
            "total_wall_s": sum(w) / 1000, "total_cpu_s": sum(c) / 1000,
            "med_wall_ms": med(w), "med_cpu_ms": med(c),
            "moy_wall_ms": sum(w) / len(w), "moy_cpu_ms": sum(c) / len(c),
            "min_wall_ms": w[0], "max_wall_ms": w[-1],
            "hash_modele": hash_state(modes[nom]["model"]),
            "hash_opt": hash_opt(modes[nom]["opt"]),
            "pertes": [r["perte"] for r in rows],
            "gnorms": [r["gnorm"] for r in rows],
        }
    sr, sa = stats("ref"), stats("acc")
    # garder les modeles pour eval
    mi = proc.memory_info()
    peak = getattr(mi, "peak_wset", mi.rss) / 1024**3
    return {
        "blocs_demandes": blocs, "pas_par_bloc": pas_par_bloc, "ordre": ordre,
        "ref": sr, "acc": sa, "blocs": blocs_res,
        "identite": {
            "pertes_egales": sr["pertes"] == sa["pertes"],
            "gnorms_egaux": sr["gnorms"] == sa["gnorms"],
            "hash_modele_egal": sr["hash_modele"] == sa["hash_modele"],
            "hash_opt_egal": sr["hash_opt"] == sa["hash_opt"],
        },
        "accelerations": {
            "wall_median": sr["med_wall_ms"] / sa["med_wall_ms"],
            "wall_total": sr["total_wall_s"] / sa["total_wall_s"],
            "cpu_median": sr["med_cpu_ms"] / sa["med_cpu_ms"],
            "cpu_total": sr["total_cpu_s"] / sa["total_cpu_s"],
        },
        "rss_pic_processus_gib": peak,
        "modeles": {k: v["model"] for k, v in modes.items()},
    }


def check_eval(final_state, data, windows: int, full_val: bool) -> dict:
    cfg = p101.make_cfg(0)
    m_ref, _ = nouveau_modele(final_state)
    m_acc, _ = nouveau_modele(final_state)
    acc.activer_modele(m_acc)
    m_ref.eval(); m_acc.eval()
    out = {"val_fenetres_demandees": windows}
    t0 = time.perf_counter()
    v_ref = p101.evaluate_val_batched(m_ref, data, max_windows=None if full_val else windows, batch_size=32)
    t_ref = time.perf_counter() - t0
    cache = {}
    t0 = time.perf_counter()
    v_cold = acc.evaluer_val(m_acc, data, max_windows=None if full_val else windows,
                             batch_size=32, cache=cache)
    t_cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    v_warm = acc.evaluer_val(m_acc, data, max_windows=None if full_val else windows,
                             batch_size=32, cache=cache)
    t_warm = time.perf_counter() - t0
    keys = ("val_loss", "val_bpc", "val_tokens", "val_chars", "windows")
    eq = all(v_ref[k] == v_cold[k] == v_warm[k] for k in keys)
    out["val"] = {
        "ref": {k: v_ref[k] for k in keys}, "acc_froid": {k: v_cold[k] for k in keys},
        "acc_chaud": {k: v_warm[k] for k in keys},
        "egales": bool(eq),
        "s_ref": t_ref, "s_acc_froid": t_cold, "s_acc_chaud": t_warm,
        "s_ref_interne": v_ref["seconds"], "s_acc_chaud_interne": v_warm["seconds"],
        "acceleration_froid": t_ref / t_cold if t_cold else None,
        "acceleration_chaud": t_ref / t_warm if t_warm else None,
    }
    print(f"[eval val] egal={eq} windows={v_ref['windows']} ref={t_ref:.2f}s "
          f"acc_froid={t_cold:.2f}s acc_chaud={t_warm:.2f}s", flush=True)
    tok, _ = p101.load_inputs()
    tl = p101.load_task_labels()
    rows_sets = {"test40": p101.load_test_rows(), "test_large": p101.load_test_large_rows(),
                 "test_ext": p101.load_test_ext_rows()}
    out["phrases"] = {}
    for nom, rows in rows_sets.items():
        t0 = time.perf_counter()
        r = p101.evaluate_phrases_batched(m_ref, tok, rows, batch_size=16, task_labels=tl)
        tr = time.perf_counter() - t0
        t0 = time.perf_counter()
        a = acc.evaluer_phrases(m_acc, tok, rows, batch_size=16, task_labels=tl)
        ta = time.perf_counter() - t0
        eq_p = (r == a)
        out["phrases"][nom] = {"phrases": len(rows), "egales": bool(eq_p),
                               "ref": r, "acc": a, "s_ref": tr, "s_acc": ta,
                               "acceleration": tr / ta if ta else None}
        print(f"[eval {nom}] egal={eq_p} phrases={len(rows)} ref={tr:.2f}s acc={ta:.2f}s", flush=True)
    # cas limites : dernier lot de taille 1 (DeltaLoop b=1)
    v33_ref = p101.evaluate_val_batched(m_ref, data, max_windows=33, batch_size=32)
    v33_acc = acc.evaluer_val(m_acc, data, max_windows=33, batch_size=32)
    rows17 = rows_sets["test_ext"][:17]
    p17_ref = p101.evaluate_phrases_batched(m_ref, tok, rows17, batch_size=16, task_labels=tl)
    p17_acc = acc.evaluer_phrases(m_acc, tok, rows17, batch_size=16, task_labels=tl)
    out["bords_dernier_lot_1"] = {
        "val_33_fenetres_egales": bool(all(v33_ref[k] == v33_acc[k] for k in keys)),
        "val_33_ref": v33_ref["val_loss"], "val_33_acc": v33_acc["val_loss"],
        "phrases_17_egales": bool(p17_ref == p17_acc),
        "phrases_17_ref_bpc": p17_ref["test_bpc"],
        "phrases_17_acc_bpc": p17_acc["test_bpc"],
    }
    print("[eval bords]", out["bords_dernier_lot_1"], flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(AGENT / "mesures" / "exec.json"))
    ap.add_argument("--steps-identite", type=int, default=20)
    ap.add_argument("--abba-blocs", type=int, default=4)
    ap.add_argument("--abba-pas", type=int, default=10)
    ap.add_argument("--eval-windows", type=int, default=512)
    ap.add_argument("--full-val", action="store_true")
    ap.add_argument("--skip-abba", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    t_all = time.time()
    res: dict = {"machine": {"python": sys.version.split()[0], "torch": torch.__version__,
                             "threads": torch.get_num_threads(), "cpu_count": os.cpu_count(),
                             "ram_total_bytes": psutil.virtual_memory().total,
                             "ram_available_bytes": psutil.virtual_memory().available}}
    data = p101.TokenizedCorpus.load(ETAPE / "work" / "e10_tok.pt")
    base_state = charger_base()
    res["lots"] = check_lots(data)
    print("[lots]", res["lots"]["tout_egal"], flush=True)
    res["delta_isole"] = check_delta()
    print("[delta isole]", res["delta_isole"]["tout_egal"], flush=True)
    res["ctm_isole"] = check_ctm()
    print("[ctm isole]", res["ctm_isole"]["tout_egal"], flush=True)

    n = args.steps_identite
    ref = entrainer(n, actif=False, base_state=base_state, data=data)
    ac = entrainer(n, actif=True, base_state=base_state, data=data)
    res["identite"] = {
        "pas": n,
        "pertes_egales": ref["losses"] == ac["losses"],
        "gnorms_egaux": ref["gnorms"] == ac["gnorms"],
        "hash_snapshots_egaux": ref["snaps"] == ac["snaps"],
        "hash_modele_egal": ref["hash_modele"] == ac["hash_modele"],
        "hash_opt_egal": ref["hash_opt"] == ac["hash_opt"],
        "hash_grads_egal": ref["hash_grads"] == ac["hash_grads"],
        "hash_modele": ref["hash_modele"], "hash_opt": ref["hash_opt"],
        "hash_grads": ref["hash_grads"],
        "premiere_perte": ref["losses"][0], "derniere_perte": ref["losses"][-1],
        "pertes_hex": ref["loss_hex"],
        "ms_ref_median": sorted(ref["wall"])[len(ref["wall"]) // 2] * 1000,
        "ms_acc_median": sorted(ac["wall"])[len(ac["wall"]) // 2] * 1000,
    }
    ok_id = all(res["identite"][k] for k in ("pertes_egales", "gnorms_egaux",
                                             "hash_snapshots_egaux", "hash_modele_egal",
                                             "hash_opt_egal", "hash_grads_egal"))
    print("[identite]", ok_id, {k: res["identite"][k] for k in res["identite"]
                                if k.startswith(("pertes", "gnorms", "hash_"))}, flush=True)

    # variantes lr / wd=0
    res["variantes"] = {}
    for nom, lr, wd in (("lr_1e-3", 1e-3, 0.01), ("wd_0", 3e-3, 0.0), ("lr_1e-2_wd_0", 1e-2, 0.0)):
        r2 = entrainer(4, actif=False, base_state=base_state, data=data, lr=lr, wd=wd)
        a2 = entrainer(4, actif=True, base_state=base_state, data=data, lr=lr, wd=wd)
        res["variantes"][nom] = {
            "pertes_egales": r2["losses"] == a2["losses"],
            "gnorms_egaux": r2["gnorms"] == a2["gnorms"],
            "hash_modele_egal": r2["hash_modele"] == a2["hash_modele"],
            "hash_opt_egal": r2["hash_opt"] == a2["hash_opt"],
            "hash_grads_egal": r2["hash_grads"] == a2["hash_grads"],
        }
    print("[variantes]", res["variantes"], flush=True)

    # reprise : continu 8 pas vs checkpoint pas 4 repris sur 4 pas, dans les deux sens
    ckdir = AGENT / "work" / "ckpt_verif"
    ckdir.mkdir(parents=True, exist_ok=True)
    ref8 = entrainer(8, actif=False, base_state=base_state, data=data,
                     checkpoint_at=4, checkpoint_path=ckdir / "ref4.pt")
    acc8 = entrainer(8, actif=True, base_state=base_state, data=data,
                     checkpoint_at=4, checkpoint_path=ckdir / "acc4.pt")
    r_ck = torch.load(ckdir / "ref4.pt", map_location="cpu", weights_only=False)
    a_ck = torch.load(ckdir / "acc4.pt", map_location="cpu", weights_only=False)
    h1 = hashlib.sha256(); hash_obj(r_ck["opt"], "ck", h1)
    h2 = hashlib.sha256(); hash_obj(a_ck["opt"], "ck", h2)
    res["reprise"] = {
        "checkpoint_ref_octets": (ckdir / "ref4.pt").stat().st_size,
        "checkpoint_acc_octets": (ckdir / "acc4.pt").stat().st_size,
        "checkpoints_identiques": bool(
            hash_state(r_ck["model"]) == hash_state(a_ck["model"])
            and h1.hexdigest() == h2.hexdigest()
        ),
        "cas": {},
    }
    # Recharger un dict de checkpoint neuf a chaque essai : PyTorch peut partager
    # les tenseurs d'etat de l'optimiseur avec le dict source, qui est alors mute
    # par les pas suivants (artefact de test, pas la couche).
    for nom, actif, ckfile, ref_run in (("ref_depuis_ref", False, "ref4.pt", ref8),
                                       ("ref_depuis_acc", False, "acc4.pt", ref8),
                                       ("acc_depuis_ref", True, "ref4.pt", acc8),
                                       ("acc_depuis_acc", True, "acc4.pt", acc8)):
        ck = torch.load(ckdir / ckfile, map_location="cpu", weights_only=False)
        suite = entrainer(4, actif=actif, base_state=base_state, data=data, resume=ck)
        res["reprise"]["cas"][nom] = {
            "pertes_egales_suite": suite["losses"] == ref_run["losses"][4:],
            "gnorms_egaux_suite": suite["gnorms"] == ref_run["gnorms"][4:],
            "hash_modele_egal": suite["hash_modele"] == ref_run["hash_modele"],
            "hash_opt_egal": suite["hash_opt"] == ref_run["hash_opt"],
            "hash_grads_egal": suite["hash_grads"] == ref_run["hash_grads"],
        }
    print("[reprise]", res["reprise"]["checkpoints_identiques"],
          {k: all(v.values()) for k, v in res["reprise"]["cas"].items()}, flush=True)

    final_state = clone_state(ref["model"])
    if not args.skip_abba:
        ab = check_abba(base_state, data, args.abba_blocs, args.abba_pas)
        modeles = ab.pop("modeles")
        final_state = clone_state(modeles["ref"])
        res["abba"] = ab
    else:
        res["abba"] = None
    if not args.skip_eval:
        res["evaluation"] = check_eval(final_state, data, args.eval_windows, args.full_val)
    mi = psutil.Process().memory_info()
    res["rss_pic_processus_gib"] = getattr(mi, "peak_wset", mi.rss) / 1024**3
    res["secondes_total"] = time.time() - t_all
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[verif_exec] ecrit {out} en {res['secondes_total']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
