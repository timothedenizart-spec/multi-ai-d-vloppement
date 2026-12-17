"""Reference mesuree sur ce PC : ventilation par partie, run socle 50 pas, eval, checkpoint."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
EXEC = AGENT.parent / "etape10-exec"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXEC / "src"))
import accelerateur as acc  # noqa: E402

spec = importlib.util.spec_from_file_location("palier101", EXEC / "src" / "palier101.py")
p101 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p101)


def charger(cfg):
    payload = torch.load(EXEC / "work" / "base" / "base_s0.pt", map_location="cpu",
                         weights_only=False)
    m = p101.build_model(cfg)
    m.load_state_dict(payload["model"], strict=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--ventilation-pas", type=int, default=12)
    ap.add_argument("--eval-val-windows", type=int, default=512)
    ap.add_argument("--accelere", action="store_true")
    ap.add_argument("--sortie", default=str(AGENT / "mesures" / "reference.json"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    out_path = Path(args.sortie)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    cfg = p101.make_cfg(0)
    data = p101.TokenizedCorpus.load(EXEC / "work" / "e10_tok.pt")
    flux = acc.FluxLots(data, 8, 128) if args.accelere else None

    def prendre_lot(step):
        if flux is not None:
            return flux.lot(step, seed=0)
        return p101.token_batch(data, 8, 128, step, seed=0)

    res: dict = {
        "variante": "accelerateur" if args.accelere else "reference",
        "machine": {"cpu_logiques": os.cpu_count(),
                    "threads_torch": torch.get_num_threads(),
                    "torch": torch.__version__},
        "recette": {"lot": cfg.batch_size, "seq": cfg.seq_len, "lr": cfg.lr,
                    "wd": cfg.weight_decay, "clip": cfg.grad_clip,
                    "optimiseur": "AdamW", "graine": 0, "pas": args.steps},
    }

    # --- ventilation d'un pas (modele + optimiseur neufs, 2 pas d'echauffement) ---
    model = charger(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if args.accelere:
        acc.activer_modele(model)
    model.train()
    for step in range(1, 3):
        x, y, _ = prendre_lot(step)
        opt.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    parts = {"lot": [], "zero_grad": [], "avant": [], "perte": [], "arriere": [],
             "clip": [], "optimiseur": [], "total": []}
    for step in range(3, 3 + args.ventilation_pas):
        t = time.perf_counter()
        x, y, _ = prendre_lot(step)
        t_lot = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        t_zg = time.perf_counter()
        logits = model(x)["logits"]
        t_av = time.perf_counter()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        t_pe = time.perf_counter()
        loss.backward()
        t_ar = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        t_cl = time.perf_counter()
        opt.step()
        t_op = time.perf_counter()
        parts["lot"].append((t_lot - t) * 1000)
        parts["zero_grad"].append((t_zg - t_lot) * 1000)
        parts["avant"].append((t_av - t_zg) * 1000)
        parts["perte"].append((t_pe - t_av) * 1000)
        parts["arriere"].append((t_ar - t_pe) * 1000)
        parts["clip"].append((t_cl - t_ar) * 1000)
        parts["optimiseur"].append((t_op - t_cl) * 1000)
        parts["total"].append((t_op - t) * 1000)
    vent = {k: {"median_ms": sorted(v)[len(v) // 2], "moyenne_ms": sum(v) / len(v),
                "min_ms": min(v), "max_ms": max(v)} for k, v in parts.items()}
    res["ventilation_pas"] = {"nb_pas": args.ventilation_pas, "parties": vent}
    csv_path = out_path.with_name(out_path.stem + "_ventilation.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["partie", "median_ms", "moyenne_ms", "min_ms", "max_ms"])
        wr.writeheader()
        for k, v in vent.items():
            wr.writerow({"partie": k, **{f"{n}_ms": v[f"{n}_ms"] for n in
                                        ("median", "moyenne", "min", "max")}})
    print("ventilation (median ms):", {k: round(v["median_ms"], 2) for k, v in vent.items()},
          flush=True)

    # --- run de reference complet (sans checkpoint intermediaire) ---
    model2 = charger(cfg)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if args.accelere:
        acc.activer_modele(model2)
    model2.train()
    pic = acc.PicRSS("reference").start()
    losses, wall, cpu = [], [], []
    for step in range(1, args.steps + 1):
        t = time.perf_counter()
        c = time.process_time()
        x, y, _ = prendre_lot(step)
        opt2.zero_grad(set_to_none=True)
        logits = model2(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model2.parameters(), 1.0))
        opt2.step()
        wall.append(time.perf_counter() - t)
        cpu.append(time.process_time() - c)
        losses.append(float(loss.detach()))
    peak = pic.stop()
    run = {
        "pas": args.steps,
        "total_s": sum(wall),
        "s_par_pas_median": sorted(wall)[len(wall) // 2],
        "s_par_pas_moyen": sum(wall) / len(wall),
        "cpu_s_total": sum(cpu),
        "cpu_s_par_pas_median": sorted(cpu)[len(cpu) // 2],
        "rss_pic_gib": peak,
        "rss_fin_gib": acc.rss_gib(),
        "hash_modele": acc.hash_etat(model2),
        "perte_debut": losses[0], "perte_fin": losses[-1],
        "pertes": losses,
        "ms_par_pas": [v * 1000 for v in wall],
    }
    res["run_reference"] = run
    print(f"run {args.steps} pas: total {run['total_s']:.1f}s "
          f"median {run['s_par_pas_median']*1000:.1f} ms/pas pic RSS {peak:.3f} GiB",
          flush=True)

    # --- cout checkpoint (sauvegarde atomique + relecture) ---
    ckpt_dir = AGENT / "work" / "ref"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "ckpt_mesure.pt"
    obj = {"model": model2.state_dict(), "opt": opt2.state_dict(),
           "step": args.steps, "seed": 0}
    saves, loads = [], []
    size = 0
    for _ in range(3):
        t = time.perf_counter()
        acc.sauver_atomique(obj, ckpt_path)
        saves.append((time.perf_counter() - t) * 1000)
        size = ckpt_path.stat().st_size
        t = time.perf_counter()
        _ = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        loads.append((time.perf_counter() - t) * 1000)
    res["checkpoint"] = {
        "save_ms": saves, "load_ms": loads, "octets": size,
        "save_ms_median": sorted(saves)[1], "load_ms_median": sorted(loads)[1],
        "disque_libre_go": __import__("shutil").disk_usage(AGENT).free / 1e9,
    }
    print("checkpoint:", res["checkpoint"]["save_ms_median"], "ms save",
          res["checkpoint"]["load_ms_median"], "ms load", size, "octets", flush=True)

    # --- cout construction fenetres val + eval 512 fenetres ---
    model2.eval()
    t0 = time.perf_counter()
    v_ref = p101.evaluate_val_batched(model2, data, max_windows=args.eval_val_windows,
                                      batch_size=32)
    t_eval = time.perf_counter() - t0
    cache = {}
    t0 = time.perf_counter()
    acc.evaluer_val(model2, data, max_windows=args.eval_val_windows, batch_size=32, cache=cache)
    t_froid = time.perf_counter() - t0
    t0 = time.perf_counter()
    acc.evaluer_val(model2, data, max_windows=args.eval_val_windows, batch_size=32, cache=cache)
    t_chaud = time.perf_counter() - t0
    res["evaluation"] = {
        "fenetres": args.eval_val_windows,
        "val_loss": v_ref["val_loss"], "val_bpc": v_ref["val_bpc"],
        "secondes_ref": t_eval,
        "secondes_couche_froid": t_froid,
        "secondes_couche_chaud_cache": t_chaud,
        "construction_fenetres_estimee_s": max(0.0, t_froid - t_chaud),
    }
    print("eval 512 fenetres:", round(t_eval, 2), "s ref; couche",
          round(t_froid, 2), "s froid /", round(t_chaud, 2), "s chaud", flush=True)

    # --- disque ---
    disque = {
        "corpus_e10_tok_octets": (EXEC / "work" / "e10_tok.pt").stat().st_size,
        "poids_base_s0_octets": (EXEC / "work" / "base" / "base_s0.pt").stat().st_size,
        "checkpoint_octets": size,
        "total_ecrit_mesures_octets": out_path.stat().st_size if out_path.exists() else 0,
    }
    res["disque"] = disque
    res["secondes_total"] = time.time() - t_all
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[reference] ecrit {out_path} en {res['secondes_total']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
