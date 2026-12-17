"""Mesure avant/apres : blocs alternes A/B (meme processus, 1 thread), RSS, CPU, disque."""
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
    ap.add_argument("--blocs", type=int, default=4)
    ap.add_argument("--pas-par-bloc", type=int, default=10)
    ap.add_argument("--eval-val-windows", type=int, default=512)
    ap.add_argument("--sortie", default=str(AGENT / "mesures" / "avant_apres.json"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    out_path = Path(args.sortie)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    cfg = p101.make_cfg(0)
    data = p101.TokenizedCorpus.load(EXEC / "work" / "e10_tok.pt")
    flux = acc.FluxLots(data, 8, 128)

    # Deux etats independants, meme depart, memes pas 1..N
    modes = {
        "ref": {"model": charger(cfg), "actif": False, "step": 0, "rows": [], "rss": 0.0},
        "acc": {"model": charger(cfg), "actif": True, "step": 0, "rows": [], "rss": 0.0},
    }
    for st in modes.values():
        st["opt"] = torch.optim.AdamW(st["model"].parameters(), lr=cfg.lr,
                                      weight_decay=cfg.weight_decay)
        st["model"].train()
        if st["actif"]:
            acc.activer_modele(st["model"])
    # echauffement 2 pas chacun (hors mesures), memes pas
    for nom in ("ref", "acc"):
        st = modes[nom]
        for _ in range(2):
            st["step"] += 1
            s = st["step"]
            if st["actif"]:
                x, y, _ = flux.lot(s, seed=0)
            else:
                x, y, _ = p101.token_batch(data, 8, 128, s, seed=0)
            st["opt"].zero_grad(set_to_none=True)
            logits = st["model"](x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(st["model"].parameters(), 1.0)
            st["opt"].step()

    # Sequence alternee equilibree ABBA par tour
    ordre = []
    for b in range(args.blocs):
        ordre.extend(["ref", "acc"] if b % 2 == 0 else ["acc", "ref"])
    pic = acc.PicRSS("avant_apres").start()
    blocs_res = []
    for b, nom in enumerate(ordre):
        st = modes[nom]
        rss_avant = acc.rss_gib()
        t_bloc = time.perf_counter()
        c_bloc = time.process_time()
        for _ in range(args.pas_par_bloc):
            st["step"] += 1
            s = st["step"]
            t0 = time.perf_counter()
            c0 = time.process_time()
            if st["actif"]:
                x, y, _ = flux.lot(s, seed=0)
            else:
                x, y, _ = p101.token_batch(data, 8, 128, s, seed=0)
            st["opt"].zero_grad(set_to_none=True)
            logits = st["model"](x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(st["model"].parameters(), 1.0))
            st["opt"].step()
            st["rows"].append({
                "mode": nom, "pas": s, "ms_wall": (time.perf_counter() - t0) * 1000,
                "ms_cpu": (time.process_time() - c0) * 1000,
                "perte": float(loss.detach()), "gnorm": gnorm,
            })
        dt = time.perf_counter() - t_bloc
        dc = time.process_time() - c_bloc
        rss_apres = acc.rss_gib()
        if rss_apres > st["rss"]:
            st["rss"] = rss_apres
        blocs_res.append({"bloc": b + 1, "mode": nom, "s_wall": dt, "s_cpu": dc,
                          "rss_avant_gib": rss_avant, "rss_apres_gib": rss_apres})
        print(f"bloc {b+1} {nom}: {dt/args.pas_par_bloc*1000:.1f} ms/pas wall, "
              f"{dc/args.pas_par_bloc*1000:.1f} ms/pas cpu, RSS {rss_apres:.3f} GiB",
              flush=True)
    peak = pic.stop()

    def stats(nom):
        rows = modes[nom]["rows"]
        w = sorted(r["ms_wall"] for r in rows)
        c = sorted(r["ms_cpu"] for r in rows)
        med = lambda v: v[len(v) // 2]
        mean = lambda v: sum(v) / len(v)
        return {
            "pas": len(rows),
            "s_total_wall": sum(w) / 1000, "s_total_cpu": sum(c) / 1000,
            "ms_pas_median_wall": med(w), "ms_pas_moyen_wall": mean(w),
            "ms_pas_median_cpu": med(c), "ms_pas_moyen_cpu": mean(c),
            "ms_pas_min_wall": w[0], "ms_pas_max_wall": w[-1],
            "rss_pic_bloc_gib": modes[nom]["rss"],
            "hash_modele": acc.hash_etat(modes[nom]["model"]),
            "hash_opt": acc.hash_structure(modes[nom]["opt"].state_dict()),
            "pertes": [r["perte"] for r in rows],
        }

    s_ref, s_acc = stats("ref"), stats("acc")
    res = {
        "protocole": {"blocs": args.blocs, "pas_par_bloc": args.pas_par_bloc,
                      "pas_mesures_par_mode": args.blocs * args.pas_par_bloc,
                      "ordre": ordre, "echauffement_pas": 2, "threads": 1,
                      "recette": {"lot": 8, "seq": 128, "lr": cfg.lr, "wd": cfg.weight_decay,
                                  "clip": 1.0}},
        "ref": s_ref, "acc": s_acc,
        "blocs": blocs_res,
        "identite": {
            "pertes_egales": bool(s_ref["pertes"] == s_acc["pertes"]),
            "hash_modele_egal": bool(s_ref["hash_modele"] == s_acc["hash_modele"]),
            "hash_opt_egal": bool(s_ref["hash_opt"] == s_acc["hash_opt"]),
        },
        "acceleration": {
            "wall_median": s_ref["ms_pas_median_wall"] / s_acc["ms_pas_median_wall"],
            "wall_total": s_ref["s_total_wall"] / s_acc["s_total_wall"],
            "cpu_median": s_ref["ms_pas_median_cpu"] / s_acc["ms_pas_median_cpu"],
            "cpu_total": s_ref["s_total_cpu"] / s_acc["s_total_cpu"],
        },
        "rss_pic_processus_gib": peak,
        "garde_gib": 5.80,
    }
    print("identite:", res["identite"], "acceleration:", res["acceleration"], flush=True)

    # Eval 512 fenetres : reference vs couche (cache chaud et froid)
    m_ref = modes["ref"]["model"]
    m_acc = modes["acc"]["model"]
    m_ref.eval()
    m_acc.eval()
    eval_res = {}
    t0 = time.perf_counter()
    v_ref = p101.evaluate_val_batched(m_ref, data, max_windows=args.eval_val_windows,
                                      batch_size=32)
    t_ref = time.perf_counter() - t0
    cache = {}
    t0 = time.perf_counter()
    v_acc_cold = acc.evaluer_val(m_acc, data, max_windows=args.eval_val_windows,
                                 batch_size=32, cache=cache)
    t_cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    v_acc_warm = acc.evaluer_val(m_acc, data, max_windows=args.eval_val_windows,
                                 batch_size=32, cache=cache)
    t_warm = time.perf_counter() - t0
    eval_res = {
        "fenetres": args.eval_val_windows,
        "ref_secondes": t_ref, "ref_val_loss": v_ref["val_loss"],
        "acc_froid_secondes": t_cold, "acc_chaud_secondes": t_warm,
        "acc_val_loss": v_acc_warm["val_loss"],
        "metriques_egales": bool(v_ref["val_loss"] == v_acc_warm["val_loss"]
                                 and v_ref["val_bpc"] == v_acc_warm["val_bpc"]),
        "acceleration_eval_chaud": t_ref / t_warm,
    }
    res["evaluation"] = eval_res
    print("eval:", eval_res, flush=True)

    # Disque : checkpoints finaux des deux modes + sorties
    ckdir = AGENT / "work" / "avant_apres"
    ckdir.mkdir(parents=True, exist_ok=True)
    disk = {}
    for nom in ("ref", "acc"):
        st = modes[nom]
        p = ckdir / f"ckpt_{nom}.pt"
        t0 = time.perf_counter()
        acc.sauver_atomique({"model": st["model"].state_dict(),
                             "opt": st["opt"].state_dict(), "step": st["step"]},
                            p)
        disk[nom] = {"checkpoint_octets": p.stat().st_size,
                     "checkpoint_save_ms": (time.perf_counter() - t0) * 1000}
    disk["corpus_octets"] = (EXEC / "work" / "e10_tok.pt").stat().st_size
    res["disque"] = disk
    res["secondes_total"] = time.time() - t_all
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = out_path.with_name("avant_apres_pas.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["mode", "pas", "ms_wall", "ms_cpu", "perte", "gnorm"])
        wr.writeheader()
        for nom in ("ref", "acc"):
            for r in modes[nom]["rows"]:
                wr.writerow(r)
    print(f"[avant_apres] ecrit {out_path} et {csv_path} en {res['secondes_total']:.1f}s",
          flush=True)


if __name__ == "__main__":
    main()
