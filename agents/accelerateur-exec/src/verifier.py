"""Preuves d'identite bit a bit : modele complet, DeltaNet isole, lots, eval, reprise."""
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


def charger_modele(cfg):
    payload = torch.load(EXEC / "work" / "base" / "base_s0.pt", map_location="cpu",
                         weights_only=False)
    model = p101.build_model(cfg)
    model.load_state_dict(payload["model"], strict=True)
    return model


def entrainer(steps, *, actif: bool, seed: int = 0, checkpoints: set[int] | None = None,
              sauve_prefix: Path | None = None, reprise: dict | None = None):
    """Boucle socle de reference (lot 8, lr 3e-3, AdamW wd 0,01, clip 1,0)."""
    torch.set_num_threads(1)
    cfg = p101.make_cfg(seed)
    model = charger_modele(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    data = p101.TokenizedCorpus.load(EXEC / "work" / "e10_tok.pt")
    flux = acc.FluxLots(data, cfg.batch_size, cfg.seq_len) if actif else None
    if actif:
        acc.activer_modele(model)
    debut = 1
    if reprise is not None:
        model.load_state_dict(reprise["model"])
        opt.load_state_dict(reprise["opt"])
        debut = int(reprise["step"]) + 1
    model.train()
    losses, gnorms, t_wall, t_cpu = [], [], [], []
    pic = acc.PicRSS("verif").start()
    for step in range(debut, debut + steps):
        if actif:
            x, y, _ = flux.lot(step, seed=seed)
        else:
            x, y, _ = p101.token_batch(data, cfg.batch_size, cfg.seq_len, step, seed=seed)
        t0 = time.perf_counter()
        c0 = time.process_time()
        opt.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
        opt.step()
        t_wall.append(time.perf_counter() - t0)
        t_cpu.append(time.process_time() - c0)
        losses.append(float(loss.detach()))
        gnorms.append(gnorm)
        if sauve_prefix is not None and checkpoints and step in checkpoints:
            t0 = time.perf_counter()
            acc.sauver_atomique(
                {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "seed": seed},
                sauve_prefix.with_name(sauve_prefix.name + f"_{step}.pt"),
            )
            t_wall[-1] += 0.0
            print(f"[verif] checkpoint pas {step}: {(time.perf_counter()-t0)*1000:.1f} ms",
                  flush=True)
    peak = pic.stop()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()
             if p.grad is not None}
    return {
        "model": model, "opt": opt, "losses": losses, "gnorms": gnorms,
        "wall": t_wall, "cpu": t_cpu, "peak": peak,
        "hash_modele": acc.hash_etat(model),
        "hash_opt": acc.hash_structure(opt.state_dict()),
        "hash_grads": acc.hash_structure(grads),
        "step_final": debut + steps - 1,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--eval-val-windows", type=int, default=512)
    ap.add_argument("--sortie", default=str(AGENT / "mesures" / "verification.json"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    t_all = time.time()
    res: dict = {}

    # 1) Lots : FluxLots vs token_batch
    data = p101.TokenizedCorpus.load(EXEC / "work" / "e10_tok.pt")
    flux = acc.FluxLots(data, 8, 128)
    pas_test = list(range(1, 21)) + [500, 2800]
    ok_lots = True
    for s in pas_test:
        xr, yr, ylr = p101.token_batch(data, 8, 128, s, seed=0)
        xa, ya, yla = flux.lot(s, seed=0)
        ok_lots &= (torch.equal(xr, xa) and torch.equal(yr, ya) and torch.equal(ylr, yla))
    t0 = time.perf_counter()
    for s in range(1, 101):
        p101.token_batch(data, 8, 128, s, seed=0)
    t_lot_ref = (time.perf_counter() - t0) / 100 * 1000
    t0 = time.perf_counter()
    for s in range(1, 101):
        flux.lot(s, seed=0)
    t_lot_acc = (time.perf_counter() - t0) / 100 * 1000
    res["lots"] = {"egal": bool(ok_lots), "pas_testes": pas_test,
                   "ms_appel_ref": t_lot_ref, "ms_appel_acc": t_lot_acc}
    print("lots egal:", ok_lots, flush=True)

    # 2) DeltaNet isole : sortie + gradient x + gradients parametres
    cfg = p101.make_cfg(0)
    m_ref = charger_modele(cfg)
    m_acc = charger_modele(cfg)
    x = torch.randn(8, 128, 48, generator=torch.Generator().manual_seed(0),
                    requires_grad=True)
    g = torch.randn(8, 128, 48, generator=torch.Generator().manual_seed(1))
    out_ref = m_ref.memory.delta(x)["out"]
    out_ref.backward(g)
    gx_ref = x.grad.detach().clone()
    pg_ref = [p.grad.detach().clone() for p in m_ref.memory.delta.parameters()]
    acc.activer_modele(m_acc, delta=True, ctm=False)
    x2 = x.detach().clone().requires_grad_(True)
    out_acc = m_acc.memory.delta(x2)["out"]
    out_acc.backward(g)
    gx_acc = x2.grad.detach().clone()
    pg_acc = [p.grad.detach().clone() for p in m_acc.memory.delta.parameters()]
    delta_iso = {
        "sortie_egale": bool(torch.equal(out_ref, out_acc)),
        "grad_x_egal": bool(torch.equal(gx_ref, gx_acc)),
        "grads_params_egaux": bool(all(torch.equal(a, b) for a, b in zip(pg_ref, pg_acc))),
        "max_diff": float((out_ref - out_acc).abs().max()),
    }
    res["delta_isole"] = delta_iso
    print("delta isole:", delta_iso, flush=True)

    # 3) Modele complet : base vs accelerateur sur steps pas, avec checkpoint au milieu
    n = args.steps
    mid = n // 2
    ckpt_dir = AGENT / "work" / "verif"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    base = entrainer(n, actif=False)
    prefix = ckpt_dir / "ckpt"
    accel = entrainer(n, actif=True, checkpoints={mid}, sauve_prefix=prefix)
    comp = {
        "pas": n,
        "pertes_egales": bool(base["losses"] == accel["losses"]),
        "gnorms_egaux": bool(base["gnorms"] == accel["gnorms"]),
        "hash_modele_egal": bool(base["hash_modele"] == accel["hash_modele"]),
        "hash_opt_egal": bool(base["hash_opt"] == accel["hash_opt"]),
        "hash_grads_egal": bool(base["hash_grads"] == accel["hash_grads"]),
        "hash_modele": base["hash_modele"],
        "hash_opt": base["hash_opt"],
        "hash_grads": base["hash_grads"],
        "premiere_perte": base["losses"][0],
        "derniere_perte": base["losses"][-1],
        "pertes_ref": base["losses"],
        "pertes_acc": accel["losses"],
        "ms_pas_median_ref": sorted(base["wall"])[len(base["wall"]) // 2] * 1000,
        "ms_pas_median_acc": sorted(accel["wall"])[len(accel["wall"]) // 2] * 1000,
        "rss_pic_ref_gib": base["peak"],
        "rss_pic_acc_gib": accel["peak"],
    }
    res["modele_complet"] = comp
    print("modele complet egal:", comp["pertes_egales"], comp["hash_modele_egal"],
          comp["hash_opt_egal"], comp["hash_grads_egal"], flush=True)

    # 4) Reprise : checkpoint du milieu recharge -> memes pertes/hash que le run continu
    ckpt_path = prefix.with_name(prefix.name + f"_{mid}.pt")
    rs = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    t0 = time.perf_counter()
    suite = entrainer(n - mid, actif=True, reprise=rs)
    t_reprise = time.perf_counter() - t0
    rep = {
        "checkpoint_pas": mid,
        "checkpoint_octets": ckpt_path.stat().st_size,
        "pertes_reprise_egales": bool(suite["losses"] == accel["losses"][mid:]),
        "gnorms_reprise_egaux": bool(suite["gnorms"] == accel["gnorms"][mid:]),
        "hash_modele_egal": bool(suite["hash_modele"] == accel["hash_modele"]),
        "hash_opt_egal": bool(suite["hash_opt"] == accel["hash_opt"]),
        "hash_grads_egal": bool(suite["hash_grads"] == accel["hash_grads"]),
        "pas_repris": n - mid,
        "secondes_reprise": t_reprise,
    }
    res["reprise"] = rep
    print("reprise:", rep, flush=True)

    # 5) Evaluation : memes metriques bit a bit que palier101 (val 512 fenetres + 40 phrases)
    tok, _ = p101.load_inputs()
    rows40 = p101.load_test_rows()
    tl = p101.load_task_labels()
    m_ref.eval()
    m_acc = charger_modele(cfg)
    acc.activer_modele(m_acc)
    m_acc.load_state_dict(base["model"].state_dict())
    m_acc.eval()
    # Les deux modeles portent les poids finaux du run de reference.
    t0 = time.perf_counter()
    v_ref = p101.evaluate_val_batched(base["model"], data, max_windows=args.eval_val_windows,
                                      batch_size=32)
    t_val_ref = time.perf_counter() - t0
    t0 = time.perf_counter()
    cache = {}
    v_acc = acc.evaluer_val(m_acc, data, max_windows=args.eval_val_windows, batch_size=32,
                            cache=cache)
    t_val_acc_cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    v_acc_warm = acc.evaluer_val(m_acc, data, max_windows=args.eval_val_windows, batch_size=32,
                                 cache=cache)
    t_val_acc_warm = time.perf_counter() - t0
    t0 = time.perf_counter()
    p_ref = p101.evaluate_phrases_batched(base["model"], tok, rows40, batch_size=16,
                                          task_labels=tl)
    t_phr_ref = time.perf_counter() - t0
    t0 = time.perf_counter()
    p_acc = acc.evaluer_phrases(m_acc, tok, rows40, batch_size=16, task_labels=tl)
    t_phr_acc = time.perf_counter() - t0
    res["evaluation"] = {
        "val_fenetres": args.eval_val_windows,
        "val_ref": v_ref, "val_acc": v_acc,
        "val_metriques_egales": bool(v_ref["val_loss"] == v_acc["val_loss"]
                                     and v_ref["val_bpc"] == v_acc["val_bpc"]
                                     and v_ref["val_tokens"] == v_acc["val_tokens"]
                                     and v_ref["val_chars"] == v_acc["val_chars"]
                                     and v_ref["windows"] == v_acc["windows"]),
        "phrases40_ref": p_ref, "phrases40_acc": p_acc,
        "phrases40_egales": bool(p_ref == p_acc),
        "secondes_val_ref": t_val_ref, "secondes_val_acc_froid": t_val_acc_cold,
        "secondes_val_acc_chaud": t_val_acc_warm, "secondes_phrases_ref": t_phr_ref,
        "secondes_phrases_acc": t_phr_acc,
    }
    print("eval val egale:", res["evaluation"]["val_metriques_egales"],
          "phrases egales:", res["evaluation"]["phrases40_egales"], flush=True)

    res["secondes_total"] = time.time() - t_all
    out = Path(args.sortie)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    # CSV des pertes par pas
    csv_path = out.with_name("verification_pertes.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["pas", "perte_ref", "perte_acc", "egales", "gnorm_ref", "gnorm_acc",
                     "ms_ref", "ms_acc"])
        for i in range(n):
            wr.writerow([i + 1, repr(base["losses"][i]), repr(accel["losses"][i]),
                         base["losses"][i] == accel["losses"][i],
                         repr(base["gnorms"][i]), repr(accel["gnorms"][i]),
                         f"{base['wall'][i]*1000:.3f}", f"{accel['wall'][i]*1000:.3f}"])
    print(f"[verif] ecrit {out} et {csv_path} en {res['secondes_total']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
