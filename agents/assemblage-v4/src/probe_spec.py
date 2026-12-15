"""Priorité 1 : mesurer pourquoi 25 % de sélection ne bouge pas le bpc en ordre B (3 graines).

Mesures sur les checkpoints v3 B_frozen (seeds 0,1,2), sans réentraînement :
- balayage de la porte du spécialiste : gate_scale = 0, valeur apprise, ×4, ×16, ×64, ±0.5, ±1.0
  -> bpc test40, test élargi, val_sub256 (le spécialiste "activé vraiment" ou éteint) ;
- taille du résidu spécialiste vs état caché du socle (RMS), porte effective, out_mix, gain ;
- différentiel de logits avec/sans spécialiste ;
- gradient de la perte LM seule vers la tête spécialiste (out_mix, gate_scale, gate_mlp, gain_table, q),
  nombre d'éléments non nuls, norme vs socle ;
- contribution linéarisée au premier ordre <grad_delta, delta> en bpc.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    ROOT, MemoryGuard, evaluate_phrases_batched, evaluate_val_batched, load_inputs,
    load_task_labels, load_test_large_rows, load_test_rows, make_cfg, save_json,
)
from pulse.langue import build_model
from pulse.tokenizer import token_batch
from swarm_v2 import ensure_static
from train_arms_routes import eval_selection, make_fixed_val_set
from v3_model import PulseV3

LN2 = float(np.log(2.0))


def forward_rest(model: PulseV3, h: torch.Tensor):
    if model.use_mlp:
        h = h + model.mlp(h)
    ctm = model.base.ctm(h)
    h = h + ctm["latents"][:, -1]
    h = model.base.refine(h, detach_between_steps=True)["out"]
    for k, (branch, gate) in enumerate(zip(model.base.branches, model.base.gates)):
        h = h + gate * branch(model.base.ortho.project_out(h, n_locked=k))
    if model.base.adapter is not None:
        h = h + model.base.adapter(h)
    return model.base.head(model.base.norm(h)) + model.base.aux_scale * ctm["logits"].mean(dim=1)


@torch.no_grad()
def sweep(model, tok, rows40, rows_large, data, counts):
    orig = float(model.spec.gate_scale.detach())
    vals = [0.0, orig]
    for a in (4.0, 16.0, 64.0):
        v = orig * a
        if all(abs(v - x) > 1e-6 for x in vals):
            vals.append(v)
    for v in (0.5, -0.5, 1.0, -1.0):
        if all(abs(v - x) > 1e-6 for x in vals):
            vals.append(v)
    out = []
    for g in vals:
        model.spec.gate_scale.data.fill_(g)
        t40 = evaluate_phrases_batched(model, tok, rows40, batch_size=16)
        tl = evaluate_phrases_batched(model, tok, rows_large, batch_size=16)
        vs = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
        out.append({"gate_scale": g, "test40": t40["test_bpc"],
                    "test_large": tl["test_bpc"], "val_sub": vs["val_bpc"]})
    model.spec.gate_scale.data.fill_(orig)
    return orig, out


@torch.no_grad()
def diagnostics(model, data, seed):
    model.eval()
    rms_delta, rms_h, gates_mean, abs_delta, rms_logit_diff = [], [], [], [], []
    for b in (0, 1):
        x, y, _ = token_batch(data, 8, 128, 3601 + b, seed=seed)
        h = model.base.emb(x)
        h = h + model.base.memory(h)
        h, tp, kl = model.bridge_forward(h)
        h_pre = h
        delta, _ = model.spec.forward_residual(h_pre, tp, mode="learned")
        gate_eff = (model.spec.gate_scale * torch.sigmoid(model.spec.gate_mlp(h_pre.reshape(-1, 48)))).abs()
        rms_delta.append(float(delta.pow(2).mean().sqrt()))
        rms_h.append(float(h_pre.pow(2).mean().sqrt()))
        gates_mean.append(float(gate_eff.mean()))
        logits_on = forward_rest(model, h_pre + delta)
        logits_off = forward_rest(model, h_pre)
        diff = (logits_on - logits_off).detach()
        abs_delta.append(float(diff.abs().mean()))
        rms_logit_diff.append(float(diff.pow(2).mean().sqrt()))
    return {
        "rms_delta": float(np.mean(rms_delta)), "rms_hidden_socle": float(np.mean(rms_h)),
        "delta_over_hidden": float(np.mean(rms_delta) / max(np.mean(rms_h), 1e-12)),
        "gate_effective_abs_mean": float(np.mean(gates_mean)),
        "logit_delta_abs_mean": float(np.mean(abs_delta)),
        "logit_delta_rms": float(np.mean(rms_logit_diff)),
        "out_mix_diag_mean": float(model.spec.out_mix.weight.detach().diag().mean()),
        "gain_table_abs_mean": float(model.spec.gain_table.detach().abs().mean()),
    }


def lm_gradient_probe(model, data, seed):
    model.train()
    for p in model.parameters():
        p.grad = None
    total_chars = 0
    total_lin = 0.0
    total_lm_on = 0.0
    total_lm_off = 0.0
    captured = {}
    for b in (2, 3):
        x, y, yl = token_batch(data, 8, 128, 3601 + b, seed=seed)
        h = model.base.emb(x)
        h = h + model.base.memory(h)
        h, tp, kl = model.bridge_forward(h)
        h_pre = h.detach()
        delta, _ = model.spec.forward_residual(h_pre, tp, mode="learned")
        delta.retain_grad()
        logits_on = forward_rest(model, h_pre + delta)
        logits_off = forward_rest(model, h_pre)
        total_lm_on += float(F.cross_entropy(logits_on.reshape(-1, 1024), y.reshape(-1), reduction="sum").detach())
        total_lm_off += float(F.cross_entropy(logits_off.reshape(-1, 1024), y.reshape(-1), reduction="sum").detach())
        total_chars += int(yl.sum())
        # gradient de la perte LM seule par rapport au résidu spécialiste
        logits = forward_rest(model, h_pre + delta)
        loss = F.cross_entropy(logits.reshape(-1, 1024), y.reshape(-1), reduction="sum")
        loss.backward()
        g = delta.grad
        if g is not None:
            total_lin += float((g * delta.detach()).sum())
        for n, p in model.spec.named_parameters():
            if p.grad is not None:
                captured.setdefault(n, {"norm_sq": 0.0, "nz": 0, "numel": int(p.numel())})
                captured[n]["norm_sq"] += float(p.grad.detach().pow(2).sum())
                captured[n]["nz"] = max(captured[n]["nz"], int((p.grad.detach() != 0).sum()))
        soc = sum(float(p.grad.detach().pow(2).sum()) for p in model.base.parameters() if p.grad is not None)
        soc_nz = sum(int((p.grad.detach() != 0).sum()) for p in model.base.parameters() if p.grad is not None)
        captured.setdefault("_socle", {"norm_sq": 0.0, "nz": 0, "numel": 0})
        captured["_socle"]["norm_sq"] = max(captured["_socle"]["norm_sq"], soc)
        captured["_socle"]["nz"] = max(captured["_socle"]["nz"], soc_nz)
        for p in model.spec.parameters():
            p.grad = None
        model.zero_grad(set_to_none=True)
    per = {}
    for n, v in captured.items():
        if n == "_socle":
            per["socle"] = {"grad_norm": v["norm_sq"] ** 0.5, "nonzero": v["nz"], "numel": 605538}
        else:
            per[n] = {"grad_norm": v["norm_sq"] ** 0.5, "nonzero": v["nz"], "numel": v["numel"]}
    # regroupements
    def grp(pred):
        ns = sum(per[n]["grad_norm"] ** 2 for n in per if pred(n))
        nz = sum(per[n]["nonzero"] for n in per if pred(n))
        numel = sum(per[n]["numel"] for n in per if pred(n))
        return {"grad_norm": ns ** 0.5, "nonzero": nz, "numel": numel}
    grouped = {
        "socle": per["socle"],
        "q": grp(lambda n: n == "q.weight"),
        "out_mix": grp(lambda n: n.startswith("out_mix")),
        "gate_mlp": grp(lambda n: n.startswith("gate_mlp")),
        "gate_scale": grp(lambda n: n == "gate_scale"),
        "gain_table": grp(lambda n: n == "gain_table"),
        "scales": grp(lambda n: n in ("prox_scale", "task_scale", "counter_scale", "log_temp")),
    }
    total_chars = max(total_chars, 1)
    return {
        "lm_loss_spec_on_nats": total_lm_on / total_chars,
        "lm_loss_spec_off_nats": total_lm_off / total_chars,
        "lm_bpc_spec_on_batches": total_lm_on / (total_chars * LN2),
        "lm_bpc_spec_off_batches": total_lm_off / (total_chars * LN2),
        "linearized_grad_dot_delta_nats_per_char": total_lin / total_chars,
        "linearized_grad_dot_delta_bpc": total_lin / (total_chars * LN2),
        "grouped": grouped,
    }


def main() -> int:
    torch.set_num_threads(1)
    guard = MemoryGuard("probe_spec").start()
    tok, data = load_inputs()
    rows40 = load_test_rows()
    rows_large = load_test_large_rows()
    task_labels = load_task_labels()
    xs_sel, ys_sel = make_fixed_val_set(data, 32)
    static = ensure_static(verbose=True)
    out = {"note": "checkpoints v3 B_frozen seeds 0-2; gate_scale modifié à l'inférence; gradient = perte LM seule",
           "per_seed": []}
    for seed in (0, 1, 2):
        payload = torch.load(ROOT / "work" / "full" / f"v3_B_frozen_s{seed}.pt",
                             map_location="cpu", weights_only=False)
        base = build_model(make_cfg(seed))
        model = PulseV3(base, static, seed=seed, with_bridges=True)
        model.load_state_dict(payload["model"], strict=True)
        cnt = np.load(ROOT / "work" / "full" / f"v3_counters_s{seed}.npz")
        model.spec.set_counters(cnt["n"], cnt["s"])
        model.eval()
        t0 = time.time()
        orig, sweep_res = sweep(model, tok, rows40, rows_large, data, None)
        sel = eval_selection(model, xs_sel, ys_sel, task_labels, mode="learned")
        diag = diagnostics(model, data, seed)
        grad = lm_gradient_probe(model, data, seed)
        row = {"seed": seed, "gate_scale_original": orig, "sweep": sweep_res,
               "selection": sel, "diagnostics": diag, "lm_grad_probe": grad,
               "seconds": time.time() - t0}
        out["per_seed"].append(row)
        print(f"[probe s{seed}] orig_gate {orig:.4f} sel {sel.get('selection_acc',0):.4f} "
              f"rms_delta {diag['rms_delta']:.4g} rms_h {diag['rms_hidden_socle']:.4g} "
              f"ratio {diag['delta_over_hidden']:.4f} gate_eff {diag['gate_effective_abs_mean']:.4f} "
              f"lin_bpc {grad['linearized_grad_dot_delta_bpc']:.5f} {time.time()-t0:.1f}s", flush=True)
        for e in sweep_res:
            print(f"   gate {e['gate_scale']:+.4f} test40 {e['test40']:.6f} large {e['test_large']:.6f} "
                  f"val_sub {e['val_sub']:.6f}", flush=True)
    # agrégats
    agg = {"sweep": {}, "diagnostics": {}, "lm_grad_probe": {}}
    n = len(out["per_seed"])
    if n:
        keys = [e["gate_scale"] for e in out["per_seed"][0]["sweep"]]
        for i, k in enumerate(keys):
            vals = [p["sweep"][i] for p in out["per_seed"]]
            agg["sweep"][f"{k:+.4f}"] = {
                m: {"mean": float(np.mean([v[m] for v in vals])),
                    "std": float(np.std([v[m] for v in vals]))}
                for m in ("test40", "test_large", "val_sub")
            }
        for k, v in out["per_seed"][0]["diagnostics"].items():
            vals = [p["diagnostics"][k] for p in out["per_seed"]]
            agg["diagnostics"][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        for k in ("lm_loss_spec_on_nats", "lm_loss_spec_off_nats", "lm_bpc_spec_on_batches",
                  "lm_bpc_spec_off_batches", "linearized_grad_dot_delta_nats_per_char",
                  "linearized_grad_dot_delta_bpc"):
            vals = [p["lm_grad_probe"][k] for p in out["per_seed"]]
            agg["lm_grad_probe"][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        for g in out["per_seed"][0]["lm_grad_probe"]["grouped"]:
            agg["lm_grad_probe"]["grad_" + g] = {
                f: float(np.mean([p["lm_grad_probe"]["grouped"][g][f] for p in out["per_seed"]]))
                for f in ("grad_norm", "nonzero", "numel")
            }
        agg["selection_acc"] = float(np.mean([p["selection"]["selection_acc"] for p in out["per_seed"]]))
        agg["gate_scale_original"] = float(np.mean([p["gate_scale_original"] for p in out["per_seed"]]))
    out["aggregate"] = agg
    out["peak_rss_gib"] = guard.stop()
    save_json(ROOT / "mesures" / "probe_spec.json", out)
    print("[probe_spec] FINI", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
