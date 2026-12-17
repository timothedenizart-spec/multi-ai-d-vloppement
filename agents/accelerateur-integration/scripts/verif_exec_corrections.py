"""Verification des correctifs exec : repli DeltaNet formes validees + pic RSS Linux.

Usage (depuis agents/accelerateur-integration ou la racine du worktree) :
  python agents/accelerateur-integration/scripts/verif_exec_corrections.py \
      --out agents/accelerateur-integration/mesures/exec_corrections.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve()
AGENT = HERE.parents[1]
WT = HERE.parents[3]
EXEC = WT / "agents" / "accelerateur-exec"
ETAPE = WT / "agents" / "etape10-exec"
PALIER2 = WT / "agents" / "etape10-palier2"
CONCEPTION = WT / "agents" / "accelerateur-conception"
sys.path.insert(0, str(EXEC / "src"))
sys.path.insert(0, str(ETAPE / "src"))
sys.path.insert(0, str(ETAPE / "vendor" / "socle_e1"))
sys.path.insert(0, str(CONCEPTION))

import torch  # noqa: E402

import accelerateur as acc  # noqa: E402
from pulse.memory import DeltaNetMemory  # noqa: E402


def check_delta_shape(b, L, d, heads, shift, seed):
    torch.manual_seed(seed)
    m_ref = DeltaNetMemory(d_model=d, n_heads=heads, key_shift=shift)
    m_acc = DeltaNetMemory(d_model=d, n_heads=heads, key_shift=shift)
    m_acc.load_state_dict(m_ref.state_dict())
    m_acc.forward = types.MethodType(acc.delta_forward_accel, m_acc)
    g = torch.Generator().manual_seed(seed + 1)
    x0 = torch.randn(b, L, d, generator=g)
    grad = torch.randn(b, L, d, generator=g)
    xr = x0.clone().requires_grad_(True)
    xa = x0.clone().requires_grad_(True)
    out_r = m_ref(xr)["out"]
    out_a = m_acc(xa)["out"]
    out_r.backward(grad)
    out_a.backward(grad)
    ok_par = all(torch.equal(a.grad, b_.grad)
                 for a, b_ in zip(m_ref.parameters(), m_acc.parameters()))
    with torch.no_grad():
        rs_r = m_ref(x0, return_state=True)
        rs_a = m_acc(x0, return_state=True)
    return {
        "b": b, "L": L, "d": d, "heads": heads, "key_shift": shift,
        "forme_validee": bool(acc.delta_forme_valide(b, heads, d // heads)),
        "sortie_egale": bool(torch.equal(out_r, out_a)),
        "grad_x_egal": bool(torch.equal(xr.grad, xa.grad)),
        "grads_params_egaux": bool(ok_par),
        "return_state_egal": bool(all(torch.equal(rs_r[k], rs_a[k]) for k in rs_r)),
        "max_diff_sortie": float((out_r.detach() - out_a.detach()).abs().max()),
    }


def check_real_model_batch1() -> dict:
    import importlib.util
    spec = importlib.util.spec_from_file_location("palier101", ETAPE / "src" / "palier101.py")
    p101 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p101)
    base = torch.load(ETAPE / "work" / "base" / "base_s0.pt",
                      map_location="cpu", weights_only=False)["model"]
    cfg = p101.make_cfg(0)
    m_ref = p101.build_model(cfg)
    m_acc = p101.build_model(cfg)
    m_ref.load_state_dict(base, strict=True)
    m_acc.load_state_dict(base, strict=True)
    acc.activer_modele(m_acc)
    m_ref.eval(); m_acc.eval()
    out = {}
    for b in (1, 2, 8):
        gen = torch.Generator().manual_seed(900 + b)
        x = torch.randint(0, 1024, (b, 128), generator=gen)
        with torch.no_grad():
            lr = m_ref(x)["logits"]
            la = m_acc(x)["logits"]
        out[f"batch_{b}"] = {
            "logits_egaux": bool(torch.equal(lr, la)),
            "max_diff": float((lr - la).abs().max()),
            "bit_identiques": bool(lr.numpy().tobytes() == la.numpy().tobytes()),
        }
    return out


def check_linux_peak_parser() -> dict:
    from accel import resources_nt as rnt
    sys.path.insert(0, str(PALIER2))
    from palier2 import measure
    tmp = tempfile.mkdtemp(prefix="vmhwm_")
    try:
        p = os.path.join(tmp, "status")
        with open(p, "w", encoding="ascii") as f:
            f.write("Name:\tpython\nVmPeak:\t 200000 kB\nVmHWM:\t 123456 kB\nVmRSS:\t 120000 kB\n")
        a = rnt.linux_vmhwm_bytes(p)
        b = measure._linux_vmhwm_bytes(p)
    finally:
        for fn in os.listdir(tmp):
            os.remove(os.path.join(tmp, fn))
        os.rmdir(tmp)
    return {
        "resources_nt_valeur": a, "palier2_measure_valeur": b,
        "parseur_ok": a == 123456 * 1024 and b == 123456 * 1024,
        "peak_rss_windows_bytes": int(acc.peak_rss_bytes()),
        "peak_rss_positif": int(acc.peak_rss_bytes()) > 0,
        "avertissement": "chemin /proc/self/status non execute sur un vrai Linux ici",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(AGENT / "mesures" / "exec_corrections.json"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    cas = [(1, 1, 48, 2, 0), (1, 128, 48, 2, 1), (2, 7, 48, 2, 1),
           (8, 128, 48, 2, 1), (4, 33, 64, 4, 0), (8, 128, 96, 4, 1),
           (3, 5, 16, 1, 0), (1, 128, 16, 1, 0), (2, 5, 16, 1, 0),
           (16, 33, 48, 2, 1), (32, 7, 48, 2, 1)]
    rows = [check_delta_shape(b, L, d, h, s, 100 + i)
            for i, (b, L, d, h, s) in enumerate(cas)]
    delta_ok = all(r["sortie_egale"] and r["grad_x_egal"]
                   and r["grads_params_egaux"] and r["return_state_egal"]
                   for r in rows)
    model = check_real_model_batch1()
    model_ok = all(v["logits_egaux"] for v in model.values())
    peak = check_linux_peak_parser()
    res = {
        "delta_isole": {"cas": rows, "tout_egal": bool(delta_ok)},
        "modele_reel_batches": model,
        "modele_reel_tout_egal": bool(model_ok),
        "rss_linux": peak,
        "all_passed": bool(delta_ok and model_ok and peak["parseur_ok"] and peak["peak_rss_positif"]),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "delta_isole_tout_egal": delta_ok,
        "modele_reel": model,
        "rss_linux": peak,
        "all_passed": res["all_passed"],
    }, ensure_ascii=False, indent=2))
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
