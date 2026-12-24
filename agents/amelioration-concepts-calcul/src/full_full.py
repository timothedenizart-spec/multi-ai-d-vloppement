"""Agrège le protocole complet v7 : NAB vs base384 (ls005), graines 0..2.

Contrôle :
  - graine 0 : notre run `full_base384_s0.json` (reproduction exacte du harnais) ;
  - graines 1-2 : `ref_confirmation_v7_ls005_s{seed}.json` (même protocole v7 ordre B,
    même bras base384 + ls005, commit 9e54ea4), normalisés en `full_base384_s{seed}.json`.
Vérifie l'égalité exacte graine 0 entre notre run et la référence confirmation-v7.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent
MES = AGENT_DIR / "mesures"
sys.path.insert(0, str(HERE))
from aggregate import paired_stats  # noqa: E402


def ensure_controls() -> dict:
    report = {}
    ours = MES / "full_base384_s0.json"
    ref0 = MES / "ref_confirmation_v7_ls005_s0.json"
    if ours.exists() and ref0.exists():
        a = json.loads(ours.read_text(encoding="utf-8"))
        b = json.loads(ref0.read_text(encoding="utf-8"))
        diffs = {}
        for m in ("wiki_ext", "wiki_large"):
            diffs[m] = a["eval"][m]["bpc"] - b["eval"][m]["bpc"]
        report["fidelity_s0_base384"] = {
            "ours_wiki_ext": a["eval"]["wiki_ext"]["bpc"],
            "ref_wiki_ext": b["eval"]["wiki_ext"]["bpc"],
            "ours_wiki_large": a["eval"]["wiki_large"]["bpc"],
            "ref_wiki_large": b["eval"]["wiki_large"]["bpc"],
            "delta_wiki_ext": diffs["wiki_ext"],
            "delta_wiki_large": diffs["wiki_large"],
            "exact": all(v == 0.0 for v in diffs.values()),
            "ours_last_loss": {k: v["last_loss"] for k, v in a["stages"].items()},
            "ref_last_loss": {k: v["last_loss"] for k, v in b["stages"].items()},
        }
    for seed in (1, 2):
        dst = MES / f"full_base384_s{seed}.json"
        if dst.exists():
            continue
        ref = json.loads((MES / f"ref_confirmation_v7_ls005_s{seed}.json").read_text(encoding="utf-8"))
        rec = {
            "arm": "base384", "seed": seed, "protocol_name": "v7 ordre B",
            "source": "confirmation-v7 v7_ls005_s%d (commit 9e54ea4), contrôle apparié" % seed,
            "protocol": ref.get("protocol"),
            "params": ref["params"],
            "macs_per_token": ref.get("macs_per_token"),
            "stages": ref.get("stages"),
            "eval": ref["eval"],
            "gates": ref.get("gates", {}),
            "totals": ref.get("totals", {}),
        }
        dst.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    report = ensure_controls()
    if report:
        (MES / "full_fidelity.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                               encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
    if not (MES / "full_nab_s0.json").exists():
        print("full_nab_s0.json absent : agrégat sauté")
        return 0
    summ = paired_stats(MES, "full_nab_s{seed}.json", MES, "full_base384_s{seed}.json",
                        [0, 1, 2], ["wiki_ext", "wiki_large"],
                        "NAB - base384 (protocole complet v7 ordre B, ls005, graines 0-2)",
                        protocol="v7 ordre B : 600 pas conjoints (socle dégelé, lr 1,5e-3 / pont 3e-3) "
                                 "+ 800 pas gelés (lr pont 3e-3), AdamW wd 0,01, clip 1,0, batch 8, "
                                 "seq 128, 1 thread, CE entraînement lissée 0,05, éval CE non lissée; "
                                 "NAB ajoute 0,01*L_aux; contrôle ls005 = base384 + pont dense GELU 48->384->48",
                        caveat="Trois graines (0-2), p Student df=2. Contrôle graines 1-2 repris de "
                               "confirmation-v7 (v7_ls005_s1/s2, commit 9e54ea4) après reproduction "
                               "exacte de la graine 0 par notre harnais.")
    (MES / "full_synthese_nab_vs_base384.json").write_text(
        json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    print("comparison:", summ["comparison"])
    for m in ("wiki_ext", "wiki_large"):
        g = summ["aggregate"][m]
        print(f"{m}: delta {g['delta_mean']:+.6f} SE {g['se']:.6f} t={g['t']:+.2f} "
              f"p={g['p']:.4f} wins {g['wins']}/{g['n']} ctrl {g['ctrl_mean']:.6f} "
              f"arm {g['arm_mean']:.6f}")
    print("rows:")
    for r in summ["rows"]:
        print(" seed", r["seed"], "ctrl", {m: round(r["ctrl"][m], 6) for m in ("wiki_ext", "wiki_large")},
              "arm", {m: round(r["arm"][m], 6) for m in ("wiki_ext", "wiki_large")},
              "delta", {m: round(r["delta"][m], 6) for m in ("wiki_ext", "wiki_large")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
