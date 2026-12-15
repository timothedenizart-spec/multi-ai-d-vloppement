"""Render the two required curves (bpc vs CPU time, bpc vs estimated FLOPs) to PNG."""
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
CSVD = os.path.join(ROOT, "csv")
FIGS = os.path.join(ROOT, "figs")

SHOW = ["conv", "mix_cd", "ssm", "delta", "mix_ca", "gru124", "gru112", "attn",
        "iter_K1", "iter_K2", "iter_K4", "iter_K8"]
STYLE = {"conv": "-", "mix_cd": "-", "ssm": "-", "gru124": "--", "gru112": "--",
         "delta": "-", "mix_ca": "-", "attn": ":", "iter_K1": ":", "iter_K2": ":",
         "iter_K4": ":", "iter_K8": ":"}


def rows(tag):
    out = {}
    for f in glob.glob(os.path.join(CSVD, f"eval_*_{tag}.csv")):
        r = list(csv.DictReader(open(f)))
        if r:
            out.setdefault(r[0]["model"], []).append(r)
    return out


def main():
    a = rows("A10")
    b = rows("B3")
    for xcol, xlabel, fname in [("cpu_s", "temps CPU (s)", "bpc_vs_cpu.png"),
                                ("cum_flops", "FLOPs cumules estimes (x3 arriere)", "bpc_vs_flops.png")]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for name, runs in sorted(a.items()):
            if name not in SHOW:
                continue
            for i, r in enumerate(runs):
                pts = sorted((float(x[xcol]), float(x["val_bpc"])) for x in r)
                ax.plot([p[0] for p in pts], [p[1] for p in pts], STYLE.get(name, "-"),
                        color=None if i else None, lw=1.8, label=name if i == 0 else None)
        for name, runs in sorted(b.items()):
            for r in runs:
                pts = sorted((float(x[xcol]), float(x["val_bpc"])) for x in r)
                ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=0.8, color="grey", alpha=0.6)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("bits par octet, validation (Candide)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7, ncol=2)
        ax.set_title(f"bpc vs {xlabel.split(' (')[0]} — 1 graine (gris: graines 1 et 2, 3 min)")
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, fname), dpi=130)
        print("wrote", fname)


if __name__ == "__main__":
    main()
