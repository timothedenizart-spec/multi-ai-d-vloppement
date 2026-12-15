"""Run the three routing arms plus the v2 reference, 3 seeds."""
import csv
import os

import torch

from pulse.bench2 import build_bench
from pulse import router3 as R3

FIELDS = ["seed", "arm", "config", "n_examples", "labelled", "params", "ms_decision",
          "acc_global", "acc_T11_T12", "acc_T3_T11", "decision"]


def pair_acc(pred, ytrue, a, b):
    m = (ytrue == a) | (ytrue == b)
    return float((pred[m] == ytrue[m]).float().mean())


def main():
    torch.set_num_threads(1)
    os.makedirs("results_v3", exist_ok=True)
    rows = []
    for seed in range(3):
        pca = R3.fit_pca(seed)
        print(f"[v3] seed={seed}", flush=True)

        # ---- reference R0 (v2 descriptor, MLP)
        for n in (64, 128, 256, 512, 1024):
            tr_d, tr_y = R3.make_dataset(32, n, seed, "basic", pca, 100_000)
            te_d, te_y = R3.make_dataset(12, n, seed, "basic", pca, 900_000)
            a, b = R3.standardize(tr_d, te_d)
            net = R3.train_mlp(a, tr_y, seed, hidden=48)
            acc, pred = R3.eval_mlp(net, b, te_y)
            ms = R3.time_descriptor("basic", n, pca) + 0.01
            rows.append(dict(seed=seed, arm="R0_v2", config="52-dim MLP", n_examples=n,
                             labelled=0, params=sum(p.numel() for p in net.parameters()),
                             ms_decision=round(ms, 3), acc_global=round(acc, 4),
                             acc_T11_T12=round(pair_acc(pred, te_y, 10, 11), 4),
                             acc_T3_T11=round(pair_acc(pred, te_y, 2, 10), 4),
                             decision="reference"))
            print(f"  R0 n={n} global={acc:.3f} T11/T12={rows[-1]['acc_T11_T12']:.3f}")

        # ---- R1 rich descriptor
        for n in (64, 128, 256, 512, 1024, 2048):
            tr_d, tr_y = R3.make_dataset(32, n, seed, "rich", pca, 200_000)
            te_d, te_y = R3.make_dataset(12, n, seed, "rich", pca, 900_000)
            a, b = R3.standardize(tr_d, te_d)
            net = R3.train_mlp(a, tr_y, seed, hidden=64)
            acc, pred = R3.eval_mlp(net, b, te_y)
            ms = R3.time_descriptor("rich", n, pca) + 0.01
            rows.append(dict(seed=seed, arm="R1_rich", config="97-dim MLP", n_examples=n,
                             labelled=0, params=sum(p.numel() for p in net.parameters()),
                             ms_decision=round(ms, 3), acc_global=round(acc, 4),
                             acc_T11_T12=round(pair_acc(pred, te_y, 10, 11), 4),
                             acc_T3_T11=round(pair_acc(pred, te_y, 2, 10), 4),
                             decision="selection"))
            print(f"  R1 n={n} global={acc:.3f} T11/T12={rows[-1]['acc_T11_T12']:.3f}")

        # ---- R3 contrastive
        for n in (128, 512):
            tr_d, tr_y = R3.make_dataset(32, n, seed, "rich", pca, 300_000)
            te_d, te_y = R3.make_dataset(12, n, seed, "rich", pca, 900_000)
            a, b = R3.standardize(tr_d, te_d)
            enc = R3.train_contrastive(a, tr_y, seed)
            acc, pred = R3.eval_knn(enc, a, tr_y, b, te_y)
            ms = R3.time_descriptor("rich", n, pca) + 0.05
            rows.append(dict(seed=seed, arm="R3_contrastive",
                             config="97-dim InfoNCE + 1-NN", n_examples=n, labelled=0,
                             params=sum(p.numel() for p in enc.parameters()),
                             ms_decision=round(ms, 3), acc_global=round(acc, 4),
                             acc_T11_T12=round(pair_acc(pred, te_y, 10, 11), 4),
                             acc_T3_T11=round(pair_acc(pred, te_y, 2, 10), 4),
                             decision="selection"))
            print(f"  R3 n={n} global={acc:.3f} T11/T12={rows[-1]['acc_T11_T12']:.3f}")

        # ---- R2 few labelled examples
        protos = R3.build_task_prototypes(seed)
        for k in (1, 5, 10, 50, 200, 500):
            pred, ytrue = [], []
            for d in range(12):
                for t in range(R3.N_TASKS):
                    x, y = R3.regenerate(t, 600_000 + seed * 10_000 + d * 100 + k, k)
                    pred.append(R3.few_shot_predict(protos, x, y))
                    ytrue.append(t)
            pred = torch.tensor(pred)
            ytrue = torch.tensor(ytrue)
            acc = float((pred == ytrue).float().mean())
            rows.append(dict(seed=seed, arm="R2_fewshot", config="class-mean prototype",
                             n_examples=k, labelled=1, params=12 * 16,
                             ms_decision=0.05, acc_global=round(acc, 4),
                             acc_T11_T12=round(pair_acc(pred, ytrue, 10, 11), 4),
                             acc_T3_T11=round(pair_acc(pred, ytrue, 2, 10), 4),
                             decision="selection"))
            print(f"  R2 k={k} global={acc:.3f} T11/T12={rows[-1]['acc_T11_T12']:.3f}",
                  flush=True)

    with open("results_v3/route3.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("wrote results_v3/route3.csv", len(rows), "rows")


if __name__ == "__main__":
    main()
