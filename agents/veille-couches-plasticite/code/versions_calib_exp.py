"""10-version recognition with closed-form fast heads + post-hoc calibration.

Benchmark protocol copied from sprint-reconnaissance follow-up 2 (versions_lib.py):
  - task 0 is retrained sequentially on 10 close versions (translations 0 .. 2.25);
  - snapshots of hidden activations (64-d) and inputs are collected per version;
  - 128 train examples/version, 96 test examples/version, chance = 0.10.

Part B (head comparison, all 128 train/version):
  linear_hidden  : 350-step Adam linear head (sprint reference)
  mlp_hidden     : 2-layer MLP 64->64->10 (best sprint head: 0.464 normal)
  ridge_hidden   : closed-form ridge on hidden (no random features)
  ridge_rff256   : closed-form ridge on [h, ReLU(h W_r)] with 256 frozen random
                   ReLU features
  ridge_rff512   : same with 512 frozen random ReLU features

Part C (calibration / abstention, same split as sprint head_logits):
  head trained on first 64 train examples/version, calibrated on the other 64,
  tested on 96 test examples/version. Compared methods:
    raw            : raw softmax max (sprint gate)
    temp_global    : 1 global temperature fitted on calibration NLL
    temp_norm      : 3 temperatures per tertile of hidden L2 norm (3 params)
    temp_margin    : 3 temperatures per tertile of logit margin (3 params)
    platt_global   : 2-param Platt scaling of raw confidence -> P(correct)
    risk_platt10   : 10-param risk-conditioned Platt (SRTS-inspired, not the
                     official SRTS code): 4-param logistic risk model on
                     [norm, margin, entropy] -> 3 risk bins, 2 Platt params/bin.
No machine-time measurement is recorded. One thread, one process.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics

import torch
import torch.nn.functional as F

from bench import build_hard_tasks, build_tasks
from run_sprint import train_all
from versions_lib import (collect_snapshots, gated_by_precision, head_logits,
                          make_versions, _cat_pairs, _fit_net)

torch.set_num_threads(1)

TARGETS = (0.50, 0.80, 0.95)


# --------------------------------------------------------------------------- #
# Closed-form fast heads
# --------------------------------------------------------------------------- #
class RidgeHead:
    def __init__(self, mu, sd, W):
        self.mu, self.sd, self.W = mu, sd, W

    def logits(self, H):
        X = (H - self.mu) / self.sd
        X = torch.cat([X, torch.ones(H.shape[0], 1)], 1)
        return X @ self.W


def ridge_fit(H, y_idx, n_keys, lam=1.0):
    Y = F.one_hot(y_idx, n_keys).float()
    mu = H.mean(0, keepdim=True)
    sd = H.std(0, keepdim=True).clamp_min(1e-6)
    X = torch.cat([(H - mu) / sd, torch.ones(H.shape[0], 1)], 1)
    reg = lam * torch.eye(X.shape[1])
    reg[-1, -1] = 0.0
    A = X.T @ X + reg
    B = X.T @ Y
    W = torch.linalg.solve(A, B)
    return RidgeHead(mu, sd, W)


def ridge_fit_select(H, y_idx, n_keys, lambdas=(0.01, 0.1, 1.0, 10.0)):
    """Pick lambda on a deterministic quarter of training rows; refit on all."""
    val_mask = (torch.arange(H.shape[0]) % 4 == 3)
    best = None
    for lam in lambdas:
        rh = ridge_fit(H[~val_mask], y_idx[~val_mask], n_keys, lam=lam)
        with torch.no_grad():
            acc = float((rh.logits(H[val_mask]).argmax(1) == y_idx[val_mask]).float().mean())
        if best is None or acc > best[0]:
            best = (acc, lam)
    return ridge_fit(H, y_idx, n_keys, lam=best[1]), best[1], best[0]


def rff_matrix(d, width, seed):
    g = torch.Generator().manual_seed(seed + 404)
    return torch.randn(d, width, generator=g) / math.sqrt(d)


def rff(X, W):
    return torch.cat([X, F.relu(X @ W)], 1)


def eval_version_logits(logits, y, n_ver=10):
    pred = logits.argmax(1)
    ok = pred == y
    err = (pred - y).abs()
    return dict(
        acc=float(ok.float().mean()),
        mean_abs_err=float(err.float().mean()),
        adj1_acc=float((err <= 1).float().mean()),
        per_version=[float((pred[y == k] == k).float().mean()) for k in range(n_ver)],
    )


def eval_heads_extended(snaps, seed, n_ver=10, fit_slice=None):
    """Part B: reference heads + fast heads on the same snapshots."""
    if fit_slice is None:
        h_tr = snaps["h_tr"]
        h_te = snaps["h_te"]
        label = "all128"
    else:
        h_tr = [s[:fit_slice] for s in snaps["h_tr"]]
        h_te = snaps["h_te"]
        label = f"fit{fit_slice}"
    Htr, Ytr = _cat_pairs(h_tr)
    Hte, Yte = _cat_pairs(h_te)
    res = {}
    for name, kind in [("linear_hidden", "linear"), ("mlp_hidden", "mlp")]:
        net = _fit_net(kind, Htr, Ytr, seed, n_ver)
        with torch.no_grad():
            logits = net(Hte)
        m = eval_version_logits(logits, Yte, n_ver)
        m["fit"] = label
        res[name] = m
    for name, width in [("ridge_hidden", 0), ("ridge_rff256", 256), ("ridge_rff512", 512)]:
        if width:
            W = rff_matrix(Htr.shape[1], width, seed)
            rh, lam, val = ridge_fit_select(rff(Htr, W), Ytr, n_ver)
            logits = rh.logits(rff(Hte, W))
        else:
            rh, lam, val = ridge_fit_select(Htr, Ytr, n_ver)
            logits = rh.logits(Hte)
        m = eval_version_logits(logits, Yte, n_ver)
        m["fit"] = label
        m["lambda"] = lam
        m["ridge_val_acc"] = val
        res[name] = m
    return res


def fast_head_logits(snaps, seed, width, n_ver=10, fit_slice=64):
    """Part C split for a fast head: first fit_slice train / rest calib / test."""
    Htr, Ytr = _cat_pairs([s[:fit_slice] for s in snaps["h_tr"]])
    Hcal, Ycal = _cat_pairs([s[fit_slice:] for s in snaps["h_tr"]])
    Hte, Yte = _cat_pairs(snaps["h_te"])
    if width:
        W = rff_matrix(Htr.shape[1], width, seed)
        rh, lam, _ = ridge_fit_select(rff(Htr, W), Ytr, n_ver)
        log_c = rh.logits(rff(Hcal, W))
        log_t = rh.logits(rff(Hte, W))
        lam_used = lam
    else:
        rh, lam_used, _ = ridge_fit_select(Htr, Ytr, n_ver)
        log_c = rh.logits(Hcal)
        log_t = rh.logits(Hte)
        lam_used = lam_used
    return log_c, Ycal, log_t, Yte, Hcal, Hte, lam_used


# --------------------------------------------------------------------------- #
# Calibration helpers
# --------------------------------------------------------------------------- #
def _p_raw(logits):
    return logits.softmax(1)


def _logit(p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return torch.log(p / (1 - p))


def _nll(logits, y):
    return float(F.cross_entropy(logits, y).mean())


def fit_temperature(logits, y):
    ts = torch.exp(torch.linspace(math.log(0.05), math.log(20.0), 80))
    ts = torch.cat([ts, torch.tensor([1.0])])  # never worse than no scaling on calib
    vals = [_nll(logits / t, y) for t in ts]
    return float(ts[min(range(len(vals)), key=lambda j: vals[j])])


def tertile_bins(feat_c, feat_t):
    q = torch.quantile(feat_c.float(), torch.tensor([1.0 / 3.0, 2.0 / 3.0]))
    bc = (feat_c > q[0]).long() + (feat_c > q[1]).long()
    bt = (feat_t > q[0]).long() + (feat_t > q[1]).long()
    return bc, bt, [float(q[0]), float(q[1])]


def temps_per_bin(log_c, y_c, bc, log_t, bt, n_bins=3):
    ts = []
    for b in range(n_bins):
        mask = bc == b
        ts.append(fit_temperature(log_c[mask], y_c[mask]) if int(mask.sum()) > 0 else 1.0)
    t_c = torch.tensor(ts)[bc]
    t_t = torch.tensor(ts)[bt]
    return log_c / t_c[:, None], log_t / t_t[:, None], ts


def risk_signals(logits, H):
    p = logits.softmax(1)
    top2 = logits.topk(2, dim=1).values
    margin = top2[:, 0] - top2[:, 1]
    ent = -(p * p.clamp_min(1e-9).log()).sum(1)
    norm = H.norm(dim=1)
    return torch.stack([norm, margin, ent], 1)


def fit_platt(l_c, correct_c, steps=300, lr=0.05, l2=1e-3):
    a = torch.nn.Parameter(torch.tensor(1.0))
    b = torch.nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.Adam([a, b], lr=lr)
    target = correct_c.float()
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(a * l_c + b, target)
        loss = loss + l2 * ((a - 1.0) ** 2 + b ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(a.detach()), float(b.detach())


def fit_risk_model(F_c, err_c, steps=300, lr=0.05):
    mu = F_c.mean(0, keepdim=True)
    sd = F_c.std(0, keepdim=True).clamp_min(1e-6)
    X = (F_c - mu) / sd
    w = torch.nn.Parameter(torch.zeros(3))
    b0 = torch.nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.Adam([w, b0], lr=lr)
    target = err_c.float()
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(X @ w + b0, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return mu, sd, w.detach(), float(b0.detach())


def risk_score(F, mu, sd, w, b0):
    return torch.sigmoid(((F - mu) / sd) @ w + b0)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def ece(conf, correct, n_bins=10):
    conf = conf.clamp(0, 1)
    bins = (conf * n_bins).long().clamp(max=n_bins - 1)
    out = 0.0
    n = conf.numel()
    for b in range(n_bins):
        mask = bins == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        out += cnt / n * abs(float(conf[mask].mean()) - float(correct[mask].float().mean()))
    return out


def auroc(score, pos):
    sp = score[pos]
    sn = score[~pos]
    if sp.numel() == 0 or sn.numel() == 0:
        return float("nan")
    diff = sp[:, None] - sn[None, :]
    return float(((diff > 0).float() + 0.5 * (diff == 0).float()).mean())


def gate_from_conf(conf_c, pred_c, y_c, conf_t, pred_t, y_t, target, close_mask):
    correct_c = pred_c == y_c
    tau = 1.0
    for i in range(101):
        t = i / 100.0
        mask = conf_c >= t
        if int(mask.sum()) == 0:
            continue
        if float(correct_c[mask].float().mean()) >= target:
            tau = t
            break
    accept = conf_t >= tau
    correct_t = pred_t == y_t
    return dict(
        tau=tau,
        abstention=float((~accept).float().mean()),
        accepted_acc=float(correct_t[accept].float().mean()) if bool(accept.any()) else 0.0,
        gated_acc=float((correct_t & accept).float().mean()),
        accepted_frac=float(accept.float().mean()),
        close_abstention=float((~accept[close_mask]).float().mean()) if bool(close_mask.any()) else 0.0,
        close_accepted_acc=(float(correct_t[accept & close_mask].float().mean())
                            if bool((accept & close_mask).any()) else 0.0),
    )


def eval_confidence_method(conf_c, pred_c, y_c, conf_t, pred_t, y_t, pairs):
    correct_t = pred_t == y_t
    close_mask = torch.zeros_like(correct_t)
    for a, b in pairs:
        close_mask |= (y_t == a) | (y_t == b)
    out = dict(
        acc=float(correct_t.float().mean()),
        mean_conf=float(conf_t.mean()),
        ece=ece(conf_t, correct_t),
        brier=float(((conf_t - correct_t.float()) ** 2).mean()),
        auroc=auroc(conf_t, correct_t),
    )
    for target in TARGETS:
        out[f"gate{int(target * 100)}"] = gate_from_conf(
            conf_c, pred_c, y_c, conf_t, pred_t, y_t, target, close_mask)
    return out


def calibration_report(log_c, y_c, log_t, y_t, H_cal, H_te, seed, pairs,
                       run_reference_check=False):
    """Compare raw softmax, temperatures and Platt/risk-Platt gates."""
    res = dict(n_cal=int(y_c.numel()), n_test=int(y_t.numel()))
    p_c = _p_raw(log_c)
    p_t = _p_raw(log_t)
    conf_c, pred_c = p_c.max(1)
    conf_t, pred_t = p_t.max(1)
    res["raw"] = eval_confidence_method(conf_c, pred_c, y_c, conf_t, pred_t, y_t, pairs)
    res["raw"]["params"] = 0
    if run_reference_check:
        # Must reproduce versions_lib.gated_by_precision exactly on the same logits.
        ref = gated_by_precision(log_c, y_c, log_t, y_t, 0.80, pairs)
        got = res["raw"]["gate80"]
        ok = all(abs(ref[k] - got[k]) < 1e-9 for k in
                 ["tau", "abstention", "accepted_acc", "gated_acc",
                  "close_abstention", "close_accepted_acc"])
        res["raw_gate_matches_sprint"] = bool(ok)
        if not ok:
            raise AssertionError(f"raw gate mismatch: {ref} vs {got}")

    # 1) Global temperature (monotone: ranking unchanged, only calibration changes).
    T = fit_temperature(log_c, y_c)
    cc = _p_raw(log_c / T).max(1).values
    ct = _p_raw(log_t / T).max(1).values
    res["temp_global"] = eval_confidence_method(cc, pred_c, y_c, ct, pred_t, y_t, pairs)
    res["temp_global"].update(params=1, T=T,
                              nll_cal=_nll(log_c / T, y_c), nll_test=_nll(log_t / T, y_t))

    # 2) Per-bin temperatures on norm and margin tertiles.
    F_c = risk_signals(log_c, H_cal)
    F_t = risk_signals(log_t, H_te)
    for name, col in [("temp_norm", 0), ("temp_margin", 1)]:
        bc, bt, cuts = tertile_bins(F_c[:, col], F_t[:, col])
        lc2, lt2, ts = temps_per_bin(log_c, y_c, bc, log_t, bt)
        cc = lc2.softmax(1).max(1).values
        ct = lt2.softmax(1).max(1).values
        res[name] = eval_confidence_method(cc, pred_c, y_c, ct, pred_t, y_t, pairs)
        res[name].update(params=3, temps=ts, cuts=cuts)

    # 3) Global Platt scaling of raw confidence -> P(correct).
    correct_c = pred_c == y_c
    lc_raw = _logit(conf_c)
    lt_raw = _logit(conf_t)
    a, b = fit_platt(lc_raw, correct_c)
    pc = torch.sigmoid(a * lc_raw + b)
    pt = torch.sigmoid(a * lt_raw + b)
    res["platt_global"] = eval_confidence_method(pc, pred_c, y_c, pt, pred_t, y_t, pairs)
    res["platt_global"].update(params=2, a=a, b=b)

    # 4) Risk-conditioned Platt: 4 risk params + 3 bins x (a,b) = 10 scalars.
    err_c = (~correct_c).float()
    mu, sd, w, b0 = fit_risk_model(F_c, err_c)
    rc = risk_score(F_c, mu, sd, w, b0)
    rt = risk_score(F_t, mu, sd, w, b0)
    bc, bt, cuts = tertile_bins(rc, rt)
    aks, bks = [], []
    for k in range(3):
        mask = bc == k
        if int(mask.sum()) >= 10:
            ak, bk = fit_platt(lc_raw[mask], correct_c[mask])
        else:
            ak, bk = a, b
        aks.append(ak)
        bks.append(bk)
    ak_t = torch.tensor(aks)[bc]
    bk_t = torch.tensor(bks)[bc]
    pc = torch.sigmoid(ak_t * lc_raw + bk_t)
    ak_te = torch.tensor(aks)[bt]
    bk_te = torch.tensor(bks)[bt]
    pt = torch.sigmoid(ak_te * lt_raw + bk_te)
    res["risk_platt10"] = eval_confidence_method(pc, pred_c, y_c, pt, pred_t, y_t, pairs)
    res["risk_platt10"].update(
        params=10, risk_w=[float(v) for v in w], risk_b0=b0,
        risk_mu=[float(v) for v in mu[0]], risk_sd=[float(v) for v in sd[0]],
        bin_cuts=cuts, platt_a=aks, platt_b=bks,
        calib_error_rate=float(err_c.mean()),
    )
    return res


# --------------------------------------------------------------------------- #
# Main experiment per bench
# --------------------------------------------------------------------------- #
def run_bench(bench, seeds, n_versions=10):
    pairs = [(k, k + 1) for k in range(n_versions - 1)]
    out = {}
    for seed in seeds:
        tasks = build_tasks(seed) if bench == "normal" else build_hard_tasks(seed)
        model = train_all(tasks, "align_act", seed)
        versions = make_versions(tasks, seed, bench=bench, n_versions=n_versions)
        snaps = collect_snapshots(model, versions, seed)
        heads = eval_heads_extended(snaps, seed, n_versions)
        calib = {}
        # Sprint's best head: MLP 2-layer, trained on first 64/version.
        log_c, y_c, log_t, y_t = head_logits("mlp_hidden", snaps, seed, n_versions)
        calib["mlp_hidden"] = calibration_report(
            log_c, y_c, log_t, y_t,
            _cat_pairs([s[64:] for s in snaps["h_tr"]])[0],
            _cat_pairs(snaps["h_te"])[0], seed, pairs,
            run_reference_check=True)
        rf = eval_heads_extended(snaps, seed, n_versions, fit_slice=64)["mlp_hidden"]
        calib["mlp_hidden"]["fit64_acc"] = rf["acc"]
        # Our best fast head: RFF512 on hidden, same split (first 64/version fit).
        log_c, y_c, log_t, y_t, Hcal, Hte, lam = fast_head_logits(snaps, seed, 512, n_versions)
        calib["ridge_rff512"] = calibration_report(
            log_c, y_c, log_t, y_t, Hcal, Hte, seed, pairs, run_reference_check=False)
        calib["ridge_rff512"]["lambda"] = lam
        res = dict(
            distinct_keys=len(set(snaps["keys"])),
            keys=snaps["keys"],
            heads=heads,
            calibration=calib,
        )
        out[str(seed)] = res
        h = heads
        c = calib["mlp_hidden"]
        print(f"[versions:{bench}] seed={seed} "
              f"linear={h['linear_hidden']['acc']:.3f} mlp={h['mlp_hidden']['acc']:.3f} "
              f"ridge={h['ridge_hidden']['acc']:.3f} rff256={h['ridge_rff256']['acc']:.3f} "
              f"rff512={h['ridge_rff512']['acc']:.3f} | "
              f"calib(mlp): raw_abst80={c['raw']['gate80']['abstention']:.3f} "
              f"temp_abst80={c['temp_global']['gate80']['abstention']:.3f} "
              f"risk_abst80={c['risk_platt10']['gate80']['abstention']:.3f} "
              f"raw_ece={c['raw']['ece']:.3f} temp_ece={c['temp_global']['ece']:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="normal", choices=["normal", "hard"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default=os.path.join("..", "mesures"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = run_bench(args.bench, args.seeds)
    path = os.path.join(args.out, f"plateau_versions_{args.bench}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(experiment="versions10_and_calibration", bench=args.bench,
                       seeds=args.seeds, n_versions=10, chance=0.1,
                       protocol="sprint-reconnaissance follow-up 2 (versions_lib)",
                       results=res), fh, indent=2)
    print(f"== versions+calib:{args.bench} -> {path}")


if __name__ == "__main__":
    main()
