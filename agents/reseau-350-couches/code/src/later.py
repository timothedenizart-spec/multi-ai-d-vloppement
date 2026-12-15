"""Later stages: router, second selective phase, LSTM corrector, final evaluation."""
import json
import os
import time

import numpy as np

from . import config as C
from . import corpus
from .lstm import LSTMCorrector, make_sequences
from .network import Net, group_forward, softmax
from .router import (Router, build_fingerprints, build_identity_fingerprints, fingerprint,
                     identity_fingerprint, identity_templates)
from .selection import (build_group, evaluate_group, first_selection, identity_neurons,
                        probe_batch, task_complexity, train_group)
from .stages import DATA_PATH, _mem_kb, load_pool, write_report

IDENT_PATH = os.path.join(C.STATE, "identities.json")
GROUPS_PATH = os.path.join(C.STATE, "groups.json")
ROUTER_PATH = os.path.join(C.STATE, "router.npz")
ROUTER2_PATH = os.path.join(C.STATE, "router_after_phase2.npz")


def load_memory() -> dict:
    with open(IDENT_PATH) as fh:
        return json.load(fh)


def save_memory(payload: dict) -> None:
    with open(IDENT_PATH, "w") as fh:
        json.dump(payload, fh, indent=2)


# ------------------------------------------------------------------ router
def stage_router(label: str = "after_phase1") -> dict:
    data = corpus.load_datasets(DATA_PATH)
    t0 = time.perf_counter()
    xtr, ytr = build_fingerprints(data, "train", per_task=240)
    router = Router()
    train = router.fit(xtr, ytr)
    out = {"label": label, "train": train, "splits": {}}
    for split in ("train", "val", "test"):
        x, y = build_fingerprints(data, split, per_task=120, seed=9)
        _, p = router.forward(x)
        pred = p.argmax(1)
        per_task = {}
        for task in C.TASKS:
            sel = y == C.TASKS.index(task)
            per_task[C.TASK_NAMES[task]] = round(float((pred[sel] == y[sel]).mean()), 4)
        out["splits"][split] = {"accuracy": round(float((pred == y).mean()), 4),
                                "per_task": per_task, "n": int(y.size)}
    # "no identity matches well enough" signal, measured on an unknown input
    rng = np.random.default_rng(3)
    noise = np.stack([fingerprint(rng.standard_normal((8, C.DIM_INTERNAL)).astype(np.float32))
                      for _ in range(60)])
    _, pn = router.forward(noise)
    dist = np.linalg.norm(noise[:, None, :] - router.centroids[None, :, :], axis=2).min(1)
    out["unknown_probe"] = {
        "max_confidence_mean": round(float(pn.max(1).mean()), 4),
        "fraction_below_prob_threshold": round(float((pn.max(1) < C.ROUTER_THRESHOLD).mean()), 4),
        "fraction_rejected_by_distance": round(float((dist > router.dist_threshold).mean()), 4),
        "distance_threshold": round(router.dist_threshold, 4),
        "distance_mean": round(float(dist.mean()), 4),
        "threshold": C.ROUTER_THRESHOLD,
    }
    for split in ("train", "val", "test"):
        x, y = build_fingerprints(data, split, per_task=120, seed=9)
        d = np.linalg.norm(x[:, None, :] - router.centroids[None, :, :], axis=2).min(1)
        out["splits"][split]["rejected_by_distance"] = round(float((d > router.dist_threshold).mean()), 4)
    router.save(ROUTER_PATH)
    out["seconds"] = round(time.perf_counter() - t0, 1)
    write_report(f"router_{label}.json", out)
    print(json.dumps(out, indent=2))
    return out


# ------------------------------------------------------------------ router after phase 2
def stage_router_after_phase2() -> dict:
    """Retrain the router on the updated identities, calibrate the rejection on validation."""
    data = corpus.load_datasets(DATA_PATH)
    net = Net()
    memory = load_memory()["identities"]
    t0 = time.perf_counter()
    templates = identity_templates(net, memory)
    dim = 2 * C.DIM_INTERNAL + len(C.TASKS)
    xtr, ytr = build_identity_fingerprints(data, "train", templates, per_task=240)
    xva, yva = build_identity_fingerprints(data, "val", templates, per_task=120, seed=9)
    xte, yte = build_identity_fingerprints(data, "test", templates, per_task=120, seed=9)
    router = Router(dim=dim)
    train = router.fit(xtr, ytr, calib_x=xva)
    out = {"label": "after_phase2", "router_input": dim, "train": train, "splits": {}}
    for split, (x, y) in (("train", (xtr, ytr)), ("val", (xva, yva)), ("test", (xte, yte))):
        _, p = router.forward(x)
        pred = p.argmax(1)
        d = np.linalg.norm(x[:, None, :] - router.centroids[None, :, :], axis=2).min(1)
        per_task = {}
        for task in C.TASKS:
            sel = y == C.TASKS.index(task)
            per_task[C.TASK_NAMES[task]] = round(float((pred[sel] == y[sel]).mean()), 4)
        out["splits"][split] = {
            "accuracy": round(float((pred == y).mean()), 4),
            "per_task": per_task, "n": int(y.size),
            "rejected_by_distance": round(float((d > router.dist_threshold).mean()), 4),
            "false_reject_rate": round(float((d > router.dist_threshold).mean()), 4),
            "confidence_min": round(float(p.max(1).min()), 4)}
    # noise: 200 unknown inputs, same feature builder as the real inputs
    rng = np.random.default_rng(3)
    noise = np.stack([identity_fingerprint(rng.standard_normal((8, C.DIM_INTERNAL)).astype(np.float32),
                                           templates) for _ in range(200)])
    _, pn = router.forward(noise)
    dn = np.linalg.norm(noise[:, None, :] - router.centroids[None, :, :], axis=2).min(1)
    out["unknown_probe"] = {
        "n": int(noise.shape[0]),
        "fraction_rejected_by_distance": round(float((dn > router.dist_threshold).mean()), 4),
        "fraction_below_prob_threshold": round(float((pn.max(1) < C.ROUTER_THRESHOLD).mean()), 4),
        "detection_rate": round(float((dn > router.dist_threshold).mean()), 4),
        "max_confidence_mean": round(float(pn.max(1).mean()), 4),
        "distance_mean": round(float(dn.mean()), 4),
        "distance_threshold": round(router.dist_threshold, 4),
    }
    out["identity_templates"] = {C.TASK_NAMES[t]: round(float(np.linalg.norm(templates[t])), 4)
                                 for t in templates}
    router.save(ROUTER2_PATH)
    out["seconds"] = round(time.perf_counter() - t0, 1)
    write_report("router_after_phase2.json", out)
    print(json.dumps(out, indent=2))
    return out


# ------------------------------------------------------------------ phase 2
def stage_phase2(only: int | None = None) -> dict:
    data = corpus.load_datasets(DATA_PATH)
    net = Net()
    mem_payload = load_memory()
    memory = mem_payload["identities"]
    groups = {}
    if os.path.exists(GROUPS_PATH):
        with open(GROUPS_PATH) as fh:
            groups = json.load(fh)
    previous = {}
    if os.path.exists(os.path.join(C.REPORTS, "phase2.json")):
        with open(os.path.join(C.REPORTS, "phase2.json")) as fh:
            previous = json.load(fh)
    report = {"tasks": dict(previous.get("tasks", {})), "retention": {}}
    # baseline of the selective path before any phase-2 training
    baseline = dict(previous.get("baseline_first_selection_test", {}))
    for task in ([only] if only is not None else C.TASKS):
        xt, yt = probe_batch(data, task, "test", 1200, seed=21)
        g = first_selection(net, memory, task, xt)
        baseline[C.TASK_NAMES[task]] = round(evaluate_group(net, g, xt, yt)["acc"], 4) if g else 0.0
    report["baseline_first_selection_test"] = baseline
    for task in ([only] if only is not None else C.TASKS):
        name = C.TASK_NAMES[task]
        t0 = time.perf_counter()
        comp = task_complexity(net, memory, task, data)
        built = build_group(net, memory, task, data, comp["budget"])
        group = built["group"]
        xv, yv = probe_batch(data, task, "val", 1200, seed=22)
        before = evaluate_group(net, group, xv, yv)
        res = train_group(net, group, data, task, C.PHASE2_CYCLES)
        after = evaluate_group(net, group, xv, yv)
        xt, yt = probe_batch(data, task, "test", 1200, seed=23)
        test = evaluate_group(net, group, xt, yt)
        # identity update after the selective cycles (spec section 12)
        probe_x, probe_y = probe_batch(data, task, "train", 64, seed=24)
        new_mem = net.assign_identities({task: (probe_x, probe_y)}, top_k=6, restrict=group)
        memory = net.merge_memory(memory, new_mem, f"phase2_{name}")
        groups[name] = {str(l): [int(s) for s in idx] for l, idx in group.items()}
        report["tasks"][name] = {
            "complexity": comp,
            "group": {k: v for k, v in built.items() if k != "group"},
            "group_size": int(sum(len(v) for v in group.values())),
            "layers_involved": len(group),
            "val_before": round(before["acc"], 4),
            "val_after": round(after["acc"], 4),
            "test_after": round(test["acc"], 4),
            "curve": res["curve"],
            "losses": res["losses"],
            "evolution": res["events"],
            "seconds": round(time.perf_counter() - t0, 1),
        }
        print(name, json.dumps(report["tasks"][name], indent=2)[:600], flush=True)
    # retention: every task re-measured after all selective phases
    retention = {}
    for task in C.TASKS:
        name = C.TASK_NAMES[task]
        if name not in groups:
            continue
        xt, yt = probe_batch(data, task, "test", 1200, seed=23)
        g = {int(l): np.asarray(v, dtype=np.int64) for l, v in groups[name].items()}
        acc = evaluate_group(net, g, xt, yt)["acc"]
        retention[name] = {"after_phase1_first_selection": baseline.get(name, 0.0),
                           "after_phase2": round(acc, 4),
                           "delta": round(acc - baseline.get(name, 0.0), 4)}
    report["retention"] = retention
    mem_payload["identities"] = memory
    save_memory(mem_payload)
    with open(GROUPS_PATH, "w") as fh:
        json.dump(groups, fh)
    net.save()
    report["identities_total"] = len(memory)
    report["neurons_with_identity"] = int(sum(len(r["neurons"]) for r in memory.values()))
    report["neurons_created_total"] = int(net.meta["created_neurons"])
    report["vmhwm_kb"] = _mem_kb("VmHWM:")
    write_report("phase2.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "tasks"}, indent=2))
    return report


# ------------------------------------------------------------------ LSTM
def _lstm_epochs(model: LSTMCorrector, X, Y, L, epochs: int, seed: int) -> dict:
    """Train on shuffled batches of whole sequences; every example is seen every epoch."""
    n = X.shape[1]
    rng = np.random.default_rng(C.SEED + 7 + seed)
    losses, steps = [], 0
    for _ in range(epochs):
        order = rng.permutation(n)
        ep = []
        for start in range(0, n, C.LSTM_BATCH):
            idx = order[start:start + C.LSTM_BATCH]
            m = model.step(X[:, idx], L[:, idx], Y[:, idx])
            ep.append(m["loss"])
            steps += 1
        losses.append(round(float(np.mean(ep)), 4))
    return {"losses": losses, "steps": steps,
            "examples_per_epoch": int(n * X.shape[0])}


def stage_lstm_legacy() -> dict:
    """Reproduce the first-pass protocol exactly (96 sequences, 60 single steps, 1 200 test
    examples, last-step metric) so the before and the after are measured on the same machine."""
    data = corpus.load_datasets(DATA_PATH)
    net = Net()
    with open(GROUPS_PATH) as fh:
        groups = json.load(fh)
    out = {"protocol": "first pass: 96 sequences of 12, 60 single steps, 1200 test examples",
           "tasks": {}}
    for task in C.TASKS:
        name = C.TASK_NAMES[task]
        group = {int(l): np.asarray(v, dtype=np.int64) for l, v in groups[name].items()}
        xtr, ytr = probe_batch(data, task, "train", 2400, seed=31)
        logits_tr, _, _ = group_forward(net, group, xtr)
        p_tr = softmax(logits_tr)
        model = LSTMCorrector()
        t0 = time.perf_counter()
        for ep in range(C.LSTM_EPOCHS):
            X, Y, L = make_sequences(p_tr, ytr, logits_tr, task, seed=ep, n_seq=96)
            model.step(X, L, Y)
        xte, yte = probe_batch(data, task, "test", 1200, seed=23)
        logits_te, _, _ = group_forward(net, group, xte)
        p_te = softmax(logits_te)
        Xte, Yte, central = make_sequences(p_te, yte, logits_te, task, seed=99)
        corrected = model.correct(Xte, central)
        before = float((central[-1].argmax(1) == Yte[-1]).mean())
        after = float((corrected[-1].argmax(1) == Yte[-1]).mean())
        out["tasks"][name] = {"test_acc_before": round(before, 4),
                              "test_acc_after": round(after, 4),
                              "delta": round(after - before, 4),
                              "n_test": int(Yte[-1].size),
                              "sequences": 96, "epochs": C.LSTM_EPOCHS,
                              "seconds": round(time.perf_counter() - t0, 1)}
        print(name, out["tasks"][name], flush=True)
    write_report("lstm_legacy.json", out)
    return out


def stage_lstm() -> dict:
    """Train the corrector on the whole training split, guard it on internal validation,
    then measure it on the whole test split (all examples, not a 96-sequence probe)."""
    data = corpus.load_datasets(DATA_PATH)
    net = Net()
    with open(GROUPS_PATH) as fh:
        groups = json.load(fh)
    previous = {}
    if os.path.exists(os.path.join(C.REPORTS, "lstm.json")):
        with open(os.path.join(C.REPORTS, "lstm.json")) as fh:
            previous = json.load(fh).get("tasks", {})
    report = {"tasks": {}, "protocol": {"sequences": "non-overlapping, full coverage",
                                        "selection": "internal validation split of train",
                                        "test": "entire test split"}}
    for task in C.TASKS:
        name = C.TASK_NAMES[task]
        group = {int(l): np.asarray(v, dtype=np.int64) for l, v in groups[name].items()}
        t0 = time.perf_counter()
        xtr, ytr = data[f"{name}_train_x"], data[f"{name}_train_y"]
        logits_tr, _, _ = group_forward(net, group, xtr)
        p_tr = softmax(logits_tr)
        X, Y, L = make_sequences(p_tr, ytr, logits_tr, task, seed=0)
        model = LSTMCorrector()
        norm = model.set_normalizer(X)
        n_seq = X.shape[1]
        trained = _lstm_epochs(model, X, Y, L, C.LSTM_EPOCHS, seed=task)
        # the guard reads the validation split, whose books are not in the training split:
        # a gain on the training books alone did not protect the assoc task from book shift
        xva, yva = data[f"{name}_val_x"], data[f"{name}_val_y"]
        logits_va, _, _ = group_forward(net, group, xva)
        p_va = softmax(logits_va)
        Xv, Yv, Lv = make_sequences(p_va, yva, logits_va, task, seed=2)
        guard = model.calibrate(Xv, Lv[-1], Yv[-1])
        xte, yte = data[f"{name}_test_x"], data[f"{name}_test_y"]
        logits_te, _, _ = group_forward(net, group, xte)
        p_te = softmax(logits_te)
        Xte, Yte, central = make_sequences(p_te, yte, logits_te, task, seed=1)
        corrected = model.correct(Xte, central)
        pred_b = central.argmax(2)
        pred_a = corrected.argmax(2)
        ok_b = pred_b == Yte
        ok_a = pred_a == Yte
        model.save(os.path.join(C.STATE, f"lstm_{name}.npz"))
        prev = previous.get(name, {})
        report["tasks"][name] = {
            "normalisation": norm,
            "coverage": {"sequences": int(n_seq), "examples": int(n_seq * X.shape[0]),
                         "first_pass_sequences": 96,
                         "first_pass_examples": 1152,
                         "fit_sequences": int(n_seq), "guard_sequences": int(Xv.shape[1]),
                         "guard_split": "validation split (books absent from train)"},
            "training": {"epochs": C.LSTM_EPOCHS, "steps": trained["steps"],
                         "examples_per_epoch": trained["examples_per_epoch"],
                         "loss_first": trained["losses"][0],
                         "loss_last": trained["losses"][-1],
                         "loss_curve": trained["losses"][::max(1, len(trained["losses"]) // 10)]},
            "guard": {"validation_before": guard["before"],
                      "validation_after": guard["after"],
                      "alpha": guard["alpha"], "applied": guard["applied"],
                      "table": guard["table"]},
            "test_n": int(Yte.size),
            "test_n_examples": int(Yte.size),
            "test_acc_before": round(float(ok_b.mean()), 4),
            "test_acc_after": round(float(ok_a.mean()), 4),
            "delta": round(float(ok_a.mean() - ok_b.mean()), 4),
            "errors_fixed": int(((~ok_b) & ok_a).sum()),
            "correct_broken": int((ok_b & (~ok_a)).sum()),
            "first_pass": {"test_acc_before": prev.get("test_acc_before"),
                           "test_acc_after": prev.get("test_acc_after"),
                           "n_test": prev.get("n_test")},
            "seconds": round(time.perf_counter() - t0, 1),
        }
        print(name, json.dumps({k: report["tasks"][name][k] for k in
                                ("coverage", "guard", "test_acc_before", "test_acc_after",
                                 "delta", "seconds")}), flush=True)
    write_report("lstm.json", report)
    return report


# ------------------------------------------------------------------ evaluation
def _linear_baseline(data: dict) -> dict:
    """Reference: plain softmax regression on the same 350-dim encoding."""
    X, Y, T = load_pool(data)
    rng = np.random.default_rng(5)
    idx = rng.choice(X.shape[0], size=8000, replace=False)
    W = np.zeros((C.DIM_INTERNAL, C.K_JOINT), dtype=np.float32)
    b = np.zeros(C.K_JOINT, dtype=np.float32)
    for ep in range(60):
        logits = X[idx] @ W + b
        p = softmax(logits)
        d = p.copy()
        d[np.arange(idx.size), Y[idx]] -= 1.0
        d /= idx.size
        W -= 0.5 * (X[idx].T @ d)
        b -= 0.5 * d.sum(0)
    out = {}
    for task in C.TASKS:
        name = C.TASK_NAMES[task]
        x = data[f"{name}_test_x"]
        y = data[f"{name}_test_y"]
        acc = float(((x @ W + b).argmax(1) == y).mean())
        out[name] = round(acc, 4)
    return out


def _full_network_baseline(net: Net, data: dict, n: int = 200) -> dict:
    """Phase-1 state used as a whole: all 350 layers, all neurons, one joint prediction."""
    out = {}
    for task in C.TASKS:
        name = C.TASK_NAMES[task]
        x, y = probe_batch(data, task, "test", n, seed=41)
        logits = np.tile(net.gbias, (x.shape[0], 1))
        for l in range(C.LAYERS):
            k = int(net.active[l])
            z = x @ net.reps[l, :k].T
            a = np.maximum(z, 0.0)
            logits += a @ net.outw[l, :k] + net.outb[l]
        out[name] = round(float((logits.argmax(1) == y).mean()), 4)
    return out


def stage_eval() -> dict:
    data = corpus.load_datasets(DATA_PATH)
    net = Net()
    mem_payload = load_memory()
    memory = mem_payload["identities"]
    with open(GROUPS_PATH) as fh:
        groups = json.load(fh)
    router_path = ROUTER2_PATH if os.path.exists(ROUTER2_PATH) else ROUTER_PATH
    router = Router.load(router_path)
    t0 = time.perf_counter()
    report = {"tasks": {}, "router": {}, "baselines": {},
              "router_model": os.path.basename(router_path)}
    report["baselines"]["linear_softmax_on_encoding"] = _linear_baseline(data)
    report["baselines"]["full_network_phase1"] = _full_network_baseline(net, data)
    for task in C.TASKS:
        name = C.TASK_NAMES[task]
        x, y = probe_batch(data, task, "test", 1200, seed=23)
        templates = identity_templates(net, memory)
        fp = identity_fingerprint(x, templates) if router.w1.shape[0] != 2 * C.DIM_INTERNAL \
            else fingerprint(x)
        routed = router.route(fp)
        group = {int(l): np.asarray(v, dtype=np.int64) for l, v in groups[name].items()}
        t1 = time.perf_counter()
        logits, acts, _ = group_forward(net, group, x)
        p = softmax(logits)
        acc = float((p.argmax(1) == y).mean())
        model = LSTMCorrector.load(os.path.join(C.STATE, f"lstm_{name}.npz"))
        Xc, Yc, central = make_sequences(p, y, logits, task, seed=77)
        corrected = model.correct(Xc, central)
        acc_corr = float((corrected.argmax(2) == Yc).mean())
        report["tasks"][name] = {
            "router_task": routed["task_name"],
            "router_correct": bool(routed["task"] == task),
            "router_confidence": routed["confidence"],
            "group_size": int(sum(len(v) for v in group.values())),
            "layers_involved": len(group),
            "acc_central": round(acc, 4),
            "acc_with_lstm": round(acc_corr, 4),
            "seconds": round(time.perf_counter() - t1, 3),
            "transmissions_per_cycle": int(sum(len(v) for v in group.values()) * C.N_OUTPUTS),
        }
    rep = "router_after_phase2.json" if router_path == ROUTER2_PATH else "router_after_phase1.json"
    with open(os.path.join(C.REPORTS, rep)) as fh:
        rr = json.load(fh)
    report["router"] = {"model": rep, "threshold": C.ROUTER_THRESHOLD,
                        "accuracy_test": rr["splits"]["test"],
                        "unknown_probe": rr.get("unknown_probe", {}),
                        "distance_threshold": rr["train"].get("distance_threshold")}
    report["neurons_created_total"] = int(net.meta["created_neurons"])
    report["total_neurons_live"] = int(net.active.sum())
    report["vmhwm_kb"] = _mem_kb("VmHWM:")
    report["seconds"] = round(time.perf_counter() - t0, 1)
    write_report("eval.json", report)
    print(json.dumps(report, indent=2))
    return report
