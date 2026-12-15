"""Etapes du chantier neurones tagues + routeur.

Chaque fonction est appelee dans un processus worker par pulse_essaim.engine.
Les etapes echangent des checkpoints .pt/.json/.npz sur disque. Les calculs
lourds (moyenne d'activation pour les etiquettes, predictions, descriptions du
routeur, pas d'entrainement) passent par moteur_paquets.engine.
"""
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from pulse_etapes.common import (
    FULL_CFG, HALO, MAIN, ckpt, capture_model_state, cpu_only,
    load_json, load_model_from_state, load_state, new_packet_engine,
    packet_descriptors, packet_predict, packet_summary, packet_tag_mean,
    packet_train_steps, save_json, save_state, sha256_bytes, sha256_file,
    tensor_sha,
)
from pulse.model import PulseNet
from pulse.router import Router
from pulse.tasks import N_OUT, build_tasks


def stage_init(ctx):
    cpu_only()
    a = ctx["args"]
    seed = int(a["seed"])
    st = None
    from pulse_etapes.common import build_initial_state
    st = build_initial_state(seed)
    path = os.path.join(ctx["out_dir"], "state.pt")
    save_state(path, st)
    return {
        "metrics": {"seed": seed, "h_init": st["h"], "state_bytes": os.path.getsize(path)},
        "outputs": ["state.pt"],
        "note": "initialisation du modele et du generateur, etat sur disque",
    }


def stage_train_task(ctx):
    t0 = time.time()
    cpu_only()
    a = ctx["args"]
    seed, ti = int(a["seed"]), int(a["task_idx"])
    state = load_state(ctx["inputs"]["state"])
    tasks = build_tasks(seed)
    task = tasks[ti]
    model = load_model_from_state(state, n_out=N_OUT)
    gen = torch.Generator()
    gen.set_state(state["gen_state"].clone())
    torch.set_rng_state(state["rng_state"].clone())
    frozen_cols = state["frozen_cols"].clone()
    cfg = FULL_CFG

    attempts, grown = 0, 0
    packet_metrics = []
    while True:
        if cfg.growth and attempts > 0:
            if model.n_neurons() + MAIN["grow_k"] > MAIN["h_max"]:
                break
            model.grow(MAIN["grow_k"], gen)
            grown += MAIN["grow_k"]
        mask = model.active_mask(task.idx, HALO) if cfg.masked \
            else torch.ones(model.n_neurons(), dtype=torch.bool)
        attempt_no = attempts + 1
        p_train = packet_train_steps(
            model, task, mask, frozen_cols, gen, MAIN["steps"],
            os.path.join(ctx["out_dir"], f"paquets_train_t{ti+1}_a{attempt_no}"),
            comm=cfg.comm)
        packet_metrics.append({"quoi": "train_steps", "tentative": attempt_no, **p_train})
        attempts += 1
        _, train_acc, p_acc = packet_predict(
            model, task, mask, "train", cfg.comm,
            os.path.join(ctx["out_dir"], f"paquets_train_acc_t{ti+1}_a{attempt_no}"))
        packet_metrics.append({"quoi": "train_predict", "tentative": attempt_no, **p_acc})
        if train_acc >= MAIN["threshold"] or attempts >= cfg.attempts:
            break

    mean_act, p_tag = packet_tag_mean(
        model, task, mask, os.path.join(ctx["out_dir"], f"paquets_tag_t{ti+1}"))
    packet_metrics.append({"quoi": "tag_mean", **p_tag})
    model.tag_task(task.idx, mean_act, MAIN["tag_k"])
    n_tags = len(model.tags.get(task.idx, []))
    eval_mask = model.active_mask(task.idx, HALO, workspace=0) if cfg.masked \
        else torch.ones(model.n_neurons(), dtype=torch.bool)
    active = int(mask.sum())
    test_pred, test_acc, p_eval = packet_predict(
        model, task, eval_mask, "test", cfg.comm,
        os.path.join(ctx["out_dir"], f"paquets_eval_t{ti+1}"))
    packet_metrics.append({"quoi": "eval_test", **p_eval})
    acc_after = state["acc_after"]
    acc_after[int(task.idx)] = float(test_acc)

    with torch.no_grad():
        hb = (model.hidden(task.train_x, mask) > 0).float()
        coact = (hb.T @ hb) / hb.shape[0]
        idx = torch.nonzero(mask).flatten()
        if len(idx) > 1:
            sub = model.distances()[idx][:, idx]
            iu = torch.triu_indices(len(idx), len(idx), offset=1)
            d_mean = float(sub[iu[0], iu[1]].mean())
            p = torch.exp(-(sub ** 2) / (model.sigma ** 2))
            p_mean = float(p[iu[0], iu[1]].mean())
        else:
            d_mean = p_mean = 0.0
    if cfg.tag:
        model.update_positions(coact)
    geo = list(state["geo"]) + [dict(
        task=task.idx + 1, name=task.name, mean_dist=d_mean, mean_p=p_mean,
        active=active, neurons=model.n_neurons())]
    row = dict(
        task=task.idx + 1, name=task.name, train_acc=train_acc,
        test_acc=test_acc, steps=MAIN["steps"] * attempts, attempts=attempts,
        neurons=model.n_neurons(), grown=grown, active=active,
        active_frac=active / model.n_neurons(), n_tags=n_tags,
    )
    frozen_cols[task.slice] = True

    state["geo"] = geo
    state["task_results"] = list(state["task_results"]) + [row]
    state["acc_after"] = acc_after
    state["frozen_cols"] = frozen_cols
    model.frozen_cols = frozen_cols.clone()
    state["gen_state"] = gen.get_state().clone()
    state["rng_state"] = torch.get_rng_state().clone()
    state = capture_model_state(model, state)
    state_path = os.path.join(ctx["out_dir"], "state.pt")
    save_state(state_path, state)
    pred_np = test_pred.numpy().astype(np.int64)
    np.save(os.path.join(ctx["out_dir"], f"pred_task_T{ti+1}.npy"), pred_np)
    task_meta = {
        "task": task.idx + 1, "row": row,
        "tags": [(int(i), str(lbl)) for i, lbl in model.tags.get(task.idx, [])],
        "core": [int(i) for i in model.core.get(task.idx, [])],
        "pred_sha": sha256_bytes(pred_np.tobytes()),
        "packets": packet_metrics,
        "compute_s": time.time() - t0,
    }
    save_json(os.path.join(ctx["out_dir"], "task.json"), task_meta)
    return {
        "metrics": {
            "task": task.idx + 1, "test_acc": test_acc, "train_acc": train_acc,
            "attempts": attempts, "neurons": model.n_neurons(),
            "n_tags": n_tags, "packets_used": [m.get("packets") for m in packet_metrics],
            "max_packet_units": max((m.get("max_packet_units") or 0) for m in packet_metrics),
            "packet_units_sum": sum(sum(m.get("packet_units", [])) for m in packet_metrics),
            "compute_s": time.time() - t0,
        },
        "alloc_bytes": int(1024 * 1024),
        "outputs": ["state.pt", "task.json", f"pred_task_T{ti+1}.npy"],
        "note": "entrainement + etiquetage + evaluation de la tache, par paquets",
    }


def stage_retention(ctx):
    t0 = time.time()
    cpu_only()
    a = ctx["args"]
    seed = int(a["seed"])
    state = load_state(ctx["inputs"]["state"])
    model = load_model_from_state(state, n_out=N_OUT)
    tasks = build_tasks(seed)
    acc_after = {int(k): float(v) for k, v in state["acc_after"].items()}
    rows, preds, packets = [], [], []
    for task in tasks:
        mask = model.active_mask(task.idx, HALO, workspace=0) if FULL_CFG.masked \
            else torch.ones(model.n_neurons(), dtype=torch.bool)
        pred, final, ps = packet_predict(
            model, task, mask, "test", FULL_CFG.comm,
            os.path.join(ctx["out_dir"], f"paquets_retention_T{task.idx+1}"))
        packets.append(ps)
        preds.append(pred.numpy().astype(np.int64))
        rows.append(dict(task=task.idx + 1, name=task.name,
                         acc_after=acc_after[int(task.idx)], acc_final=final,
                         drop=acc_after[int(task.idx)] - final))
    arr = np.stack(preds, 0)
    np.savez(os.path.join(ctx["out_dir"], "retention_preds.npz"), retention_preds=arr)
    save_json(os.path.join(ctx["out_dir"], "retention.json"), rows)
    return {
        "metrics": {"retention_mean": float(np.mean([r["acc_final"] for r in rows])),
                    "packets_used": [p["packets"] for p in packets],
                    "compute_s": time.time() - t0},
        "outputs": ["retention.json", "retention_preds.npz"],
        "note": "retention des 8 taches, predictions par paquets d'exemples",
    }


def stage_router_train(ctx):
    t0 = time.time()
    cpu_only()
    a = ctx["args"]
    seed = int(a["seed"])
    tasks = build_tasks(seed)
    # Meme ordre que pulse.router.train_router : manuel_seed puis creation du MLP,
    # puis descriptions issues d'un generateur local.
    torch.manual_seed(seed)
    net = Router(len(tasks))
    d, y, p_desc = packet_descriptors(
        tasks, "train", subsets=24, batch=64, seed=seed,
        workdir=os.path.join(ctx["out_dir"], "paquets_descriptors_train"))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(600):
        perm = torch.randperm(d.shape[0])
        for s in range(0, d.shape[0], 128):
            b = perm[s:s + 128]
            loss = F.cross_entropy(net(d[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    state_path = os.path.join(ctx["out_dir"], "router.pt")
    ckpt.save_torch(state_path, net.state_dict())
    save_json(os.path.join(ctx["out_dir"], "router_train.json"),
              {"params": sum(p.numel() for p in net.parameters()),
               "desc_sha": sha256_bytes(d.numpy().tobytes()),
               "packets": p_desc, "compute_s": time.time() - t0})
    return {
        "metrics": {"router_params": sum(p.numel() for p in net.parameters()),
                    "desc_packets": p_desc["packets"],
                    "desc_max_packet_units": p_desc["max_packet_units"],
                    "compute_s": time.time() - t0},
        "outputs": ["router.pt", "router_train.json"],
        "note": "routeur MLP 52->48->12, descriptions calculees par paquets",
    }


def stage_router_eval(ctx):
    t0 = time.time()
    cpu_only()
    a = ctx["args"]
    seed = int(a["seed"])
    tasks = build_tasks(seed)
    state = load_state(ctx["inputs"]["state"])
    model = load_model_from_state(state, n_out=N_OUT)
    net = Router(len(tasks))
    net.load_state_dict(ckpt.load_torch(ctx["inputs"]["router"]))
    d, ytrue, p_desc = packet_descriptors(
        tasks, "test", subsets=12, batch=64, seed=seed + 999,
        workdir=os.path.join(ctx["out_dir"], "paquets_descriptors_eval"))
    with torch.no_grad():
        pred = net(d).argmax(1)
    r_acc = float((pred == ytrue).float().mean())

    routing = []
    pipe_preds = []
    packets = [p_desc]
    for task in tasks:
        sel = pred[ytrue == task.idx].mode().values.item()
        mask = model.active_mask(sel, HALO, workspace=0) if FULL_CFG.masked \
            else torch.ones(model.n_neurons(), dtype=torch.bool)
        ppred, pacc, ps = packet_predict(
            model, task, mask, "test", FULL_CFG.comm,
            os.path.join(ctx["out_dir"], f"paquets_pipeline_T{task.idx+1}"))
        packets.append(ps)
        pipe_preds.append(ppred.numpy().astype(np.int64))
        routing.append(dict(task=task.idx + 1, name=task.name, selected=int(sel) + 1,
                            correct=bool(sel == task.idx), pipeline_acc=pacc,
                            n_tags=len(model.tags.get(sel, []))))
    pipe_arr = np.stack(pipe_preds, 0)
    np.savez(os.path.join(ctx["out_dir"], "pipeline_preds.npz"),
             pipeline_preds=pipe_arr)
    out = {
        "router_acc": r_acc,
        "router_pred": pred.numpy().astype(np.int64).tolist(),
        "router_ytrue": ytrue.numpy().astype(np.int64).tolist(),
        "routing": routing,
        "desc_packets": p_desc,
        "packets_used": [p["packets"] for p in packets],
        "compute_s": time.time() - t0,
    }
    save_json(os.path.join(ctx["out_dir"], "router.json"), out)
    return {
        "metrics": {"router_acc": r_acc, "compute_s": time.time() - t0,
                    "packets_used": [p["packets"] for p in packets]},
        "outputs": ["router.json", "pipeline_preds.npz"],
        "note": "evaluation du routeur + decisions + predictions du pipeline",
    }


def stage_finalize(ctx):
    cpu_only()
    a = ctx["args"]
    seed = int(a["seed"])
    run_dir = ctx["run_dir"]
    state = load_state(ctx["inputs"]["state"])
    model = load_model_from_state(state, n_out=N_OUT)
    router = load_json(os.path.join(run_dir, "ckpt", "router_eval", "router.json"))
    learning = list(state["task_results"])
    retention = load_json(os.path.join(run_dir, "ckpt", "retention", "retention.json"))
    geo = list(state["geo"])
    task_preds = []
    for ti in range(8):
        p = os.path.join(run_dir, "ckpt", f"train_T{ti+1}", f"pred_task_T{ti+1}.npy")
        task_preds.append(np.load(p))
    task_preds = np.stack(task_preds, 0)
    ret_preds = np.load(os.path.join(run_dir, "ckpt", "retention",
                                     "retention_preds.npz"))["retention_preds"]
    pipe_preds = np.load(os.path.join(run_dir, "ckpt", "router_eval",
                                      "pipeline_preds.npz"))["pipeline_preds"]
    np.savez(os.path.join(ctx["out_dir"], "predictions.npz"),
             task_preds=task_preds, retention_preds=ret_preds,
             pipeline_preds=pipe_preds)
    result = {
        "seed": seed,
        "h_final": int(state["h"]),
        "params": sum(p.numel() for p in model.parameters()),
        "tags": {str(k): [list(x) for x in v] for k, v in state["tags"].items()},
        "core": {str(k): list(v) for k, v in state["core"].items()},
        "learning": learning,
        "retention": retention,
        "geo": geo,
        "routing": router["routing"],
        "router_acc": router["router_acc"],
        "router_pred": router["router_pred"],
        "router_ytrue": router["router_ytrue"],
        "weight_shas": {
            "W_in": tensor_sha(state["W_in"]), "b_in": tensor_sha(state["b_in"]),
            "W_out": tensor_sha(state["W_out"]), "b_out": tensor_sha(state["b_out"]),
            "pos": tensor_sha(state["pos"]), "Cw": tensor_sha(state["Cw"]),
        },
        "prediction_shas": {
            "task_preds": sha256_bytes(task_preds.tobytes()),
            "retention_preds": sha256_bytes(ret_preds.tobytes()),
            "pipeline_preds": sha256_bytes(pipe_preds.tobytes()),
        },
        "labels_sha": sha256_bytes(repr({
            str(k): [list(x) for x in v] for k, v in state["tags"].items()
        }).encode("utf-8")),
    }
    save_json(os.path.join(ctx["out_dir"], "result.json"), result)
    return {
        "metrics": {"H": result["h_final"], "labels_sha": result["labels_sha"],
                    "task_preds_sha": result["prediction_shas"]["task_preds"],
                    "retention_preds_sha": result["prediction_shas"]["retention_preds"],
                    "pipeline_preds_sha": result["prediction_shas"]["pipeline_preds"]},
        "outputs": ["result.json", "predictions.npz"],
        "note": "assemblage final : etiquettes, decisions du routeur, predictions",
    }
