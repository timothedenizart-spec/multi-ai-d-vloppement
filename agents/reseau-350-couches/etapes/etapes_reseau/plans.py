"""Construction des plans d'execution par etapes pour la brique 350 couches."""
import os

GUARD_BYTES = 5_800_000_000
DISK_GUARD_BYTES = 2_000_000_000
LOAD = "etapes_reseau.stages"
SCALE = "etapes_reseau.scale_stages"


def packets(start: int, stop: int, size: int):
    out = []
    for s in range(start, stop, size):
        out.append((s, min(stop, s + size)))
    return out


def _prepare(state_dir, task, split, n, seed):
    return {
        "id": "prepare", "label": "sonde d'entree commune",
        "module": LOAD, "func": "prepare_probe",
        "args": {"state_dir": state_dir, "task": task, "split": split, "n": n,
                 "seed": seed},
        "inputs": {}, "outputs": ["x.npy", "y.npy"], "free_inputs": False,
    }


def plan_network(run_dir, state_dir, task=0, split="test", n=64, seed=23,
                 packet=50, guard_bytes=GUARD_BYTES, disk_guard_bytes=DISK_GUARD_BYTES):
    stages = [_prepare(state_dir, task, split, n, seed)]
    prev = None
    for i, (l0, l1) in enumerate(packets(0, 350, packet)):
        sid = f"net_{i:02d}_{l0}_{l1 - 1}"
        inputs = {"x": "ckpt/prepare/x.npy"}
        if prev:
            inputs["logits"] = f"ckpt/{prev}/logits.npy"
        stages.append({
            "id": sid, "label": f"reseau couches {l0}..{l1 - 1} (paquet {packet})",
            "module": LOAD, "func": "network_packet",
            "args": {"state_dir": state_dir, "layer_start": l0, "layer_end": l1},
            "inputs": inputs, "outputs": ["logits.npy"],
            "free_inputs": True, "keep_inputs": ["x"],
        })
        prev = sid
    return {
        "name": f"reseau_reseau_p{packet}", "run_dir": run_dir,
        "guard_bytes": guard_bytes, "disk_guard_bytes": disk_guard_bytes,
        "stages": stages,
        "meta": {"brick": "reseau", "layers": 350, "width": 4096,
                 "packet_layers": packet, "stages": len(stages)},
    }


def plan_group(run_dir, state_dir, group, task, split="test", n=1200, seed=23,
               packet=50, guard_bytes=GUARD_BYTES, disk_guard_bytes=DISK_GUARD_BYTES):
    stages = [_prepare(state_dir, task, split, n, seed)]
    plist = packets(0, 350, packet)
    prev = None
    for i, (l0, l1) in enumerate(plist):
        final = (i == len(plist) - 1)
        sid = f"grp_{i:02d}_{l0}_{l1 - 1}"
        inputs = {"x": "ckpt/prepare/x.npy"}
        if prev:
            inputs["total"] = f"ckpt/{prev}/total.npy"
            inputs["count"] = f"ckpt/{prev}/count.npy"
        if final:
            inputs["y"] = "ckpt/prepare/y.npy"
        outputs = ["total.npy", "count.npy"] + (["logits.npy"] if final else [])
        stages.append({
            "id": sid, "label": f"specialiste {group} couches {l0}..{l1 - 1}",
            "module": LOAD, "func": "group_packet",
            "args": {"state_dir": state_dir, "group": group, "layer_start": l0,
                     "layer_end": l1, "final": final},
            "inputs": inputs, "outputs": outputs,
            "free_inputs": True, "keep_inputs": ["x", "y"],
        })
        prev = sid
    return {
        "name": f"specialiste_{group}_p{packet}", "run_dir": run_dir,
        "guard_bytes": guard_bytes, "disk_guard_bytes": disk_guard_bytes,
        "stages": stages,
        "meta": {"brick": "specialistes", "group": group, "task": task,
                 "packet_layers": packet, "stages": len(stages)},
    }


def plan_selection(run_dir, state_dir, task=0, n=48, seed=0, packet=25,
                   guard_bytes=GUARD_BYTES, disk_guard_bytes=DISK_GUARD_BYTES):
    stages = [{
        "id": "prepare", "label": "sonde et identites de selection",
        "module": LOAD, "func": "selection_prepare",
        "args": {"state_dir": state_dir, "task": task, "n": n, "seed": seed},
        "inputs": {}, "outputs": ["x.npy", "y.npy", "assigned_layers.npy",
                                  "assigned_slots.npy"],
        "free_inputs": False,
    }]
    plist = packets(0, 350, packet)
    keep_prep = ["x", "assigned_layers", "assigned_slots"]
    prep_inputs = {
        "x": "ckpt/prepare/x.npy",
        "assigned_layers": "ckpt/prepare/assigned_layers.npy",
        "assigned_slots": "ckpt/prepare/assigned_slots.npy",
    }
    nb_ids = []
    for i, (l0, l1) in enumerate(plist):
        sid = f"nb_{i:02d}"
        stages.append({
            "id": sid, "label": f"1re selection voisins couches {l0}..{l1 - 1}",
            "module": LOAD, "func": "selection_neighbors_packet",
            "args": {"state_dir": state_dir, "layer_start": l0, "layer_end": l1},
            "inputs": dict(prep_inputs), "outputs": ["cand.npz"],
            "free_inputs": True, "keep_inputs": keep_prep,
        })
        nb_ids.append(sid)
    nb_final_inputs = {f"p{i:02d}": f"ckpt/{sid}/cand.npz" for i, sid in enumerate(nb_ids)}
    nb_final_inputs.update({
        "assigned_layers": "ckpt/prepare/assigned_layers.npy",
        "assigned_slots": "ckpt/prepare/assigned_slots.npy",
    })
    stages.append({
        "id": "nb_final", "label": "fusion tri global exact des voisins",
        "module": LOAD, "func": "selection_neighbors_finalize",
        "args": {"state_dir": state_dir},
        "inputs": nb_final_inputs, "outputs": ["base.json"],
        "free_inputs": True, "keep_inputs": ["assigned_layers", "assigned_slots"],
    })
    sc_inputs = dict(prep_inputs)
    sc_inputs["y"] = "ckpt/prepare/y.npy"
    sc_inputs["base"] = "ckpt/nb_final/base.json"
    keep_sc = keep_prep + ["y", "base"]
    sc_ids = []
    for i, (l0, l1) in enumerate(plist):
        sid = f"sc_{i:02d}"
        stages.append({
            "id": sid, "label": f"criteres de selection couches {l0}..{l1 - 1}",
            "module": LOAD, "func": "selection_score_packet",
            "args": {"state_dir": state_dir, "layer_start": l0, "layer_end": l1},
            "inputs": dict(sc_inputs), "outputs": ["crit.npz"],
            "free_inputs": True, "keep_inputs": keep_sc,
        })
        sc_ids.append(sid)
    sc_final_inputs = {f"p{i:02d}": f"ckpt/{sid}/crit.npz" for i, sid in enumerate(sc_ids)}
    stages.append({
        "id": "sc_final", "label": "score final (standardisation et somme)",
        "module": LOAD, "func": "selection_score_finalize",
        "args": {"state_dir": state_dir},
        "inputs": sc_final_inputs,
        "outputs": ["score.npy", "keys_layers.npy", "keys_slots.npy"],
        "free_inputs": True,
    })
    return {
        "name": f"selection_t{task}_p{packet}", "run_dir": run_dir,
        "guard_bytes": guard_bytes, "disk_guard_bytes": disk_guard_bytes,
        "stages": stages,
        "meta": {"brick": "selection", "task": task, "packet_layers": packet,
                 "stages": len(stages)},
    }


def plan_scale_staged(run_dir, state_dir, weights_dir, width, packet, x_task=0,
                      x_n=64, x_seed=23, guard_bytes=GUARD_BYTES,
                      disk_guard_bytes=DISK_GUARD_BYTES):
    stages = [_prepare(state_dir, x_task, "test", x_n, x_seed)]
    prev = None
    for i, (l0, l1) in enumerate(packets(0, 350, packet)):
        sid = f"sc_{i:02d}_{l0}_{l1 - 1}"
        inputs = {"x": "ckpt/prepare/x.npy"}
        if prev:
            inputs["logits"] = f"ckpt/{prev}/logits.npy"
        stages.append({
            "id": sid, "label": f"echelle largeur {width} couches {l0}..{l1 - 1}",
            "module": SCALE, "func": "scale_packet",
            "args": {"weights_dir": weights_dir, "width": width,
                     "layer_start": l0, "layer_end": l1},
            "inputs": inputs, "outputs": ["logits.npy"],
            "free_inputs": True, "keep_inputs": ["x"],
        })
        prev = sid
    return {
        "name": f"echelle_W{width}_p{packet}", "run_dir": run_dir,
        "guard_bytes": guard_bytes, "disk_guard_bytes": disk_guard_bytes,
        "stages": stages,
        "meta": {"brick": "echelle", "width": width, "layers": 350,
                 "neurons": 350 * width, "packet_layers": packet},
    }


def plan_scale_naive(run_dir, state_dir, weights_dir, width, layers=350, x_task=0,
                     x_n=64, x_seed=23, guard_bytes=GUARD_BYTES,
                     disk_guard_bytes=DISK_GUARD_BYTES):
    stages = [_prepare(state_dir, x_task, "test", x_n, x_seed),
              {
                  "id": "tout_d_un_coup", "label": f"largeur {width} tout en memoire",
                  "module": SCALE, "func": "scale_naive",
                  "args": {"weights_dir": weights_dir, "width": width, "layers": layers},
                  "inputs": {"x": "ckpt/prepare/x.npy"}, "outputs": ["logits.npy"],
                  "free_inputs": True, "keep_inputs": ["x"],
              }]
    return {
        "name": f"echelle_naive_W{width}", "run_dir": run_dir,
        "guard_bytes": guard_bytes, "disk_guard_bytes": disk_guard_bytes,
        "stages": stages,
        "meta": {"brick": "echelle_naive", "width": width, "layers": layers,
                 "neurons": layers * width},
    }
