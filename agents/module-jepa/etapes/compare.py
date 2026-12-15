"""Comparaison d'invariance : execution directe contre execution par etapes/paquets.

Verifie :
  - egalite au bit pres des tableaux (targets, z_hats, z_pool, blanchiment) ;
  - egalite exacte des scalaires (perte latente, evaluation, pas d'entrainement) ;
  - egalite au bit pres des poids finaux (LM + JEPA + buffers).
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def compare_arrays(a, b, name):
    a = np.asarray(a)
    b = np.asarray(b)
    same_shape = a.shape == b.shape
    if not same_shape:
        return {
            "identique_bits": False, "max_abs_diff": None,
            "shape_direct": list(a.shape), "shape_etapes": list(b.shape),
        }
    same_dtype = a.dtype == b.dtype
    same_bytes = bool(np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {
        "identique_bits": bool(same_dtype and same_bytes),
        "max_abs_diff": float(diff.max()) if diff.size else 0.0,
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "sha256_direct": _sha(a),
        "sha256_etapes": _sha(b),
    }


def compare_scalars(a, b, name):
    keys = sorted(set(a) | set(b))
    out = {}
    all_eq = True
    for k in keys:
        va, vb = a.get(k), b.get(k)
        if isinstance(va, float) and isinstance(vb, float):
            eq = va == vb
            ecart = abs(va - vb)
        else:
            eq = va == vb
            ecart = 0.0 if eq else None
        all_eq = all_eq and bool(eq)
        out[k] = {"direct": va, "etapes": vb, "ecart": ecart, "identique": bool(eq)}
    return {"champs": out, "identique": bool(all_eq)}


def _load_torch_state(path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


def compare_states(path_a, path_b):
    import torch

    a = _load_torch_state(path_a)
    b = _load_torch_state(path_b)
    out = {"step_direct": a.get("step"), "step_etapes": b.get("step"),
           "step_identique": a.get("step") == b.get("step")}
    all_eq = out["step_identique"]
    max_diff = 0.0
    n_tensors = 0
    n_values = 0
    diffs = {}
    for part in ("lm", "jepa"):
        sa, sb = a[part], b[part]
        assert set(sa.keys()) == set(sb.keys()), f"cles differentes dans {part}"
        for k in sorted(sa.keys()):
            ta, tb = sa[k].detach().cpu().contiguous(), sb[k].detach().cpu().contiguous()
            n_tensors += 1
            n_values += int(ta.numel())
            eq = bool(ta.dtype == tb.dtype and ta.shape == tb.shape
                      and ta.numpy().tobytes() == tb.numpy().tobytes())
            if not eq:
                all_eq = False
                d = float((ta.float() - tb.float()).abs().max().item()) if ta.shape == tb.shape else None
                max_diff = max(max_diff, d if d is not None else float("inf"))
                diffs[f"{part}.{k}"] = d
    out.update({
        "nb_tenseurs": n_tensors,
        "nb_valeurs": n_values,
        "tous_identiques_bits": bool(all_eq),
        "ecart_max": float(max_diff),
        "tenseurs_differents": diffs,
        "parties_comparees": ["lm", "jepa"],
    })
    return out


def compare_all(direct_dir, index_path, out_path=None, verbose=True):
    with open(index_path, encoding="utf-8") as f:
        index = json.load(f)
    elements = {}
    for name, fname in (("targets", "targets.npy"), ("z_hats", "z_hats.npy"),
                        ("z_pool", "z_pool.npy"), ("whitening", "whitening.npy")):
        da = np.load(os.path.join(direct_dir, fname))
        db = np.load(index[name])
        elements[name] = compare_arrays(da, db, name)
    with open(os.path.join(direct_dir, "latent_loss.json"), encoding="utf-8") as f:
        dl = json.load(f)
    with open(index["latent_loss"], encoding="utf-8") as f:
        el = json.load(f)
    with open(os.path.join(direct_dir, "eval.json"), encoding="utf-8") as f:
        de = json.load(f)
    with open(index["eval"], encoding="utf-8") as f:
        ee = json.load(f)
    scalaires = {
        "latent_loss": compare_scalars(dl, el, "latent_loss"),
        "eval": compare_scalars(de, ee, "eval"),
    }
    with open(os.path.join(direct_dir, "direct.json"), encoding="utf-8") as f:
        direct_info = json.load(f)
    with open(os.path.join(os.path.dirname(os.path.abspath(index_path)), "etapes_resultats.json"),
              encoding="utf-8") as f:
        staged_steps = json.load(f)["etapes_pas"]
    with open(os.path.join(direct_dir, "direct.json"), encoding="utf-8") as f:
        direct_steps = json.load(f)["steps"]
    keys = ("loss_lm", "loss_aux", "grad_scale", "gnorm_lm", "gnorm_aux")
    scalaires["pas_entrainement"] = compare_scalars(
        {f"pas_{m['step']}": {k: m[k] for k in keys} for m in direct_steps},
        {f"pas_{m['metrics']['step']}": {k: m['metrics'][k] for k in keys} for m in staged_steps},
        "pas",
    )
    poids = compare_states(os.path.join(direct_dir, "final_state.pt"), index["final_state"])
    tout = (
        all(v["identique_bits"] for v in elements.values())
        and all(v["identique"] for v in scalaires.values())
        and bool(poids["tous_identiques_bits"])
    )
    res = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "direct_dir": os.path.abspath(direct_dir),
        "staged_run_dir": index["run_dir"],
        "elements": elements,
        "scalaires": scalaires,
        "poids": poids,
        "tout_identique": bool(tout),
    }
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    if verbose:
        for k, v in elements.items():
            print(f"{k:10s} bits={v['identique_bits']} maxdiff={v['max_abs_diff']:.3e} sha={v.get('sha256_direct','')[:12]}")
        for k, v in scalaires.items():
            print(f"{k:10s} identique={v['identique']}")
        print(f"poids      tous_identiques_bits={poids['tous_identiques_bits']} "
              f"tenseurs={poids['nb_tenseurs']} valeurs={poids['nb_valeurs']} ecart_max={poids['ecart_max']:.3e}")
        print("TOUT IDENTIQUE" if tout else "DIFFERENCE DETECTEE")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direct", default=os.path.join(HERE, "runs", "direct"))
    ap.add_argument("--index", default=os.path.join(HERE, "mesures", "etapes_index.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "mesures", "comparaison.json"))
    a = ap.parse_args()
    res = compare_all(a.direct, a.index, a.out)
    return 0 if res["tout_identique"] else 1


if __name__ == "__main__":
    sys.exit(main())
