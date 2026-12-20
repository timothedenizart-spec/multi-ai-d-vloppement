"""Etape 1 : harnais de non-regression bit-exacte et portes a zero.

Commande :
  python agents/systeme-deux-phases/src/test_zero_gate.py --seed 0 --batch 3601

Verifie :
1. les logits de ref_v6 et du modele etendu (toutes portes a 0) sont identiques
   au bit pres (torch.equal et sha256 du tenseur) ;
2. les portes des nouveaux modules existent et valent exactement 0 ;
3. un rollback apres sauvegarde/restauration rend le sha256 de l'etat identique ;
4. la garde memoire dynamique est calculee et journalisee.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve()
SRC = HERE.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from systeme_common import (MESURES, WORK_DIR, VersionStore, atomic_write_json,
                            garde_memoire, load_corpus2, load_tokenizer, rss_mo,
                            sha256_file, state_hash, tensor_sha256)
from systeme_model import build_extended


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=3601, help="pas d'echantillonnage du lot")
    ap.add_argument("--out", type=str, default=str(MESURES / "etape1_zero_gate.json"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    t0 = time.time()
    guard = garde_memoire()

    model, payload, weight_path = build_extended(seed=args.seed)
    model.eval()
    ref = model.ref
    ref.eval()
    tok = load_tokenizer()
    model.set_tok(tok)
    data = load_corpus2()
    # token_batch(data, batch_size, seq_len, step, seed) ; meme convention que mesurer_conception.py
    from pulse.tokenizer import token_batch
    x, y, _ = token_batch(data, 8, 128, args.batch, seed=args.seed)
    with torch.no_grad():
        ref_logits = ref(x)["logits"]
        ext_out = model(x, return_internals=True)
        ext_logits = ext_out["logits"]

    equal = bool(torch.equal(ref_logits, ext_logits))
    max_abs = float((ref_logits - ext_logits).abs().max()) if not equal else 0.0
    n_diff = int((ref_logits != ext_logits).sum()) if not equal else 0
    sha_ref = tensor_sha256(ref_logits)
    sha_ext = tensor_sha256(ext_logits)

    gates = model.gates_info()
    gates_zero = bool(gates["key_gate"] == 0.0 and gates["jepa_gate_abs_max"] == 0.0
                      and gates["unknown_gate"] == 0.0)

    # Rollback bit-exact avec sauvegarde atomique.
    store = VersionStore(WORK_DIR / "etape1" / f"seed{args.seed}")
    initial_hash = state_hash(model)
    rec = store.save(model, "avant_perturbation", extra={"seed": args.seed})
    with torch.no_grad():
        model.key.keys.add_(1.0)
    perturbed_hash = state_hash(model)
    changed = perturbed_hash != initial_hash
    rb = store.rollback(model, rec["version"])
    restored_hash = state_hash(model)
    rollback_ok = bool(changed and restored_hash == initial_hash and rb["sha256"] == initial_hash)
    # Verifier aussi que les logits etendus sont encore egaux a ref apres rollback.
    with torch.no_grad():
        ext_after = model(x)["logits"]
    equal_after = bool(torch.equal(ref_logits, ext_after))

    counts = model.param_groups_counts()
    new_params_nonzero = {name: int(p.numel()) for name, p in model.named_parameters()
                          if any(name.startswith(prefix) for prefix in
                                 ("key.", "jepa_", "unknown."))}
    verdict = "reussi" if (equal and gates_zero and rollback_ok and equal_after
                           and counts["reference"] == 642978) else "echoue"

    result = {
        "etape": 1,
        "verdict": verdict,
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "commande": f"python agents/systeme-deux-phases/src/test_zero_gate.py --seed {args.seed} --batch {args.batch}",
        "seed": args.seed,
        "batch_step": args.batch,
        "threads": torch.get_num_threads(),
        "garde_memoire": guard,
        "poids": {"chemin": str(weight_path), "sha256": sha256_file(weight_path)},
        "logits": {
            "torch_equal": equal,
            "ecart_max_abs": max_abs,
            "nb_elements_differents": n_diff,
            "sha256_ref": sha_ref,
            "sha256_etendu": sha_ext,
            "sha_identiques": sha_ref == sha_ext,
            "equal_apres_rollback": equal_after,
        },
        "portes": {**gates, "toutes_exactement_nulles": gates_zero},
        "parametres": counts,
        "nouveaux_parametres_par_tenseur": new_params_nonzero,
        "rollback": {
            "sha_initial": initial_hash,
            "sha_perturbe": perturbed_hash,
            "perturbation_a_change_sha": changed,
            "sha_restaure": restored_hash,
            "sha_identique_apres_rollback": restored_hash == initial_hash,
            "version": rec["version"],
            "chemin": rec["path"],
            "ok": rollback_ok,
        },
        "rss_mo": rss_mo(),
        "duree_s": round(time.time() - t0, 3),
    }
    atomic_write_json(Path(args.out), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if verdict == "reussi" else 1


if __name__ == "__main__":
    raise SystemExit(main())
