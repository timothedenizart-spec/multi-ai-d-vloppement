"""Tests executes de la couche SG-JEPA. Sortie : mesures/tests.json."""
from __future__ import annotations

import hashlib
import json
import sys
import time
import traceback

import torch
import torch.nn.functional as F

from common import (
    ROOT, load_base_model, load_base_payload, load_json, load_tokenizer, load_corpus,
    make_cfg, save_json,
)
from pulse.langue import build_model
from pulse.tokenizer import token_batch
from actions import COMPOSITION_PAIRS, ID_IDENTITE, condition_vector
from sgjepa_data import (
    BENCH_PATH, BENCH_SHA256, DEFAULT_GRAVITY, BankCache, ensure_splits, leak_control,
    load_bench, load_splits, sha256_file, word_index_batch,
)
from sgjepa_loss import SIGReg, composition_loss, rollout_loss
from sgjepa_model import PulseSGJEPA
from train_sgjepa import make_optimizer, state_hash, train_step


def _new_model(seed=0):
    tok = load_tokenizer()
    base, _ = load_base_model(seed)
    model = PulseSGJEPA(base, seed=seed, tok=tok)
    return model, tok


def _state_hash_module(model):
    return state_hash(model)


def test_gate_zero():
    model, tok = _new_model(0)
    data = load_corpus()
    x, y, yl = token_batch(data, 8, 128, 3601, seed=0)
    widx, nw = word_index_batch(x, tok)
    model.eval()
    with torch.no_grad():
        base_logits = model.base(x)["logits"]
        sg_logits = model(x, word_index=widx)["logits"]
    diff = float((base_logits - sg_logits).abs().max())
    return {
        "max_abs_diff": diff,
        "torch_equal": bool(torch.equal(base_logits, sg_logits)),
        "gate_numel": int(model.injector.gate.numel()),
                    "gate_max_abs": float(model.injector.gate.detach().abs().max()),
        "real_batch_step": 3601,
        "n_words_max": int(nw),
        "passed": diff == 0.0 and torch.equal(base_logits, sg_logits)
        and model.injector.gate.numel() == 48 and float(model.injector.gate.detach().abs().max()) == 0.0,
    }


def test_params():
    chiff = load_json(ROOT.parent / "sg-jepa-conception" / "mesures" / "chiffrage.json")
    t = chiff["parametres"]["totaux"]
    model, _ = _new_model(0)
    counts = model.param_groups_counts()
    expected = {
        "encodeur_mot": t["encodeur_mot"],
        "pont_injection": t["pont_injection"],
        "encodeur_action_gravite": t["encodeur_action_gravite"],
        "predicteur_GRU": t["predicteur_GRU"],
        "couche": t["sg_jepa_GRU_total"],
        "base": 605538,
        "total": t["socle_plus_sg_jepa_GRU"],
    }
    ok = all(counts[k] == v for k, v in expected.items())
    return {"counts": counts, "expected": expected, "passed": ok}


def test_determinisme():
    tok = load_tokenizer()
    data = load_corpus()
    splits = load_splits()
    cache = BankCache(tok)
    sig = SIGReg(256, 256, 17)
    results = []
    hashes = []
    for _ in range(2):
        torch.manual_seed(0)
        model, _ = _new_model(0)
        opt = make_optimizer(model, "joint")
        r = train_step(model, opt, tok, data, cache, splits, sig, 0, 3601, "joint",
                       step_index=1, bank_batch=8, n_anchors=2)
        results.append(r["loss"])
        hashes.append(_state_hash_module(model))
    return {
        "loss_run1": results[0], "loss_run2": results[1],
        "hash_run1": hashes[0], "hash_run2": hashes[1],
        "passed": results[0] == results[1] and hashes[0] == hashes[1],
    }


def test_reprise():
    tok = load_tokenizer()
    data = load_corpus()
    splits = load_splits()
    cache = BankCache(tok)
    sig = SIGReg(256, 256, 17)

    torch.manual_seed(0)
    model, _ = _new_model(0)
    opt = make_optimizer(model, "joint")
    r1 = train_step(model, opt, tok, data, cache, splits, sig, 0, 3601, "joint",
                    step_index=1, bank_batch=8, n_anchors=2)
    import io
    buf = io.BytesIO()
    torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, buf)
    buf.seek(0)
    ckpt = torch.load(buf, map_location="cpu", weights_only=False)
    r2 = train_step(model, opt, tok, data, cache, splits, sig, 0, 3602, "joint",
                    step_index=2, bank_batch=8, n_anchors=2)
    h_cont = _state_hash_module(model)

    torch.manual_seed(999)
    model2, _ = _new_model(0)
    model2.load_state_dict(ckpt["model"], strict=True)
    opt2 = make_optimizer(model2, "joint")
    opt2.load_state_dict(ckpt["opt"])
    r2b = train_step(model2, opt2, tok, data, cache, splits, sig, 0, 3602, "joint",
                     step_index=2, bank_batch=8, n_anchors=2)
    h_res = _state_hash_module(model2)
    return {
        "step1_loss": r1["loss"], "step2_continu": r2["loss"],
        "step2_reprise": r2b["loss"],
        "hash_continu": h_cont, "hash_reprise": h_res,
        "passed": r2["loss"] == r2b["loss"] and h_cont == h_res,
    }


def test_socle_sans_couche():
    tok = load_tokenizer()
    data = load_corpus()
    x, y, yl = token_batch(data, 8, 128, 3601, seed=0)

    base_a, _ = load_base_model(0)
    base_a.train()
    opt_a = torch.optim.AdamW(base_a.parameters(), lr=1.5e-3, weight_decay=0.01)
    opt_a.zero_grad(set_to_none=True)
    logits_a = base_a(x)["logits"]
    loss_a = F.cross_entropy(logits_a.reshape(-1, logits_a.shape[-1]), y.reshape(-1))
    loss_a.backward()
    g_a = float(torch.nn.utils.clip_grad_norm_(base_a.parameters(), 1.0))
    opt_a.step()
    h_a = state_hash(base_a)

    torch.manual_seed(0)
    model_b, _ = _new_model(0)
    for p in model_b.layer_params():
        p.requires_grad = False
    opt_b = torch.optim.AdamW(model_b.base.parameters(), lr=1.5e-3, weight_decay=0.01)
    opt_b.zero_grad(set_to_none=True)
    out_b = model_b(x, word_index=word_index_batch(x, tok)[0])
    loss_b = F.cross_entropy(out_b["logits"].reshape(-1, out_b["logits"].shape[-1]), y.reshape(-1))
    loss_b.backward()
    g_b = float(torch.nn.utils.clip_grad_norm_(model_b.base.parameters(), 1.0))
    opt_b.step()
    h_b = state_hash(model_b.base)
    return {
        "loss_base": float(loss_a.detach()), "loss_wrapper_gate0": float(loss_b.detach()),
        "grad_norm_base": g_a, "grad_norm_wrapper": g_b,
        "hash_base": h_a, "hash_wrapper": h_b,
        "passed": float(loss_a.detach()) == float(loss_b.detach())
        and g_a == g_b and h_a == h_b,
    }


def test_pertes():
    torch.manual_seed(1)
    model, tok = _new_model(0)
    model.train()
    sig = SIGReg(256, 256, 17)
    with torch.no_grad():
        z = torch.randn(48, 256, generator=torch.Generator().manual_seed(2))
        v0 = sig(z, generator=torch.Generator().manual_seed(3))
    # gradient de SIGReg vers z
    z_g = torch.randn(48, 256, generator=torch.Generator().manual_seed(2),
                      requires_grad=True)
    v1 = sig(z_g, generator=torch.Generator().manual_seed(3))
    v1.backward()
    z_grad = float(z_g.grad.abs().sum())
    sig_grad = z_grad

    # L_rollout calculable et differentiable
    pred = torch.randn(8, 4, 256, requires_grad=True)
    tgt = torch.randn(8, 4, 256)
    lr_val = rollout_loss(pred, tgt, 0.9)
    lr_val.backward()
    rollout_grad = float(pred.grad.abs().sum())

    # L_comp sur le vrai predicteur : calculable, differentiable, decroit
    n = 8
    zc = torch.randn(n, 256, generator=torch.Generator().manual_seed(4))
    grav = DEFAULT_GRAVITY
    a1, a2 = COMPOSITION_PAIRS[0]
    seq = torch.tensor([condition_vector(a1, grav), condition_vector(a2, grav)],
                       dtype=torch.float32).unsqueeze(0).expand(n, -1, -1)
    one1 = torch.tensor([condition_vector(a1, grav)], dtype=torch.float32).unsqueeze(0).expand(n, -1, -1)
    one2 = torch.tensor([condition_vector(a2, grav)], dtype=torch.float32).unsqueeze(0).expand(n, -1, -1)
    params = list(model.predictor.parameters()) + list(model.action_encoder.parameters())
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)
    hist = []
    for it in range(40):
        opt.zero_grad(set_to_none=True)
        c1 = model.action_encoder(one1)[:, -1]
        c2 = model.action_encoder(one2)[:, -1]
        cc = model.action_encoder(seq)[:, -1]
        lc, parts = composition_loss(model.predictor.step_single, zc, c1, c2, cc)
        lc.backward()
        g = sum(float(p.grad.abs().sum()) for p in params if p.grad is not None)
        opt.step()
        if it in (0, 39):
            hist.append({"iter": it, "L_comp": float(lc.detach()), "grad": g})
    passed = (float(v0.detach()) > 0 and sig_grad > 0 and z_grad > 0
              and rollout_grad > 0 and hist[-1]["L_comp"] < hist[0]["L_comp"]
              and hist[0]["grad"] > 0 and torch.isfinite(v0).item()
              and torch.isfinite(lc).item())
    return {
        "sigreg_value": float(v0.detach()), "sigreg_z_grad": z_grad,
        "rollout_grad": rollout_grad,
        "L_comp_hist": hist,
        "composition_grad_nonzero": hist[0]["grad"],
        "passed": bool(passed),
    }


def test_gradient_couche():
    tok = load_tokenizer()
    data = load_corpus()
    splits = load_splits()
    cache = BankCache(tok)
    sig = SIGReg(256, 256, 17)
    torch.manual_seed(0)
    model, _ = _new_model(0)
    opt = make_optimizer(model, "joint")
    for s in (1, 2):
        r = train_step(model, opt, tok, data, cache, splits, sig, 0, 3600 + s, "joint",
                       step_index=s, bank_batch=8, n_anchors=2)
    info = {}
    for name, mod in (("word_encoder", model.word_encoder),
                      ("action_encoder", model.action_encoder),
                      ("predictor", model.predictor),
                      ("injector", model.injector)):
        sq = 0.0
        nz = 0
        for p in mod.parameters():
            if p.grad is not None:
                sq += float(p.grad.pow(2).sum())
                nz += int((p.grad != 0).sum())
        info[name] = {"grad_norm": sq ** 0.5, "nonzero": nz}
    passed = all(v["grad_norm"] > 0 and v["nonzero"] > 0 for v in info.values())
    return {"grads_after_step2": info, "gate_norm_after_step2": float(model.injector.gate.norm()),
            "loss_step2": r["loss"], "passed": passed}


def test_anti_fuite():
    rows = load_bench()
    splits = ensure_splits(rows, write=False)
    tok = load_tokenizer()
    data = load_corpus()
    res = leak_control(tok, data, rows)
    train = set(splits["train_ids"])
    g1 = set(splits["G1_test_ids"])
    g2 = set(splits["G2_test_ids"])
    g3 = set(splits["G3_test_ids"])
    overlap = {"G1_G2": len(g1 & g2), "G1_G3": len(g1 & g3), "G2_G3": len(g2 & g3),
               "train_test": len(train & (g1 | g2 | g3))}
    passed = (res["zero_8gram_train"] and res["zero_8gram_val_sub256"]
              and all(v == 0 for v in overlap.values())
              and res["lignes_hit_train_8gram"] == 0 and res["lignes_hit_val_sub256_8gram"] == 0)
    return {"n_grammes": res, "splits": splits["compteurs"], "overlap": overlap,
            "passed": bool(passed)}


def test_banc_sha():
    got = sha256_file(BENCH_PATH)
    rows = load_bench()
    return {"sha256": got, "attendu": BENCH_SHA256, "lignes": len(rows),
            "passed": got == BENCH_SHA256 and len(rows) == 524}


def test_eval_smoke():
    from eval_sgjepa import eval_bpc, eval_logical
    torch.set_num_threads(1)
    model, tok = _new_model(0)
    data = load_corpus()
    bpc = eval_bpc(model, tok, data, max_windows=8, include_clean=False,
                   include_val_sub=False, batch_size=8)
    log = eval_logical(model, tok)
    keys_ok = ("retrieval" in log and "probes" in log and "composition" in log
               and "val_bpc_full" in bpc)
    finite = True
    for name, val in log["retrieval"].items():
        if isinstance(val, dict) and val.get("acc") is not None:
            finite = finite and (0.0 <= val["acc"] <= 1.0)
    passed = keys_ok and finite and isinstance(log["composition"].get("composition_mse_moy"), float)
    return {"bpc_smoke": bpc, "logical_summary": {
        "retrieval_train_global": log["retrieval"].get("train_global"),
        "retrieval_G1": log["retrieval"].get("G1"),
        "retrieval_G2": log["retrieval"].get("G2"),
        "retrieval_G3": log["retrieval"].get("G3"),
        "composition": log["composition"],
        "probes": {k: {kk: vv for kk, vv in v.items() if kk != "classes"}
                   for k, v in log["probes"].items()},
        "banc_sha_ok": log["banc_sha_ok"],
    }, "passed": bool(passed)}


def test_causalite_logits():
    from test_causalite import run_causalite_test
    return run_causalite_test()


TESTS = [
    ("gate_zero_logits_bitexact", test_gate_zero),
    ("causalite_logits", test_causalite_logits),
    ("parametres_exacts", test_params),
    ("determinisme", test_determinisme),
    ("reprise_checkpoint", test_reprise),
    ("socle_sans_couche_identique", test_socle_sans_couche),
    ("pertes_comp_sigreg", test_pertes),
    ("gradient_couche", test_gradient_couche),
    ("anti_fuite_n_grammes", test_anti_fuite),
    ("banc_sha256", test_banc_sha),
    ("eval_smoke", test_eval_smoke),
]


def main():
    torch.set_num_threads(1)
    out = {"tests": {}, "passed": 0, "failed": 0}
    for name, fn in TESTS:
        t0 = time.time()
        try:
            res = fn()
            res["seconds"] = time.time() - t0
        except Exception as exc:
            res = {"passed": False, "error": str(exc),
                   "traceback": traceback.format_exc(), "seconds": time.time() - t0}
        out["tests"][name] = res
        if res.get("passed"):
            out["passed"] += 1
        else:
            out["failed"] += 1
        print(f"[test] {name}: {'OK' if res.get('passed') else 'FAIL'} "
              f"({res['seconds']:.1f}s)", flush=True)
        if not res.get("passed"):
            print(json.dumps(res, ensure_ascii=False, indent=2)[:2000], flush=True)
    out["total"] = len(TESTS)
    save_json(ROOT / "mesures" / "tests.json", out)
    print(f"[tests] {out['passed']}/{out['total']} passed", flush=True)
    return 0 if out["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
