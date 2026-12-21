"""Phase 4: narrow adapter vs current 48->4842->48 on the REAL PULSE socle (v7).

Protocol (paired, short):
  - base_s{seed}.pt from repo/agents/assemblage-v7/work/base (the real 605 538-param PULSE);
  - trunk/memory/CTM/refine/head/norm/aux_scale FROZEN (requires_grad=False, eval mode);
  - fresh adapter per arm, zero-initialised output (same init seed for every arm):
      ref4842  : ResidualAdapter(48, 4842)  469 722 p, 464 832 MACs/token (reference)
      dense134 : ResidualAdapter(48, 134)    13 046 p,  12 864 MACs/token
      dense460 : ResidualAdapter(48, 460)    44 668 p,  44 160 MACs/token
      moe6     : MoE 1 shared (48->64->48) + 6 experts (48->32->48), top-2, gate 48->6,
                 differentiable load-balance loss lambda=0.01 (our adapter_exp.MoEAdapter)
  - 400 steps, same batches for all arms (token_batch window 2800+step, seed=seed),
    AdamW lr 3e-3, weight_decay 0.01, grad clip 1.0, CE_LM (+ lambda*aux for moe6).
  - Base trunk output is computed once per batch; all four arms share it (exact: base frozen),
    each with its own optimizer. Base original trained adapter is also evaluated as a context
    reference ("base_orig", 2800-step base checkpoint, not part of the 400-step comparison).
  - Benches: val_full (all windows), test40, test large v3, test externe v6, exact project
    tokenisation/windows (same maths as common.evaluate_*), no timing recorded.
  - Modes: --part train (writes temp adapter states + train JSON), --part eval (reads temp states,
    writes eval JSON), --smoke (2 steps + exactness check, writes nothing).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
V7ROOT = WORKSPACE / "repo" / "agents" / "assemblage-v7"
SRC = V7ROOT / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HERE))

import common  # noqa: E402  (inserts vendor/socle_e1 in sys.path)
from common import (MemoryGuard, evaluate_phrases_batched, evaluate_val_batched,  # noqa: E402
                    load_inputs, load_test_ext_rows, load_test_large_rows, load_test_rows,
                    make_cfg, save_json)
from pulse.langue import build_model  # noqa: E402
from pulse.model import ResidualAdapter  # noqa: E402
from pulse.tokenizer import token_batch  # noqa: E402

from adapter_exp import MoEAdapter  # noqa: E402

torch.set_num_threads(1)

D = 48
VOCAB = 1024
SEQ = 128
BATCH = 8
LR = 3e-3
WD = 0.01
CLIP = 1.0
MOE_AUX = 0.01
START_BATCH = 2800  # v7 frozen phase batches are 2801..3600; we use 400 first
STEPS = 400
ARMS = ("ref4842", "dense134", "dense460", "moe6")
TMPDIR = Path(tempfile.gettempdir()) / "freebuff_socle_adapter"


def make_arm(name: str, seed: int) -> torch.nn.Module:
    torch.manual_seed(int(seed))
    if name == "ref4842":
        return ResidualAdapter(D, 4842)
    if name == "dense134":
        return ResidualAdapter(D, 134)
    if name == "dense460":
        return ResidualAdapter(D, 460)
    if name == "moe6":
        return MoEAdapter(d=D, n_experts=6, width=32, k=2, shared_width=64,
                          aux_mode="balanced")
    raise ValueError(name)


def n_params(mod) -> int:
    return int(sum(p.numel() for p in mod.parameters()))


def adapter_macs(mod) -> int:
    if isinstance(mod, ResidualAdapter):
        return 2 * D * int(mod.inp.out_features)
    return int(mod.macs_per_token())


def load_base(seed: int):
    payload = torch.load(V7ROOT / "work" / "base" / f"base_s{seed}.pt",
                         map_location="cpu", weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg, seed=seed)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False
    orig_adapter = base.adapter
    for p in orig_adapter.parameters():
        p.requires_grad = False
    return payload, base, orig_adapter


def cached_logits(base, h, aux, adapter):
    hh = h + adapter(h)
    return base.head(base.norm(hh)) + base.aux_scale * aux


def train_part(seed: int, steps: int, smoke: bool):
    guard = MemoryGuard(f"socle_adapter_train_s{seed}").start()
    tok, data = load_inputs()
    payload, base, orig_adapter = load_base(seed)
    arms = {name: make_arm(name, seed) for name in ARMS}
    for m in arms.values():
        m.train()
    opts = {name: torch.optim.AdamW(arms[name].parameters(), lr=LR, weight_decay=WD)
            for name in ARMS}

    # exactness check: cached trunk path vs base.forward (with the original trained adapter)
    x, y, _ = token_batch(data, BATCH, SEQ, START_BATCH + 1, seed=seed)
    with torch.no_grad():
        h, aux = base.trunk(base.emb(x))
        direct = base(x)["logits"]
        cached_orig = cached_logits(base, h, aux, orig_adapter)
    diffs = {}
    for name in ARMS:
        with torch.no_grad():
            arms[name].eval()
            cached_new = cached_logits(base, h, aux, arms[name])
            direct_new = base.head(base.norm(h + arms[name](h))) + base.aux_scale * aux
            arms[name].train()
        diffs[name] = float((cached_new - direct_new).abs().max())
    orig_diff = float((direct - cached_orig).abs().max())
    print(f"[smoke/check s{seed}] orig_diff={orig_diff:.2e} arms_diff={diffs}", flush=True)
    assert orig_diff < 2e-4 and all(v < 2e-4 for v in diffs.values()), (orig_diff, diffs)

    losses = {name: [] for name in ARMS}
    curve = {name: {} for name in ARMS}
    for step in range(1, steps + 1):
        x, y, _ = token_batch(data, BATCH, SEQ, START_BATCH + step, seed=seed)
        with torch.no_grad():
            h, aux = base.trunk(base.emb(x))
        for name in ARMS:
            ad = arms[name]
            opt = opts[name]
            logits = cached_logits(base, h, aux, ad)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
            total = loss
            if name == "moe6":
                total = loss + MOE_AUX * ad.last_aux
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(ad.parameters(), CLIP)
            opt.step()
            losses[name].append(float(loss.detach()))
            if step in (1, 100, 200, 300, 400) or step == steps:
                curve[name][str(step)] = float(loss.detach())
        if step <= 2 or step % 50 == 0 or step == steps:
            print(f"[train s{seed}] step {step}/{steps} " +
                  " ".join(f"{n}={float(losses[n][-1]):.4f}" for n in ARMS), flush=True)
    if smoke:
        guard.stop()
        return 0

    TMPDIR.mkdir(parents=True, exist_ok=True)
    torch.save({name: {k: v.detach().cpu() for k, v in arms[name].state_dict().items()}
                for name in ARMS}, TMPDIR / f"adapters_s{seed}.pt")
    meta = dict(
        experiment="socle_adapter_train", seed=seed, steps=steps,
        base_checkpoint=f"work/base/base_s{seed}.pt", base_step=payload.get("step"),
        protocol=dict(lr=LR, weight_decay=WD, grad_clip=CLIP, batch_size=BATCH,
                      seq_len=SEQ, batches=[START_BATCH + 1, START_BATCH + steps],
                      frozen="trunk+emb+memory+ctm+refine+head+norm+aux_scale (base.adapter replaced)",
                      init="fresh adapter per arm, zero-initialised output, torch.manual_seed(seed) per arm",
                      moe_aux_lambda=MOE_AUX),
        arms={name: dict(params=n_params(arms[name]),
                         adapter_macs_per_token=adapter_macs(arms[name]),
                         final_train_loss=float(sum(losses[name][-20:]) / 20.0),
                         loss_curve=curve[name]) for name in ARMS},
        params_orig_adapter=n_params(orig_adapter),
        base_params=int(sum(p.numel() for p in base.parameters())),
        smoke_note="temps machine non mesuré (consigne)",
    )
    save_json(HERE.parent / "mesures" / f"socle_adapter_train_s{seed}.json", meta)
    print(f"[train s{seed}] saved adapters -> {TMPDIR} ; base_params={meta['base_params']}", flush=True)
    guard.stop()
    return 0


# ---------------- evaluation (exact project benches) ----------------

def val_batches(data, batch_size=32):
    ids, lens = data.val_ids, data.val_lens
    n_windows = ids.numel() // (SEQ + 1)
    xs, ys, yls = [], [], []
    for i in range(n_windows):
        s = i * (SEQ + 1)
        xs.append(ids[s:s + SEQ])
        ys.append(ids[s + 1:s + SEQ + 1])
        yls.append(lens[s + 1:s + SEQ + 1])
    for i in range(0, n_windows, batch_size):
        yield (torch.stack(xs[i:i + batch_size]), torch.stack(ys[i:i + batch_size]),
               torch.stack(yls[i:i + batch_size]))


def phrase_batches(tok, rows, batch_size=16):
    items = []
    for row in rows:
        ids, lens = tok.encode_with_lengths(row["text"])
        items.append((ids[:-1], ids[1:], lens[1:]))
    items.sort(key=lambda z: len(z[0]))
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        maxlen = max(len(x) for x, _, _ in chunk)
        xs, ys, yls = [], [], []
        for x, y, yl in chunk:
            pad = maxlen - len(x)
            xs.append(x + [0] * pad)
            ys.append(y + [0] * pad)
            yls.append(yl + [0] * pad)
        yield (torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long),
               torch.tensor(yls, dtype=torch.long))


def run_bench(base, orig_adapter, arms, batch_iter, kind, guard):
    names = ["base_orig"] + list(ARMS)
    tot = {n: dict(nll=0.0, chars=0, tokens=0) for n in names}
    for x, y, yl in batch_iter:
        with torch.no_grad():
            h, aux = base.trunk(base.emb(x))
            for name in names:
                ad = orig_adapter if name == "base_orig" else arms[name]
                ad.eval()
                logits = cached_logits(base, h, aux, ad)
                if kind == "val":
                    nll = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1),
                                          reduction="sum")
                    tot[name]["nll"] += float(nll)
                    tot[name]["chars"] += int(yl.sum())
                    tot[name]["tokens"] += int(y.numel())
                else:
                    logp = F.log_softmax(logits, dim=-1)
                    nll_tok = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
                    real = yl > 0
                    tot[name]["nll"] += float((nll_tok * real).sum())
                    tot[name]["chars"] += int(yl.sum())
                    tot[name]["tokens"] += int(real.sum())
    out = {}
    for name in names:
        bpc = tot[name]["nll"] / (tot[name]["chars"] * math.log(2.0))
        out[name] = dict(bpc=bpc, nll=tot[name]["nll"], chars=tot[name]["chars"],
                         tokens=tot[name]["tokens"])
    return out


def eval_part(seed: int, steps: int):
    guard = MemoryGuard(f"socle_adapter_eval_s{seed}").start()
    tok, data = load_inputs()
    rows40 = load_test_rows()
    rows_large = load_test_large_rows()
    rows_ext = load_test_ext_rows()
    payload, base, orig_adapter = load_base(seed)
    arms = {name: make_arm(name, seed) for name in ARMS}
    state = torch.load(TMPDIR / f"adapters_s{seed}.pt", map_location="cpu", weights_only=False)
    for name in ARMS:
        arms[name].load_state_dict(state[name], strict=True)
        arms[name].eval()
    orig_adapter.eval()

    res = dict(experiment="socle_adapter_eval", seed=seed, steps=steps,
               base_checkpoint=f"work/base/base_s{seed}.pt",
               arms={name: dict(params=n_params(arms[name]),
                                adapter_macs_per_token=adapter_macs(arms[name]))
                     for name in ARMS},
               benches={},
               checkpoint_checks={})
    path = HERE.parent / "mesures" / f"socle_adapter_eval_s{seed}.json"

    benches = [
        ("val_full", "val", lambda: val_batches(data, 32)),
        ("test40", "phrases", lambda: phrase_batches(tok, rows40, 16)),
        ("test_large", "phrases", lambda: phrase_batches(tok, rows_large, 16)),
        ("test_ext", "phrases", lambda: phrase_batches(tok, rows_ext, 16)),
    ]
    for bname, kind, it in benches:
        out = run_bench(base, orig_adapter, arms, it(), kind, guard)
        res["benches"][bname] = {n: out[n]["bpc"] for n in out}
        res["benches"][bname + "_details"] = out
        if bname == "val_full":
            res["checkpoint_checks"]["val_bpc_full_ckpt"] = payload.get("val_bpc_full")
            res["checkpoint_checks"]["val_diff"] = abs(out["base_orig"]["bpc"] - payload["val_bpc_full"])
        if bname == "test40":
            res["checkpoint_checks"]["test40_bpc_ckpt"] = payload.get("test_bpc")
            res["checkpoint_checks"]["test40_diff"] = abs(out["base_orig"]["bpc"] - payload["test_bpc"])
        save_json(path, res)
        print(f"[eval s{seed}] {bname:10s} " +
              " ".join(f"{n}={res['benches'][bname][n]:.6f}" for n in ["base_orig"] + list(ARMS)) +
              f" (check {list(res['checkpoint_checks'].items())[-1]})", flush=True)
    print(f"[eval s{seed}] checkpoint checks: {res['checkpoint_checks']}", flush=True)
    guard.stop()
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["train", "eval"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.part == "train":
        return train_part(args.seed, args.steps, args.smoke)
    return eval_part(args.seed, args.steps)


if __name__ == "__main__":
    raise SystemExit(main())
