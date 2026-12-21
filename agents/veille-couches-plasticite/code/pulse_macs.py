"""Phase 3: MACs and parameter counts on the REAL PULSE socle (no training).

Instantiates the exact v7 language base configuration (d_model 48, adapter 4842,
vocab 1024, d_heads 2, tie_output, 605 538 parameters as in CONCEPTION) from the
vendored socle code, runs ONE forward pass under torch.utils.flop_counter to count
MACs per token, then derives the cost of replacing the adapter by the bench MoE
and by the capacity controls. No weights are loaded, no training, no timing.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
VENDOR = ROOT / "repo" / "agents" / "assemblage-v7" / "vendor" / "socle_e1"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pulse.langue import LangueConfig, build_model  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from adapter_exp import DenseAdapter, MoEAdapter  # noqa: E402

torch.set_num_threads(1)


def make_cfg(adapter_hidden: int) -> LangueConfig:
    return LangueConfig(
        d_model=48, n_heads=2, n_subspaces=2, tie_output=True,
        adapter_hidden=adapter_hidden, vocab_size=1024, tokenizer="bpe1024_oov",
        seq_len=128, batch_size=8, lr=3e-3, weight_decay=0.01, grad_clip=1.0,
        seed=0, max_steps=1, max_seconds=1e9, eval_every=500, checkpoint_every=500,
        val_seq_len=128, val_batches=64,
    )


def count_flops(module, *args):
    module.eval()
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            module(*args)
    return int(fc.get_total_flops())


def n_params(module):
    return int(sum(p.numel() for p in module.parameters()))


def main():
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mesures",
                            "plateau_pulse_macs.json")
    x = torch.randint(0, 1024, (1, 128), generator=torch.Generator().manual_seed(0))

    # Calibration of the flop counter on a known Linear layer: flops = 2 * MACs.
    lin = torch.nn.Linear(48, 4842)
    lin_flops = count_flops(lin, torch.randn(1, 128, 48))
    expected_macs = 128 * 48 * 4842
    flop_per_mac = round(lin_flops / expected_macs)
    assert flop_per_mac in (1, 2), flop_per_mac
    to_macs = lambda fl: fl // flop_per_mac  # noqa: E731

    model_full = build_model(make_cfg(4842), seed=0)
    model_none = build_model(make_cfg(0), seed=0)
    params_full = n_params(model_full)
    params_none = n_params(model_none)
    adapter_params = n_params(model_full.adapter)
    assert params_full == 605538, params_full
    assert adapter_params == 469722, adapter_params
    assert params_none == params_full - adapter_params == 135816

    fl_full = count_flops(model_full, x)
    fl_none = count_flops(model_none, x)
    fl_adapter = count_flops(model_full.adapter, torch.randn(1, 128, 48))
    macs_full = to_macs(fl_full)
    macs_none = to_macs(fl_none)
    macs_adapter = to_macs(fl_adapter)
    assert macs_adapter == 128 * (48 * 4842 + 4842 * 48), macs_adapter
    # Full = trunk/head + adapter + reads; base = full - adapter (cross-check vs no-adapter model)
    base_macs = macs_full - macs_adapter
    rel_diff_base = abs(base_macs - macs_none) / max(1, macs_none)

    per_token = lambda macs: macs / 128.0  # noqa: E731

    # Candidate replacements at d=48 (param counts measured on the actual modules)
    dense134 = DenseAdapter(d=48, hidden=134)
    dense460 = DenseAdapter(d=48, hidden=460)
    dense262 = DenseAdapter(d=48, hidden=262)
    moe12 = MoEAdapter(d=48, n_experts=12, width=32, k=2, shared_width=64)
    moe6 = MoEAdapter(d=48, n_experts=6, width=32, k=2, shared_width=64)
    # Real MoE forward MACs counted by the flop counter on 1x128x48 for the 12-expert arm
    # (top-2: only the selected experts run).
    moe12_macs = to_macs(count_flops(moe12, torch.randn(1, 128, 48)))
    assert moe12_macs == 128 * moe12.macs_per_token(), (moe12_macs, moe12.macs_per_token())
    moe6_macs = 128 * moe6.macs_per_token()

    variants = {}
    for name, mod, macs_adapter_variant in [
        ("dense_4842_actuel", None, macs_adapter),
        ("dense_134_memes_macs_que_moe12", dense134, 128 * dense134.macs_per_token()),
        ("dense_460_memes_params_que_moe12", dense460, 128 * dense460.macs_per_token()),
        ("moe_12_experts_top2", moe12, moe12_macs),
        ("moe_6_experts_top2", moe6, moe6_macs),
        ("dense_262_memes_params_que_moe6", dense262, 128 * dense262.macs_per_token()),
    ]:
        if name == "dense_4842_actuel":
            p_ad, p_total = adapter_params, params_full
        else:
            p_ad = n_params(mod)
            p_total = params_none + p_ad
        macs_token = per_token(base_macs + macs_adapter_variant)
        variants[name] = dict(
            adapter_params=p_ad, total_params=p_total,
            adapter_macs_per_token=per_token(macs_adapter_variant),
            total_macs_per_token=macs_token,
            total_macs_vs_current=macs_token / per_token(macs_full),
            params_vs_current=p_total / params_full,
            adapter_macs_vs_current=per_token(macs_adapter_variant) / per_token(macs_adapter),
        )

    res = dict(
        experiment="pulse_real_socle_macs",
        config=dict(d_model=48, n_heads=2, n_subspaces=2, adapter_hidden=4842,
                    vocab_size=1024, seq_len=128, tie_output=True),
        source="repo/agents/assemblage-v7/vendor/socle_e1/pulse (architecture v7, seed 0, no weights loaded)",
        flop_counter=dict(flop_per_mac=flop_per_mac, flops_full_forward=fl_full,
                          flops_no_adapter=fl_none),
        params=dict(total=params_full, without_adapter=params_none, adapter=adapter_params,
                    adapter_share=adapter_params / params_full),
        macs_per_forward_1x128=dict(total=macs_full, base_without_adapter=base_macs,
                                    adapter=macs_adapter,
                                    no_adapter_model_check=macs_none,
                                    base_check_relative_diff=rel_diff_base),
        macs_per_token=dict(total=per_token(macs_full), base_without_adapter=per_token(base_macs),
                            adapter=per_token(macs_adapter)),
        adapter_share_of_forward_macs=per_token(macs_adapter) / per_token(macs_full),
        variants=variants,
        notes=[
            "MACs = FLOPs/2 from torch.utils.flop_counter (matmul/conv ops) on one forward 1x128.",
            "Params verified: 605538 total, 469722 adapter, 135816 without adapter.",
            "CPU wall-clock not measured (constraint); backward not counted but scales the same ratio.",
        ],
    )
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("== PULSE real socle (no training, no timing)")
    print(f"params total={params_full} adapter={adapter_params} ({adapter_params/params_full:.4%}) "
          f"sans adaptateur={params_none}")
    print(f"MACs/jeton: total={per_token(macs_full):.1f} base={per_token(base_macs):.1f} "
          f"adaptateur={per_token(macs_adapter):.1f} ({per_token(macs_adapter)/per_token(macs_full):.2%} "
          f"du forward) [check base vs modele sans adaptateur: {rel_diff_base:.2e}]")
    for name, v in variants.items():
        print(f"  {name:34s} p_ad={v['adapter_params']:7d} p_tot={v['total_params']:7d} "
              f"macs_ad/j={v['adapter_macs_per_token']:10.1f} macs_tot/j={v['total_macs_per_token']:10.1f} "
              f"x{v['total_macs_vs_current']:.3f} des MACs, x{v['params_vs_current']:.3f} des params")
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
