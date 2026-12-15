"""E15 — regenerate the 30 B samples with the corrected prompt.

The old grid passed ``"il "``; the trailing space became token 26 and moved the
model off its training distribution.  This script passes ``"il"`` and writes
one annex per checkpoint.  B is read by hand from these files.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from pulse.langue import LangueConfig, build_model, sample_token_texts
from pulse.tokenizer import BPETokenizer, BPECharFallback

ROOT = Path("data/corpus2")
RESULTS = Path("results")
OUT = RESULTS / "e15_b_corrected"
RUNS = [
    ("d16_s0", RESULTS / "e11_runs/e14_arch_d16_s0/checkpoint.pt", "bpe4000"),
    ("d16_s1", RESULTS / "e11_runs/e14_arch_d16_s1/checkpoint.pt", "bpe4000"),
    ("d24_s0", RESULTS / "e11_runs/e12_arch_d24_s0/checkpoint.pt", "bpe4000"),
    ("d24_s1", RESULTS / "e11_runs/e13_arch_d24_s1/checkpoint.pt", "bpe4000"),
    ("e13_current_120", RESULTS / "e13_runs/s0/current_120.pt", "bpe1024"),
    ("data_filtered_s0", RESULTS / "e14_runs/data_filtered_s0/checkpoint.pt", "bpe1024"),
]


def load(checkpoint: Path, kind: str):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = LangueConfig.from_dict(saved["cfg"])
    model = build_model(cfg)
    model.load_state_dict(saved["model"])
    model.eval()
    if kind == "bpe4000":
        bpe = BPETokenizer.load(ROOT / "bpe.json")
        tok = BPECharFallback.load(ROOT / "bpe_oov.json", bpe)
    else:
        bpe = BPETokenizer.load(ROOT / "e10_bpe1024.json")
        tok = BPECharFallback.load(ROOT / "e10_bpe1024_oov.json", bpe)
    return model, tok


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = []
    for name, path, kind in RUNS:
        model, tok = load(path, kind)
        texts = sample_token_texts(model, tok, ["il"] * 30, n_chars=120,
                                   temperature=0.7, seed=100, max_new_tokens=600)
        out = OUT / f"{name}.txt"
        out.write_text("\n".join(f"{i:02d}. {t}" for i, t in enumerate(texts, 1)),
                       encoding="utf-8")
        meta.append({"run": name, "checkpoint": str(path), "tokenizer": kind,
                     "prompt": "il", "samples": 30, "seed": 100,
                     "file": str(out)})
        print(f"{name}: {len(texts)}", flush=True)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
