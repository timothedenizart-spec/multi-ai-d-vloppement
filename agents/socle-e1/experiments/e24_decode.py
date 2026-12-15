"""E24 — four decoders on the frozen p16 d48 checkpoint.

Decoders:
  greedy    one argmax path.
  beam4     beam search width 4, sequence score normalised by length.
  beam8     beam search width 8, sequence score normalised by length.
  rerank08  K=8 sampled at T=0.8, ranked by raw model sequence log-probability.
  rerank10  K=8 sampled at T=1.0, ranked by raw model sequence log-probability.
  phrase08  K=8 sampled at T=0.8, ranked by the last-token log-probability.

All 200 segments are the same frozen validation segments as E19–E23.
"""

from __future__ import annotations

import argparse
import csv
import json
import resource
import time
from pathlib import Path

import torch

from experiments.e11_ablation import load_inputs
from experiments.e19_autopsy import build_segments, load_model, model_stats
from pulse.corpus import load_corpus, tokenize_words

ROOT = Path("data/corpus2")
P16 = Path("results/e17_runs/e22_ctrl_s2/checkpoint.pt")
K = 8


def test_segments(tok) -> list[dict]:
    rows = list(csv.DictReader((ROOT / "e10_test_phrases.csv").open(encoding="utf-8")))
    out = []
    for row in rows:
        text = row["text"]
        words = tokenize_words(text)
        if len(words) < 8:
            continue
        prompt = " ".join(words[:4])
        ids = list(tok.encode(text))
        prompt_ids = list(tok.encode(prompt))
        if ids[:len(prompt_ids)] != prompt_ids:
            continue
        target = ids[len(prompt_ids):len(prompt_ids) + 4]
        if len(target) < 4:
            continue
        out.append({"prompt_ids": prompt_ids, "target": target, "prompt": prompt})
    return out


def teacher(model, segments) -> tuple[int, list[int], list[float]]:
    exact = 0
    top1 = [0, 0, 0, 0]
    for seg in segments:
        ok = []
        for k in range(4):
            context = seg["prompt_ids"] + seg["target"][:k]
            with torch.no_grad():
                logits = model(torch.tensor([context]))["logits"][0, -1]
            hit = int(model_stats(logits, seg["target"][k])["top1"])
            ok.append(hit)
            top1[k] += hit
        exact += int(all(ok))
    return exact, top1, [x / len(segments) for x in top1]


def score_paths(model, prompt: list[int], paths: list[list[int]],
                last_only: bool = False) -> torch.Tensor:
    """Raw model log-probability of each path after the prompt."""
    x = torch.tensor([prompt + p[:-1] for p in paths], dtype=torch.long)
    with torch.no_grad():
        logits = model(x)["logits"].log_softmax(-1)
    out = []
    for i, p in enumerate(paths):
        start = len(prompt) - 1
        if last_only:
            out.append(logits[i, start + len(p) - 1, p[-1]])
        else:
            out.append(sum(logits[i, start + k, p[k]] for k in range(len(p))))
    return torch.stack(out)


def greedy(model, prompt: list[int]) -> list[int]:
    seq = list(prompt)
    out = []
    for _ in range(4):
        with torch.no_grad():
            logits = model(torch.tensor([seq]))["logits"][0, -1]
        nxt = int(logits.argmax())
        out.append(nxt)
        seq.append(nxt)
    return out


def beam(model, prompt: list[int], width: int) -> tuple[list[int], list[list[int]]]:
    beams = [(list(prompt), 0.0)]
    for _ in range(4):
        expanded = []
        for seq, score in beams:
            with torch.no_grad():
                logits = model(torch.tensor([seq]))["logits"][0, -1]
            logp = logits.log_softmax(-1)
            vals, ids = torch.topk(logp, width)
            for v, i in zip(vals.tolist(), ids.tolist()):
                expanded.append((seq + [i], score + v))
        beams = sorted(expanded, key=lambda z: z[1] / (len(z[0]) - len(prompt)),
                       reverse=True)[:width]
    return beams[0][0][len(prompt):], [b[0][len(prompt):] for b in beams]


def sample(model, prompt: list[int], temperature: float, k: int,
           seed: int) -> list[list[int]]:
    gen = torch.Generator().manual_seed(seed)
    seqs = [list(prompt) for _ in range(k)]
    for _ in range(4):
        with torch.no_grad():
            logits = model(torch.tensor(seqs))["logits"][:, -1]
            probs = (logits / temperature).softmax(-1)
            nxt = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
        for i in range(k):
            seqs[i].append(int(nxt[i]))
    return [s[len(prompt):] for s in seqs]


def decode(name: str, model, segments) -> dict:
    exact = 0
    top1 = [0, 0, 0, 0]
    candidate_exact = 0
    paths_scored = 0
    sampling_forwards = 0
    final_candidates = 0
    started = time.time()
    for idx, seg in enumerate(segments):
        prompt = seg["prompt_ids"]
        if name == "greedy":
            path = greedy(model, prompt)
            candidates = [path]
            paths_scored += 4
            final_candidates += 1
        elif name.startswith("beam"):
            width = int(name[4:])
            path, candidates = beam(model, prompt, width)
            # step 1: one path, then ``width`` paths at each of 3 steps
            paths_scored += 1 + 3 * width
            final_candidates += width
        else:
            temp = 0.8 if name.endswith("08") else 1.0
            candidates = sample(model, prompt, temp, K, 1800 + idx)
            if name == "phrase08":
                scores = score_paths(model, prompt, candidates, last_only=True)
            else:
                scores = score_paths(model, prompt, candidates)
            path = candidates[int(scores.argmax())]
            sampling_forwards += K * 4
            paths_scored += K
            final_candidates += K
        candidate_exact += int(any(c == seg["target"] for c in candidates))
        for k in range(4):
            top1[k] += int(path[k] == seg["target"][k])
        exact += int(path == seg["target"])
    elapsed = time.time() - started
    return {"decoder": name, "exact": exact, "n": len(segments),
            "candidate_exact": candidate_exact,
            "top1": [x / len(segments) for x in top1],
            "paths_scored_per_phrase": paths_scored / len(segments),
            "sampling_forwards_per_phrase": sampling_forwards / len(segments),
            "final_candidates_per_phrase": final_candidates / len(segments),
            "seconds": elapsed, "max_rss_mb": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decoder", required=True,
                        choices=["greedy", "beam4", "beam8", "rerank08",
                                 "rerank10", "phrase08"])
    parser.add_argument("--out", default="")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--checkpoint", default=str(P16))
    args = parser.parse_args()
    torch.set_num_threads(1)
    tok, _ = load_inputs("bpe1024")
    if args.split == "test":
        segments = test_segments(tok)
    else:
        segments = build_segments(tok, load_corpus(ROOT), args.limit)
    model, _, _ = load_model(args.checkpoint)
    t_exact, t_top1, t_rates = teacher(model, segments)
    result = decode(args.decoder, model, segments)
    result.update({"split": args.split, "teacher_exact": t_exact,
                   "teacher_top1": t_rates, "teacher_top1_counts": t_top1,
                   "checkpoint": args.checkpoint})
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
