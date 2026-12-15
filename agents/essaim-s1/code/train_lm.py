#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S1 - entrainement du modele de reference P.U.L.S.E. sur un corpus donne.

Architecture (identique pour tous les runs S1, choix documente) :
  - tokenizer BPE 1024 appris sur la partie train du corpus (byte-level : pas
    de jeton inconnu)
  - embedding de dimension d, GRU causal 1 couche, tete de sortie liee a
    l'embedding (donc hidden = d)
  - params = V*d + 3*d*(2d+1) : d=160 -> 317 920 parametres (ordre de grandeur
    de la reference "300k")
Hyperparametres : AdamW lr 3e-3 -> 3e-4 (cosine, warmup 200 pas), clip 1.0,
batch et longueur de sequence fixes par la ligne de commande, 2 800 pas max,
budget 900 s max.

Usage :
  python3 scripts/train_lm.py --corpus data/corpus/s1_long --seed 1234 \
      --steps 2800 --time-budget 900 --tag s1_long_s1234
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


# --------------------------------------------------------------------------- #
# Donnees
# --------------------------------------------------------------------------- #
def load_lines(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f if l.strip()]


def train_bpe(lines: list[str], vocab_size: int, path: str) -> Tokenizer:
    if os.path.exists(path):
        return Tokenizer.from_file(path)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[PAD]", "[BOS]", "[EOS]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(lines, trainer=trainer)
    tok.save(path)
    return tok


def encode_stream(tok: Tokenizer, lines: list[str], pad_id: int, bos_id: int,
                  eos_id: int) -> np.ndarray:
    ids: list[int] = []
    for ln in lines:
        ids.append(bos_id)
        ids.extend(tok.encode(ln).ids)
        ids.append(eos_id)
    return np.asarray(ids, dtype=np.int64)


# --------------------------------------------------------------------------- #
# Modele
# --------------------------------------------------------------------------- #
class GRULM(nn.Module):
    def __init__(self, vocab: int, d: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True)
        nn.init.uniform_(self.emb.weight, -0.1, 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.emb(x))
        return F.linear(h, self.emb.weight)  # tete liee

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model: nn.Module, data: np.ndarray, seq: int, batch: int,
             device: str) -> dict:
    """bpc, top-1, top-5 et suites de 4 jetons exactes (teacher forcing)."""
    model.eval()
    n_blocks = (len(data) - 1) // seq
    xs = data[: n_blocks * seq].reshape(n_blocks, seq)
    ys = data[1: n_blocks * seq + 1].reshape(n_blocks, seq)
    loss_sum, tok_n = 0.0, 0
    top1 = top5 = exact4_hits = exact4_pos = 0
    for i in range(0, n_blocks, batch):
        xb = torch.from_numpy(xs[i: i + batch]).to(device)
        yb = torch.from_numpy(ys[i: i + batch]).to(device)
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1),
                               reduction="sum")
        loss_sum += float(loss)
        tok_n += yb.numel()
        t1 = logits.argmax(-1)
        top1 += int((t1 == yb).sum())
        k = min(5, logits.size(-1))
        top5 += int((logits.topk(k, dim=-1).indices == yb.unsqueeze(-1)).any(-1).sum())
        # suites de 4 jetons : aux positions j ou j+4 tient dans le bloc
        if seq >= 5:
            eq = (t1 == yb)                       # (B, T)
            win = eq[:, :-3] & eq[:, 1:-2] & eq[:, 2:-1] & eq[:, 3:]
            exact4_hits += int(win.sum())
            exact4_pos += win.numel()
    model.train()
    return {
        "bpc": round(loss_sum / tok_n / math.log(2), 5),
        "top1": round(top1 / tok_n, 5),
        "top5": round(top5 / tok_n, 5),
        "exact4_rate": round(exact4_hits / max(1, exact4_pos), 6),
        "tokens": tok_n,
    }


@torch.no_grad()
def four_gram_on_samples(model: nn.Module, tok: Tokenizer, lines: list[str],
                         bos_id: int, eos_id: int, n: int = 30,
                         seed: int = 0) -> dict:
    """Generation forcee sur 30 phrases de test : ou les 4 jetons suivants
    sont-ils tous justes ? (criteres B du protocole)"""
    import random
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(lines)), min(n, len(lines))))
    det = []
    for i in idx:
        ids = [bos_id] + tok.encode(lines[i]).ids + [eos_id]
        if len(ids) < 7:
            continue
        pred = model(torch.tensor([ids[:-1]])).argmax(-1)[0].tolist()
        y = ids[1:]
        eq = [int(p) == int(t) for p, t in zip(pred, y)]
        runs = sum(1 for j in range(len(eq) - 3) if all(eq[j: j + 4]))
        det.append({"phrase": lines[i][:90], "jetons": len(y),
                    "suites4_exactes": runs,
                    "4_exacts_au_debut": bool(all(eq[:4]))})
    return {"echantillons": len(det),
            "avec_au_moins_une_suite4": sum(1 for d in det if d["suites4_exactes"] > 0),
            "avec_4_exacts_au_debut": sum(1 for d in det if d["4_exacts_au_debut"]),
            "details": det}


# --------------------------------------------------------------------------- #
# Grille B (regle ecrite avant les runs, cf. docs/ESSAIM_S1_DONNEES.md)
# --------------------------------------------------------------------------- #
STOP_VERBS_FALLBACK = {
    "est", "sont", "etait", "etaient", "fut", "furent", "a", "ont", "avait",
    "avaient", "fait", "font", "dit", "disait", "sait", "savait", "peut",
    "pouvait", "veut", "voulait", "va", "allait", "vient", "venait", "prend",
    "prit", "mit", "regarde", "regardait", "repond", "repondit", "demande",
    "demanda", "croit", "croyait", "voit", "vit", "semble", "semblait",
    "devient", "devint", "reste", "restait", "faut", "fallait", "serait",
    "seraient", "aurait", "auraient", "soit", "soient", "etre", "avoir",
}


def accented(s: str) -> str:
    return "".join(c for c in s if c.isalpha())


def words_of(s: str) -> list[str]:
    return re.findall(r"[A-Za-zÀ-ÿ]+(?:-[A-Za-zÀ-ÿ]+)*", s)


def build_train_word_set(lines: list[str]) -> tuple[set[str], set[str]]:
    toks, verbs = set(), set()
    for ln in lines:
        for w in words_of(ln):
            wl = w.lower()
            toks.add(wl)
            if wl in STOP_VERBS_FALLBACK:
                verbs.add(wl)
    # verbes : formes fléchies frequentes reperees par suffixes de conjugaison
    for w in toks:
        if re.search(r"(ait|aient|erait|eraient|ons|ez|ait|èrent|a|as|ames|ates|"
                     r"e|es|ent|it|irent|ut|urent)$", w) and len(w) > 3:
            verbs.add(w)
    return toks, verbs


def build_train_ngrams(lines: list[str], n: int = 5) -> set[tuple[str, ...]]:
    grams = set()
    for ln in lines:
        w = [x.lower() for x in words_of(ln)]
        for i in range(len(w) - n + 1):
            grams.add(tuple(w[i: i + n]))
    return grams


def grid_b(sample: str, train_words: set[str], train_verbs: set[str],
           train_5grams: set[tuple[str, ...]]) -> dict:
    """Regle B : 5 conditions cumulatives (cf. doc)."""
    s = sample.strip()
    w = words_of(s)
    reasons = []
    letters = accented(s)
    b1 = bool(re.match(r"^[A-ZÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŒÆ]", s)) and bool(re.search(r"[\.\!\?]\s*$", s))
    if not b1:
        reasons.append("B1 (majuscule initiale / ponctuation finale)")
    if not (4 <= len(w) <= 20):
        reasons.append("B2 (4 a 20 mots)")
    oov = [x for x in w if x.lower() not in train_words]
    if oov:
        reasons.append("B3 (mot hors vocabulaire: %s)" % ", ".join(oov[:3]))
    if re.search(r"([A-Za-zÀ-ÿ]+)(\s+\1){2,}", s, re.I):
        reasons.append("B4 (mot repete 3 fois)")
    if re.search(r"[^\w\sÀ-ÿ.,;:!?'’«»\-—…()\u202f]", s):
        reasons.append("B4 (caractere non francais)")
    n5 = [tuple(x.lower() for x in w[i: i + 5]) for i in range(len(w) - 4)]
    copied = [g for g in n5 if g in train_5grams]
    if copied:
        reasons.append("B5 (5 mots copies du train: '%s')" % " ".join(copied[0]))
    has_verb = any(x.lower() in train_verbs for x in w)
    if not has_verb:
        reasons.append("B6 (aucun verbe conjugue connu)")
    return {"ok": not reasons, "raisons": reasons}


# --------------------------------------------------------------------------- #
# Generation (echantillonnage) pour la grille B
# --------------------------------------------------------------------------- #
@torch.no_grad()
def sample_text(model: GRULM, tok: Tokenizer, bos_id: int, seed: int,
                n: int = 30, max_new: int = 24, device: str = "cpu") -> list[str]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    model.eval()
    out = []
    for _ in range(n):
        ids = [bos_id]
        for _ in range(max_new):
            x = torch.tensor([ids], device=device)
            logits = model(x)[0, -1] / 0.8
            v, _ = torch.topk(logits, 40)
            probs = F.softmax(torch.where(logits < v[-1], torch.full_like(logits, -1e9),
                                          logits), dim=-1)
            nxt = int(torch.multinomial(probs.cpu(), 1, generator=g))
            ids.append(nxt)
            if tok.token_to_id("[EOS]") == nxt:
                break
        out.append(tok.decode(ids[1:], skip_special_tokens=True).strip())
    model.train()
    return out


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--steps", type=int, default=2800)
    ap.add_argument("--time-budget", type=float, default=900.0)
    ap.add_argument("--d", type=int, default=160)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--bench-steps", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(RES, exist_ok=True)

    tr = load_lines(os.path.join(args.corpus, "train.txt"))
    va = load_lines(os.path.join(args.corpus, "val.txt"))
    te = load_lines(os.path.join(args.corpus, "test.txt"))

    os.makedirs(os.path.join(ROOT, "data", "tok"), exist_ok=True)
    tok_path = os.path.join(ROOT, "data", "tok", f"bpe{args.vocab}_{os.path.basename(args.corpus)}.json")
    t0 = time.time()
    tok = train_bpe(tr, args.vocab, tok_path)
    bpe_seconds = time.time() - t0
    V = tok.get_vocab_size()
    pad_id, bos_id, eos_id = (tok.token_to_id("[PAD]"), tok.token_to_id("[BOS]"),
                              tok.token_to_id("[EOS]"))

    train_ids = encode_stream(tok, tr, pad_id, bos_id, eos_id)
    val_ids = encode_stream(tok, va, pad_id, bos_id, eos_id)
    test_ids = encode_stream(tok, te, pad_id, bos_id, eos_id)

    model = GRULM(V, args.d).to("cpu")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * (
            0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))

    total_tokens_per_step = args.batch * args.seq
    n_blocks = (len(train_ids) - 1) // args.seq
    rng = np.random.default_rng(args.seed)

    def get_batch():
        # positions de debut de bloc dans le flux, pas des identifiants de jeton
        starts = rng.integers(0, n_blocks, size=args.batch) * args.seq
        xs = starts[:, None] + np.arange(args.seq)[None, :]
        ys = xs + 1
        return (torch.from_numpy(train_ids[xs]), torch.from_numpy(train_ids[ys]))

    steps_done, losses = 0, []
    t_train = time.time()
    model.train()
    for step in range(args.steps):
        xb, yb = get_batch()
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        steps_done = step + 1
        if step % 200 == 0:
            print(f"step {step:5d} loss {float(loss):.4f} "
                  f"elapsed {time.time()-t_train:6.1f}s", flush=True)
        if args.bench_steps and step + 1 >= args.bench_steps:
            break
        if time.time() - t_train > args.time_budget:
            print(f"budget temps atteint a {steps_done} pas", flush=True)
            break
    train_seconds = time.time() - t_train

    if args.bench_steps:
        print(json.dumps({"tag": args.tag, "d": args.d, "params": model.n_params(),
                          "steps": steps_done, "train_seconds": round(train_seconds, 2),
                          "sec_per_step": round(train_seconds / max(1, steps_done), 4),
                          "tokens_per_step": total_tokens_per_step,
                          "vocab": V, "bpe_seconds": round(bpe_seconds, 1),
                          "corpus_train_tokens": int(len(train_ids))}, indent=2))
        return

    metrics = {
        "tag": args.tag, "corpus": os.path.relpath(args.corpus, ROOT),
        "seed": args.seed, "d": args.d, "params": model.n_params(),
        "vocab": V, "batch": args.batch, "seq": args.seq, "lr": args.lr,
        "steps_requested": args.steps, "steps_done": steps_done,
        "train_seconds": round(train_seconds, 1),
        "total_seconds": round(time.time() - t0, 1),
        "bpe_seconds": round(bpe_seconds, 1),
        "train_tokens": int(len(train_ids)),
        "epochs_equivalent": round(steps_done * total_tokens_per_step / len(train_ids), 3),
        "final_train_loss": round(float(np.mean(losses[-100:])), 4),
        "chars_train": sum(len(x) for x in tr),
        "chars_val": sum(len(x) for x in va),
        "chars_test": sum(len(x) for x in te),
        "lines_train": len(tr), "lines_val": len(va), "lines_test": len(te),
        "val": evaluate(model, val_ids, args.seq, args.batch, "cpu"),
        "test": evaluate(model, test_ids, args.seq, args.batch, "cpu"),
        "time_budget_s": args.time_budget,
    }

    # grille B sur 30 echantillons
    train_words, train_verbs = build_train_word_set(tr)
    train_5 = build_train_ngrams(tr, 5)
    samples = sample_text(model, tok, bos_id, seed=args.seed + 7)
    judged = []
    for s in samples:
        j = grid_b(s, train_words, train_verbs, train_5)
        judged.append({"texte": s, **j})
    metrics["grid_b"] = {
        "echantillons": len(judged),
        "corrects": sum(1 for j in judged if j["ok"]),
        "details": judged,
    }
    # part des mots generes presents au vocabulaire d'entrainement
    gen_words = [w.lower() for j in judged for w in words_of(j["texte"])]
    metrics["generated_word_in_vocab"] = round(
        sum(1 for w in gen_words if w in train_words) / max(1, len(gen_words)), 4)
    metrics["generated_words"] = len(gen_words)
    metrics["four_gram_30"] = four_gram_on_samples(
        model, tok, te, bos_id, eos_id, n=30, seed=args.seed + 11)
    metrics["four_gram_30"].pop("details", None)
    with open(os.path.join(RES, f"s1_run_{args.tag}.fourgram.json"), "w", encoding="utf-8") as f:
        json.dump(four_gram_on_samples(model, tok, te, bos_id, eos_id, n=30,
                                      seed=args.seed + 11), f, ensure_ascii=False, indent=2)

    out = os.path.join(RES, f"s1_run_{args.tag}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: metrics[k] for k in ("tag", "params", "steps_done",
                                              "train_seconds", "val", "test",
                                              "generated_word_in_vocab")}, indent=2))
    print("grille B :", metrics["grid_b"]["corrects"], "/", metrics["grid_b"]["echantillons"])
    print("->", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
