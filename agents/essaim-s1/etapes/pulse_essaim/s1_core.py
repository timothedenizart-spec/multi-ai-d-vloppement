#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S1 (donnees longues) : code de reference partage par l'execution directe
et par les etapes / paquets.

Tout ce qui est numerique ici est copie a l'identique de
`agents/essaim-s1/code/train_lm.py` et de
`agents/essaim-s1/code/build_corpus_long_fr.py`. Seuls les chemins d'entree et
de sortie sont parametres. Ainsi une etape de worker appelle exactement la meme
fonction que l'execution normale.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import re
import unicodedata

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .s1_corpus import (  # noqa: E402,F401  (re-export pour l'execution directe)
    BOOKS, build_corpus_direct, clean_lines, corpus_stats, decode,
    dedup_and_split, header_title, keep_sentence, make_short_bucket,
    norm_key, process_book, split_sentences, word_count, write_corpus_outputs,
)


from .s1_token import (  # noqa: E402,F401  (re-export)
    encode_line_ids, encode_stream, get_tokenizer, load_lines,
)


# --------------------------------------------------------------------------- #
# Modele GRULM (identique a train_lm.py)
# --------------------------------------------------------------------------- #
class GRULM(nn.Module):
    def __init__(self, vocab: int, d: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True)
        nn.init.uniform_(self.emb.weight, -0.1, 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.emb(x))
        return F.linear(h, self.emb.weight)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def lr_lambda(steps: int):
    return lambda s: min(1.0, (s + 1) / 200) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))


def make_optimizer_scheduler(model, lr: float, steps: int):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(steps))
    return opt, sched


def init_state(cfg: dict) -> dict:
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model = GRULM(cfg["vocab"], cfg["d"]).to("cpu")
    opt, sched = make_optimizer_scheduler(model, cfg["lr"], cfg["steps"])
    rng = np.random.default_rng(cfg["seed"])
    torch_rng = torch.get_rng_state().clone()
    return {
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "sched": sched.state_dict(),
        "rng": rng.bit_generator.state,
        "torch_rng": torch_rng,
        "step": 0,
        "config": dict(cfg),
        "seed": cfg["seed"],
    }


def model_from_state(state: dict, threads: int = 4) -> tuple:
    torch.set_num_threads(threads)
    cfg = state["config"]
    model = GRULM(cfg["vocab"], cfg["d"]).to("cpu")
    model.load_state_dict(state["model"])
    return model, cfg


def train_steps(model, opt, sched, rng, train_ids, n_steps: int,
                batch: int, seq: int, vocab: int, log_fn=None) -> dict:
    """Meme boucle que train_lm.py, pour n_steps pas a partir de l'etat courant."""
    n_blocks = (len(train_ids) - 1) // seq
    losses = []
    model.train()
    chunk = 200
    for k in range(n_steps):
        starts = rng.integers(0, n_blocks, size=batch) * seq
        xs = starts[:, None] + np.arange(seq)[None, :]
        ys = xs + 1
        xb = torch.from_numpy(train_ids[xs])
        yb = torch.from_numpy(train_ids[ys])
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, vocab), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        if log_fn is not None and (k + 1) % chunk == 0:
            log_fn(k + 1, n_steps, losses[-1])
    return {
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_mean": float(np.mean(losses)) if losses else None,
        "loss_last100_mean": float(np.mean(losses[-100:])) if losses else None,
        "steps": len(losses),
    }


# --------------------------------------------------------------------------- #
# Evaluation (identique a evaluate() de train_lm.py)
# --------------------------------------------------------------------------- #
def eval_prepare(data: np.ndarray, seq: int) -> tuple[np.ndarray, np.ndarray]:
    n_blocks = (len(data) - 1) // seq
    xs = data[: n_blocks * seq].reshape(n_blocks, seq)
    ys = data[1: n_blocks * seq + 1].reshape(n_blocks, seq)
    return xs, ys


def eval_one_batch(model, xs: np.ndarray, ys: np.ndarray, i: int,
                   batch: int, seq: int) -> tuple[float, int, int, int, int, int]:
    """Memes operations que la boucle de evaluate(), pour un lot."""
    xb = torch.from_numpy(xs[i: i + batch])
    yb = torch.from_numpy(ys[i: i + batch])
    logits = model(xb)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1),
                           reduction="sum")
    loss_sum = float(loss)
    tok_n = int(yb.numel())
    t1 = logits.argmax(-1)
    top1 = int((t1 == yb).sum())
    k = min(5, logits.size(-1))
    top5 = int((logits.topk(k, dim=-1).indices == yb.unsqueeze(-1)).any(-1).sum())
    exact4_hits = exact4_pos = 0
    if seq >= 5:
        eq = (t1 == yb)
        win = eq[:, :-3] & eq[:, 1:-2] & eq[:, 2:-1] & eq[:, 3:]
        exact4_hits = int(win.sum())
        exact4_pos = int(win.numel())
    return loss_sum, tok_n, top1, top5, exact4_hits, exact4_pos


@torch.no_grad()
def evaluate_direct_acc(model, data: np.ndarray, seq: int, batch: int) -> dict:
    """Meme boucle que evaluate() de train_lm.py : rend l'accumulateur brut
    (permet de comparer aussi les bits de la somme flottante)."""
    model.eval()
    xs, ys = eval_prepare(data, seq)
    n_blocks = xs.shape[0]
    acc = {"loss_sum": 0.0, "tok_n": 0, "top1": 0, "top5": 0,
           "exact4_hits": 0, "exact4_pos": 0}
    for i in range(0, n_blocks, batch):
        ls, tn, t1, t5, e4h, e4p = eval_one_batch(model, xs, ys, i, batch, seq)
        acc["loss_sum"] += ls
        acc["tok_n"] += tn
        acc["top1"] += t1
        acc["top5"] += t5
        acc["exact4_hits"] += e4h
        acc["exact4_pos"] += e4p
    model.train()
    return acc


@torch.no_grad()
def evaluate_direct(model, data: np.ndarray, seq: int, batch: int) -> dict:
    acc = evaluate_direct_acc(model, data, seq, batch)
    return eval_metrics_from_acc(acc)


def eval_metrics_from_acc(acc: dict) -> dict:
    tok_n = acc["tok_n"]
    return {
        "bpc": round(acc["loss_sum"] / tok_n / math.log(2), 5),
        "top1": round(acc["top1"] / tok_n, 5),
        "top5": round(acc["top5"] / tok_n, 5),
        "exact4_rate": round(acc["exact4_hits"] / max(1, acc["exact4_pos"]), 6),
        "tokens": tok_n,
    }


# --------------------------------------------------------------------------- #
# Generation et grille B (identique a train_lm.py)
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


@torch.no_grad()
def four_gram_on_samples(model, tok, lines: list[str], bos_id: int, eos_id: int,
                         n: int = 30, seed: int = 0) -> dict:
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


@torch.no_grad()
def sample_text(model, tok, bos_id: int, seed: int, n: int = 30,
                max_new: int = 24, device: str = "cpu") -> list[str]:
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


def grid_b_block(model, tok, bos_id: int, train_lines: list[str],
                 seed: int) -> dict:
    train_words, train_verbs = build_train_word_set(train_lines)
    train_5 = build_train_ngrams(train_lines, 5)
    samples = sample_text(model, tok, bos_id, seed=seed + 7)
    judged = []
    for s in samples:
        j = grid_b(s, train_words, train_verbs, train_5)
        judged.append({"texte": s, **j})
    gen_words = [w.lower() for j in judged for w in words_of(j["texte"])]
    return {
        "grid_b": {
            "echantillons": len(judged),
            "corrects": sum(1 for j in judged if j["ok"]),
            "details": judged,
        },
        "generated_word_in_vocab": round(
            sum(1 for w in gen_words if w in train_words) / max(1, len(gen_words)), 4),
        "generated_words": len(gen_words),
    }
