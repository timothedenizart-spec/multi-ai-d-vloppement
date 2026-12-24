"""Levier ``eval-paquets`` : evaluation par paquets de fenetres, bit-exacte.

L'evaluation refait a chaque appel la lecture des fenetres de validation et
le decoupage/padding des phrases de test, puis appelle le modele lot par lot
(batch 16).  Ce module prepare ces lots **par paquets** dans une enveloppe
bornee par la garde memoire, les garde en cache pour les evaluations suivantes
(memes fenetres, memes phrases, memes lots), et execute exactement les memes
appels de modele, dans le meme ordre, avec la meme formule et le meme ordre
d'accumulation des pertes.

Meme fenetres, meme ordre, meme moyenne : les valeurs retournees (val_loss,
val_bpc_full, val_top1, nll, bpc, tokens, chars, top1) sont identiques au bit
pres au chemin d'origine.  Seule `duree_s` peut differer (temps de preparation
et de calcul).  Preuve : tests/test_paquets_eval_bits.py.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from systeme_common import garde_memoire

LN2 = 0.6931471805599453
# Nombre de lots (batchs) par paquet de travail.  Modifiable par les tests
# pour forcer plusieurs paquets sur un petit jeu.
PAQUET_LOTS = 16


class PaquetsEval:
    """Prepare et met en cache des lots d'evaluation par paquets bornes."""

    def __init__(self, tok=None):
        self.tok = tok
        self._cache_val: dict = {}
        self._cache_phr: dict = {}
        # Enveloppe memoire : au plus 1/8 de la garde dynamique et 256 Mo.
        garde = int(garde_memoire()["garde_octets"])
        self.limite_octets = max(1, min(garde // 8, 256 * 1024 * 1024))

    # ------------------------------------------------------------------ #
    # Fenetres de validation
    # ------------------------------------------------------------------ #
    def lots_val(self, corpus, max_windows: int | None, batch_size: int = 16,
                 seq_len: int = 128) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        cle = (str(corpus.root), int(corpus.counts["val"]), int(max_windows or 0),
               int(batch_size), int(seq_len))
        cache = self._cache_val.get(cle)
        if cache is not None:
            return cache
        n_windows = corpus.counts["val"] // (seq_len + 1)
        if n_windows < 1:
            raise ValueError("validation trop courte")
        count = n_windows if max_windows is None else min(int(max_windows), n_windows)
        starts = [int(i * n_windows / count) * (seq_len + 1) for i in range(count)]
        octets_lot = 3 * seq_len * 8 * int(batch_size)
        # Taille de paquet en lots, bornee par l'enveloppe memoire (et au moins 1).
        lots_par_paquet = max(1, min(int(PAQUET_LOTS), self.limite_octets // max(1, octets_lot)))
        lots: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        octets_total = 0
        paquet: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for b0 in range(0, count, batch_size):
            chunk = starts[b0:b0 + batch_size]
            nb = len(chunk)
            xb = np.empty((nb, seq_len), dtype=np.int64)
            yb = np.empty((nb, seq_len), dtype=np.int64)
            ylb = np.empty((nb, seq_len), dtype=np.int64)
            for j, s in enumerate(chunk):
                toks, lens = corpus._gather("val", s, seq_len + 1)
                xb[j] = toks[:-1]
                yb[j] = toks[1:]
                ylb[j] = lens[1:]
            lot = (torch.from_numpy(xb), torch.from_numpy(yb), torch.from_numpy(ylb))
            paquet.append(lot)
            octets_total += int(xb.nbytes + yb.nbytes + ylb.nbytes)
            if len(paquet) >= lots_par_paquet:
                lots.extend(paquet)
                paquet = []
        lots.extend(paquet)
        if octets_total <= self.limite_octets:
            self._cache_val[cle] = lots
        return lots

    # ------------------------------------------------------------------ #
    # Phrases de test
    # ------------------------------------------------------------------ #
    def _preparer_lots_phrases(self, rows: list[dict], batch_size: int = 16):
        items = []
        for row in rows:
            ids, lens = self.tok.encode_with_lengths(row["text"])
            items.append((ids[:-1], ids[1:], lens[1:]))
        items.sort(key=lambda z: len(z[0]))
        lots = []
        octets = 0
        for i in range(0, len(items), batch_size):
            chunk = items[i:i + batch_size]
            maxlen = max(len(x) for x, _, _ in chunk)
            xs, ys, yls = [], [], []
            for x, y, yl in chunk:
                pad = maxlen - len(x)
                xs.append(x + [0] * pad)
                ys.append(y + [0] * pad)
                yls.append(yl + [0] * pad)
            x = torch.tensor(xs, dtype=torch.long)
            y = torch.tensor(ys, dtype=torch.long)
            yl = torch.tensor(yls, dtype=torch.long)
            lots.append((x, y, yl))
            octets += int(x.numel() + y.numel() + yl.numel()) * 8
        return lots, octets

    def lots_phrases(self, rows: list[dict], batch_size: int = 16):
        cle = (tuple(r.get("text", "") for r in rows), int(batch_size))
        cache = self._cache_phr.get(cle)
        if cache is not None:
            return cache
        lots, octets = self._preparer_lots_phrases(rows, batch_size)
        if octets <= self.limite_octets:
            self._cache_phr[cle] = lots
        return lots

    # ------------------------------------------------------------------ #
    # Evaluations (memes operations, meme ordre que phase1_train)
    # ------------------------------------------------------------------ #
    def evaluer_val(self, model, corpus, max_windows: int | None,
                    batch_size: int = 16) -> dict:
        model.eval()
        total_nll = 0.0
        total_tokens = 0
        total_chars = 0
        correct = 0
        t0 = time.time()
        lots = self.lots_val(corpus, max_windows, batch_size)
        with torch.no_grad():
            for x, y, yl in lots:
                out = model(x, return_internals=False)
                logits = out["logits"]
                nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                      reduction="sum")
                total_nll += float(nll)
                total_tokens += int(y.numel())
                total_chars += int(yl.sum())
                correct += int((logits.argmax(dim=-1) == y).sum())
            fenetres = sum(int(x.shape[0]) for x, _, _ in lots)
        model.train()
        return {"val_loss": total_nll / max(total_tokens, 1),
                "val_bpc_full": total_nll / (max(total_chars, 1) * LN2),
                "val_top1": correct / max(total_tokens, 1),
                "val_tokens": total_tokens, "val_chars": total_chars,
                "fenetres": fenetres, "duree_s": round(time.time() - t0, 3)}

    def evaluer_phrases(self, model, tok, rows: list[dict], batch_size: int = 16) -> dict:
        if tok is not self.tok:
            self.tok = tok
        model.eval()
        lots = self.lots_phrases(rows, batch_size)
        total_nll = total_chars = total_tokens = correct = 0
        with torch.no_grad():
            for x, y, yl in lots:
                logits = model(x, return_internals=False)["logits"]
                logp = F.log_softmax(logits, dim=-1)
                nll_tok = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
                real = yl > 0
                total_nll += float((nll_tok * real).sum())
                total_tokens += int(real.sum())
                total_chars += int(yl.sum())
                correct += int(((logits.argmax(dim=-1) == y) & real).sum())
        model.train()
        return {"bpc": total_nll / (max(total_chars, 1) * LN2),
                "nll": total_nll, "chars": total_chars, "tokens": total_tokens,
                "phrases": len(rows), "top1": correct / max(total_tokens, 1)}


def activer_paquets_eval():
    """Remplace evaluate_val / evaluate_phrases de phase1_train par les paquets."""
    import phase1_train as p1

    etat = {"pm": PaquetsEval(None)}
    orig_val = p1.evaluate_val
    orig_phr = p1.evaluate_phrases

    def evaluate_val(model, corpus, max_windows, batch_size: int = 16) -> dict:
        tok = getattr(model, "tok", None)
        if tok is not None and etat["pm"].tok is not tok:
            etat["pm"].tok = tok
        return etat["pm"].evaluer_val(model, corpus, max_windows, batch_size)

    def evaluate_phrases(model, tok, rows: list[dict], batch_size: int = 16) -> dict:
        return etat["pm"].evaluer_phrases(model, tok, rows, batch_size)

    p1.evaluate_val = evaluate_val
    p1.evaluate_phrases = evaluate_phrases

    def restaurer():
        p1.evaluate_val = orig_val
        p1.evaluate_phrases = orig_phr

    return restaurer
