#!/usr/bin/env python3
"""Briques communes : cache de n-grammes non appris, GRU octet, boucle d'entrainement.

Tout est en CPU. Aucun fichier du projet n'est touche.
"""
import time

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------- n-grammes
def pack_keys(a: np.ndarray, k: int) -> np.ndarray:
    """Cle uint64 de chaque fenetre de longueur k de a (ordre des octets conserve)."""
    n = len(a) - k + 1
    key = np.zeros(n, dtype=np.uint64)
    for j in range(k):
        key = (key << np.uint64(8)) | a[j:j + n].astype(np.uint64)
    return key


class NGramCache:
    """Modele de n-grammes d'octets a tres bon marche, sans apprentissage.

    Compte les n-grammes du corpus d'entrainement (ordre 1 a max_order) puis
    interpole les ordres par Jelinek-Mercer (alpha constant). Rien n'est
    entraine : la "lecture" est une recherche dans une table triee.
    """

    def __init__(self, train: np.ndarray, max_order: int = 5, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.max_order = max_order
        self.tables = {}
        for k in range(1, max_order + 1):
            keys = pack_keys(train, k)
            uniq, cnt = np.unique(keys, return_counts=True)
            self.tables[k] = (uniq, cnt.astype(np.float64))
        self.total = float(len(train))
        uni = self.lookup(1, np.arange(256, dtype=np.uint64))
        self.p1 = (uni + 0.5) / (self.total + 128.0)

    def lookup(self, k: int, keys: np.ndarray) -> np.ndarray:
        uniq, cnt = self.tables[k]
        if len(keys) == 0:
            return np.zeros(0)
        idx = np.searchsorted(uniq, keys)
        np.clip(idx, 0, len(uniq) - 1, out=idx)
        hit = uniq[idx] == keys
        out = np.zeros(len(keys), dtype=np.float64)
        out[hit] = cnt[idx[hit]]
        return out

    def prob_targets(self, v: np.ndarray, order: int = 5) -> np.ndarray:
        """P_cache(v[i] | v[i-order+1:i]) pour chaque position i de v."""
        p = self.p1[v].astype(np.float64).copy()
        # la fenetre jointe commencant en s predit le caractere s+k-1, donc se
        # range a l'indice s+k-1 : le decalage k-1 est indispensable.
        for k in range(2, order + 1):
            m = len(v) - k + 1
            if m <= 0:
                break
            joint = pack_keys(v, k)[:m]
            ctx = pack_keys(v, k - 1)[:m]
            n_joint = self.lookup(k, joint)
            n_ctx = self.lookup(k - 1, ctx)
            lo = k - 1
            p[lo:lo + m] = (n_joint + self.alpha * p[lo:lo + m]) / (n_ctx + self.alpha)
        return p

    def logp_targets(self, v: np.ndarray, order: int = 5) -> np.ndarray:
        return np.log(self.prob_targets(v, order) + 1e-12)

    def top_next(self, ctx: bytes, order: int = 3, topk: int = 3):
        """Distribution de sortie lisible pour une cle de contexte (magasin imprimable)."""
        k = min(order, len(ctx))
        if k < 1:
            return []
        key = 0
        for b in ctx[-k:]:
            key = (key << 8) | b
        # toutes les continuations de cette cle : on relit la table (k+1)-gramme
        if k + 1 > self.max_order:
            return []
        uniq, cnt = self.tables[k + 1]
        lo = np.searchsorted(uniq, np.uint64(key << 8))
        hi = np.searchsorted(uniq, np.uint64((key << 8) | 255), side="right")
        if hi <= lo:
            return []
        sub_k, sub_c = uniq[lo:hi], cnt[lo:hi]
        out = [((int(x) & 0xFF), int(c)) for x, c in zip(sub_k, sub_c)]
        out.sort(key=lambda t: -t[1])
        tot = sum(c for _, c in out)
        return [(b, c, c / tot) for b, c, _ in [(b, c, c / tot) for b, c in out[:topk]]]


def transductive_logp(v: np.ndarray, base: NGramCache, order: int = 4, alpha: float = 8.0,
                      window: int = 20000) -> np.ndarray:
    """Cache qui apprend le flux de test au fil de l'eau (variante "triche").

    Les comptes du texte de test deja lu sont ajoutes aux comptes d'entrainement.
    Le gain mesure donc la memorisation du corpus de test, pas la generalisation.
    """
    N = len(v)
    logp = np.zeros(N, dtype=np.float64)
    hist = {k: {} for k in range(1, order + 1)}
    start = 0
    for i in range(N):
        if i == 0:
            logp[i] = np.log(base.p1[v[0]] + 1e-12)
            ctx = b""
        # proba interpolee, ordre croissant
        p = float(base.p1[v[i]])
        ctxb = v[max(0, i - order + 1):i]
        for k in range(1, order + 1):
            if len(ctxb) < k:
                break
            key = 0
            for b in ctxb[-k:]:
                key = (key << 8) | int(b)
            tbl = hist[k]
            n_joint = tbl.get((key, int(v[i])), 0)
            n_ctx = tbl.get(key, 0) - 0
            p = (n_joint + alpha * p) / (n_ctx + alpha)
        logp[i] = np.log(p + 1e-12)
        # ecriture (une passe, sans gradient)
        for k in range(1, order + 1):
            if len(ctxb) < k:
                break
            key = 0
            for b in ctxb[-k:]:
                key = (key << 8) | int(b)
            tbl = hist[k]
            tbl[key] = tbl.get(key, 0) + 1
            tbl[(key, int(v[i]))] = tbl.get((key, int(v[i])), 0) + 1
        # fenetre glissante : on oublie le passe lointain
        if i - start >= window:
            j = start
            cb = v[max(0, j - order + 1):j]
            for k in range(1, order + 1):
                if len(cb) < k:
                    break
                key = 0
                for b in cb[-k:]:
                    key = (key << 8) | int(b)
                tbl = hist[k]
                tbl[key] -= 1
                tbl[(key, int(v[j]))] -= 1
            start = j + 1
    return logp


# ---------------------------------------------------------------- modele
class ByteGRU(nn.Module):
    def __init__(self, emb: int = 32, hid: int = 128, vocab: int = 256):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.gru = nn.GRU(emb, hid, batch_first=True)
        self.head = nn.Linear(hid, vocab)

    def forward(self, x, h=None):
        e = self.emb(x)
        o, h = self.gru(e, h)
        return self.head(o), h

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def eval_probs(model, data: np.ndarray, seq: int = 96, batch: int = 32) -> np.ndarray:
    """p_modele(caractere cible) pour chaque position ; les positions sont lues en
    morceaux consecutifs non recouvrants de longueur `seq`."""
    model.eval()
    t = torch.from_numpy(data.astype(np.int64))
    n_chunks = len(data) // seq
    p = np.full(len(data), np.nan, dtype=np.float64)
    with torch.no_grad():
        for b0 in range(0, n_chunks, batch):
            idx = np.arange(b0, min(b0 + batch, n_chunks))
            x = torch.stack([t[i * seq:(i + 1) * seq] for i in idx])
            y = torch.stack([t[i * seq + 1:(i + 1) * seq + 1] for i in idx])
            logits, _ = model(x)
            prob = torch.softmax(logits, dim=-1)
            pv = prob.gather(2, y.unsqueeze(-1)).squeeze(-1).numpy()
            for r, i in enumerate(idx):
                p[i * seq + 1:(i + 1) * seq + 1] = pv[r]
    return p


def bpc_from_p(p: np.ndarray) -> float:
    m = ~np.isnan(p)
    return float(-np.mean(np.log2(p[m] + 1e-12)))


def bpc_blend(p_model: np.ndarray, p_cache: np.ndarray, lam: float) -> float:
    m = ~np.isnan(p_model)
    return float(-np.mean(np.log2(lam * p_model[m] + (1.0 - lam) * p_cache[m] + 1e-12)))


def train_bytes(cfg: dict, sets: dict, cache: NGramCache, seed: int, minutes: float,
                log_path, eval_sets=("val", "tune"), slow_sets=("shift", "leak", "unseen")):
    """Entraine le GRU octet au budget `minutes` CPU, evalue la validation a
    intervalle regulier et renvoie la courbe (temps, bpc, probabilites)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    model = ByteGRU(cfg["emb"], cfg["hid"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.0)
    seq, batch = cfg["seq"], cfg["batch"]
    train = torch.from_numpy(sets["train"].astype(np.int64))
    budget = minutes * 60.0
    curve, saved = [], {}
    t0 = time.time()
    step, next_eval, warm = 0, 0.0, 60
    chars = 0
    eval_hist = []
    slow_at = [budget * 0.5, budget * 2.0]
    while True:
        el = time.time() - t0
        if el >= budget:
            break
        frac = min(1.0, el / budget)
        lr = cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = torch.randint(0, len(train) - seq - 2, (batch,))
        x = torch.stack([train[i:i + seq] for i in idx])
        y = torch.stack([train[i + 1:i + seq + 1] for i in idx])
        logits, _ = model(x)
        loss = nn.functional.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        chars += batch * seq
        el = time.time() - t0
        if el >= next_eval:
            row = {"t": round(el, 1), "step": step, "chars": chars,
                   "train_bpc": float(loss.item() / np.log(2)), "lr": lr}
            pm = {}
            for name in eval_sets:
                p = eval_probs(model, sets[name])
                pm[name] = p
                row[f"bpc_{name}"] = round(bpc_from_p(p), 4)
            extra = {}
            for name in slow_sets:
                if name in sets and name not in pm:
                    if any(el >= s for s in slow_at) or el >= budget - 5:
                        p = eval_probs(model, sets[name])
                        extra[name] = p
                        row[f"bpc_{name}"] = round(bpc_from_p(p), 4)
            curve.append(row)
            eval_hist.append({"t": el, "p": pm, "extra": extra})
            with open(log_path, "a") as f:
                import json
                f.write(json.dumps(row) + "\n")
            prev = next_eval
            next_eval = el + cfg["eval_every"]
        if el >= budget:
            break
    for name in slow_sets:
        if name in sets and not any(name in e["extra"] for e in eval_hist):
            p = eval_probs(model, sets[name])
            eval_hist[-1]["extra"][name] = p
            curve[-1][f"bpc_{name}"] = round(bpc_from_p(p), 4)
    return model, curve, eval_hist, chars / (time.time() - t0)


def time_to(curve, key, thr):
    """Temps (s) pour atteindre bpc <= thr, interpole en log-temps entre deux
    evaluations. None si non atteint dans le budget."""
    pts = [(r["t"], r[key]) for r in curve if key in r]
    for i, (t, v) in enumerate(pts):
        if v <= thr:
            if i == 0:
                return t
            t0, v0 = pts[i - 1]
            if v0 <= thr:
                return t0
            f = (v0 - thr) / max(1e-9, v0 - v)
            return t0 + f * (t - t0)
    return None
