"""Couche accelerateur pour l'entrainement P.U.L.S.E. (flag activable, chemin d'origine intact).

Tout est bit-identique : memes formules, memes operations ATen dans le meme ordre
de reduction, memes graines.  La couche ajoute seulement :
  - DeltaLoop : boucle DeltaNet executee sans noeuds autograd Python par pas,
    avec une retropropagation dediee qui reproduit au bit pres celle de PyTorch ;
  - ctm_forward_accel : supprime la copie morte ``synchronization`` quand
    ``return_states`` est faux (l'original la calcule puis la retire du dict) ;
  - FluxLots : arene de lots prealloues remplie en place (memes offsets/graines
    que pulse.tokenizer.token_batch) ;
  - Evaluateur : fenetres et phrases preparees une fois, memes lots/reductions ;
  - helpers de checkpoint atomique.

Aucun fichier du modele (vendor/socle_e1) n'est modifie.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve()
_PARENTS = list(_HERE.parents)
_VENDOR_CANDIDATES = []
for _base in _PARENTS:
    _VENDOR_CANDIDATES.extend([
        _base / "vendor" / "socle_e1",
        _base / "vendor",
        _base / "etape10-exec" / "vendor" / "socle_e1",
        _base / "etape10-palier2" / "vendor",
    ])
for _cand in _VENDOR_CANDIDATES:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

from pulse.memory import DeltaNetMemory, _causal_shift  # noqa: E402
from pulse.ctm import CTMCore  # noqa: E402
from pulse.tokenizer import token_batch  # noqa: E402

LN2 = math.log(2.0)


# --------------------------------------------------------------------------- #
# DeltaNet : boucle avec retropropagation dediee, bit-identique
# --------------------------------------------------------------------------- #
class DeltaLoop(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, alpha, beta):
        b, L, h, dh = q.shape
        d = h * dh
        need = ctx.needs_input_grad[0]
        state = q.new_zeros(b, h, dh, dh)
        outputs = q.new_empty(b, L, d)
        k_col = k.unsqueeze(-1)
        q_col = q.unsqueeze(-1)
        k_row = k.unsqueeze(-2)
        tmp = q.new_empty(b, h, dh, dh)
        if need:
            states = q.new_empty(L, b, h, dh, dh)
            deltas = q.new_empty(b, L, h, dh)
            resids = q.new_empty(b, L, h, dh)
        for t in range(L):
            k_t = k[:, t]
            v_t = v[:, t]
            v_pred = torch.matmul(state, k_col[:, t]).squeeze(-1)
            resid = v_t - v_pred
            delta = resid * beta[:, t]
            torch.mul(delta.unsqueeze(-1), k_row[:, t], out=tmp)
            state.mul_(alpha[:, t]).add_(tmp)
            outputs[:, t] = torch.matmul(state, q_col[:, t]).squeeze(-1).reshape(b, d)
            if need:
                states[t] = state
                deltas[:, t] = delta
                resids[:, t] = resid
        if need:
            ctx.save_for_backward(q, k, alpha, beta, states, deltas, resids)
            ctx.shape = (b, L, h, dh)
        return outputs

    @staticmethod
    def backward(ctx, grad_out):
        q, k, alpha, beta, states, deltas, resids = ctx.saved_tensors
        b, L, h, dh = ctx.shape
        BH = b * h
        d = h * dh
        go = grad_out.reshape(b, L, h, dh)
        dq = q.new_empty(b, L, h, dh)
        dk = q.new_empty(b, L, h, dh)
        dv = q.new_empty(b, L, h, dh)
        dalpha = q.new_empty(b, L, h, 1, 1)
        dbeta = q.new_empty(b, L, h, 1)
        zero_state = q.new_zeros(b, h, dh, dh)
        dS = go[:, L - 1].unsqueeze(-1) * q[:, L - 1].unsqueeze(-2)
        tmp = q.new_empty(b, h, dh, dh)
        tmp_mv = q.new_empty(BH, dh, 1)
        dDelta = q.new_empty(b, h, dh)
        dk_outer = q.new_empty(b, h, dh)
        dres = q.new_empty(b, h, dh)
        dpred = q.new_empty(b, h, dh)
        k_row = k.unsqueeze(-2)
        q_row = q.unsqueeze(-2)
        for t in range(L - 1, -1, -1):
            do_t = go[:, t]
            S_t = states[t]
            S_prev = states[t - 1] if t else zero_state
            if t != L - 1:
                torch.mul(do_t.unsqueeze(-1), q_row[:, t], out=tmp)
                dS.add_(tmp)
            torch.bmm(S_t.reshape(BH, dh, dh).transpose(1, 2),
                      do_t.reshape(BH, dh, 1), out=tmp_mv)
            dq[:, t].copy_(tmp_mv.reshape(b, h, dh))
            torch.mul(dS, S_prev, out=tmp)
            dalpha[:, t].copy_(torch.sum(tmp, dim=(-2, -1), keepdim=True))
            torch.mul(dS, k_row[:, t], out=tmp)
            torch.sum(tmp, dim=-1, out=dDelta)
            torch.mul(dS, deltas[:, t].unsqueeze(-1), out=tmp)
            torch.sum(tmp, dim=-2, out=dk_outer)
            dbeta[:, t].copy_(torch.sum(dDelta * resids[:, t], dim=-1, keepdim=True))
            torch.mul(dDelta, beta[:, t], out=dres)
            dv[:, t].copy_(dres)
            torch.neg(dres, out=dpred)
            torch.bmm(S_prev.reshape(BH, dh, dh).transpose(1, 2),
                      dpred.reshape(BH, dh, 1), out=tmp_mv)
            dk[:, t].copy_(dk_outer)
            dk[:, t].add_(tmp_mv.reshape(b, h, dh))
            torch.mul(dpred.unsqueeze(-1), k_row[:, t], out=tmp)
            dS.mul_(alpha[:, t]).add_(tmp)
        return dq, dk, dv, dalpha, dbeta


_ORIG_DELTA_FORWARD = DeltaNetMemory.forward


# Formes (heads, d_head) et batch pour lesquelles DeltaLoop est prouve bit-exact
# (sortie + gradient x + gradients parametres) par les tests de verification.
# Hors de ces formes, on delegue au chemin d'origine (aucun compromis).
_DELTA_FORMES_PROUVEES = frozenset({(2, 24), (4, 16), (4, 24)})


def delta_forme_valide(b: int, heads: int, dh: int) -> bool:
    return int(b) >= 2 and (int(heads), int(dh)) in _DELTA_FORMES_PROUVEES


def delta_forward_accel(self, x: torch.Tensor, return_state: bool = False) -> dict:
    b = int(x.shape[0])
    if (return_state or not delta_forme_valide(b, self.n_heads, self.d_head)):
        return _ORIG_DELTA_FORWARD(self, x, return_state=return_state)
    b, length, d = x.shape
    heads, dh = self.n_heads, self.d_head
    keys_src = _causal_shift(x, self.key_shift)
    q = F.normalize(self.q_proj(x).view(b, length, heads, dh), dim=-1)
    k = F.normalize(self.k_proj(keys_src).view(b, length, heads, dh), dim=-1)
    v = self.v_proj(x).view(b, length, heads, dh)
    alpha = torch.sigmoid(self.alpha_gate(x)).view(b, length, heads, 1, 1)
    beta = torch.sigmoid(self.beta_gate(x)).view(b, length, heads, 1)
    out_stack = DeltaLoop.apply(q, k, v, alpha, beta)
    out = self.out_proj(out_stack)
    return {"out": out}


# --------------------------------------------------------------------------- #
# CTM : evite la copie morte "synchronization" (calculee puis retiree)
# --------------------------------------------------------------------------- #
_ORIG_CTM_FORWARD = CTMCore.forward


def ctm_forward_accel(self, x, return_states=False, n_ticks=None, use_sync=True):
    if return_states:
        return _ORIG_CTM_FORWARD(self, x, return_states=True, n_ticks=n_ticks,
                                 use_sync=use_sync)
    if x.dim() != 3 or x.shape[-1] != self.d_model:
        raise ValueError(f"expected (B, L, {self.d_model}), got {tuple(x.shape)}")
    ticks = self.n_ticks if n_ticks is None else int(n_ticks)
    if ticks < 1:
        raise ValueError("n_ticks must be >= 1")
    batch, length, d = x.shape
    history = x.new_zeros(batch, length, self.window, d)
    state = None
    logits, latents, decays = [], [], []
    for _ in range(ticks):
        z = torch.tanh(self.nlm(x, history))
        history = torch.cat([z.unsqueeze(2), history[:, :, :-1]], dim=2)
        state, rho = self.sync(z, state)
        if use_sync:
            q = self.synchronization_readout(state, z)
            gated = z + torch.sigmoid(self.post_gate(z)) * self.sync_proj(q)
        else:
            gated = z
        h = self.norm(gated)
        logits.append(self.readout(h))
        latents.append(h)
        decays.append(rho)
    return {
        "logits": torch.stack(logits, dim=1),
        "latents": torch.stack(latents, dim=1),
        "decay": torch.stack([d_.expand(batch) for d_ in decays]),
        "final": logits[-1],
    }


# --------------------------------------------------------------------------- #
# Activation / desactivation sur un modele (chemin d'origine intact)
# --------------------------------------------------------------------------- #
def activer_modele(model, *, delta=True, ctm=True):
    """Pose les methodes accelerees sur les instances du modele (sans modifier le code source)."""
    n = 0
    for m in model.modules():
        if isinstance(m, DeltaNetMemory) and delta:
            if "_orig_forward" not in m.__dict__:
                m._orig_forward = m.forward
            m.forward = types.MethodType(delta_forward_accel, m)
            n += 1
        elif isinstance(m, CTMCore) and ctm:
            if "_orig_forward" not in m.__dict__:
                m._orig_forward = m.forward
            m.forward = types.MethodType(ctm_forward_accel, m)
            n += 1
    return n


def desactiver_modele(model):
    for m in model.modules():
        if "_orig_forward" in m.__dict__:
            m.forward = m.__dict__.pop("_orig_forward")


class Accelerateur:
    """Context manager : active la couche sur un ou plusieurs modeles."""

    def __init__(self, *models, delta=True, ctm=True, actif=True):
        self.models = models
        self.delta = delta
        self.ctm = ctm
        self.actif = actif

    def __enter__(self):
        if self.actif:
            for m in self.models:
                activer_modele(m, delta=self.delta, ctm=self.ctm)
        return self

    def __exit__(self, *exc):
        for m in self.models:
            desactiver_modele(m)


# --------------------------------------------------------------------------- #
# Lots de jetons : arene preallouee, memes offsets/graines que token_batch
# --------------------------------------------------------------------------- #
class FluxLots:
    """Genere les lots dans des tenseurs prealloues reutilises d'un pas a l'autre.

    Les offsets sont tires avec le meme generateur et la meme formule que
    ``pulse.tokenizer.token_batch`` : pour un (batch_size, seq_len, step, seed)
    les valeurs de x, y, yl sont identiques bit a bit.
    """

    def __init__(self, data, batch_size: int, seq_len: int):
        self.values = data.train_ids
        self.lens = data.train_lens
        self.n = int(self.values.numel())
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.x = torch.empty(self.batch_size, self.seq_len, dtype=torch.long)
        self.y = torch.empty(self.batch_size, self.seq_len, dtype=torch.long)
        self.yl = torch.empty(self.batch_size, self.seq_len, dtype=torch.long)
        self._idx = torch.empty(self.batch_size, self.seq_len, dtype=torch.long)
        self._base = torch.arange(self.seq_len, dtype=torch.long).unsqueeze(0)
        self._gen = torch.Generator(device="cpu")

    def lot(self, step: int, seed: int = 0):
        self._gen.manual_seed((int(seed) * 1_000_003 + int(step)) % (2**63 - 1))
        offsets = torch.randint(0, self.n - self.seq_len,
                               (self.batch_size,), generator=self._gen)
        idx = self._idx
        idx.copy_(self._base)
        idx.add_(offsets.unsqueeze(1))
        torch.index_select(self.values, 0, idx.reshape(-1), out=self.x.view(-1))
        idx.add_(1)
        torch.index_select(self.values, 0, idx.reshape(-1), out=self.y.view(-1))
        torch.index_select(self.lens, 0, idx.reshape(-1), out=self.yl.view(-1))
        return self.x, self.y, self.yl


# --------------------------------------------------------------------------- #
# Evaluation : fenetres et phrases preparees une fois, memes lots/reductions
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluer_val(model, data, seq_len: int = 128, max_windows: int | None = None,
                batch_size: int = 32, cache: dict | None = None, key: str = "val") -> dict:
    model.eval()
    if cache is not None and key in cache:
        xs, ys, yls = cache[key]
    else:
        ids, lens = data.val_ids, data.val_lens
        n_windows = ids.numel() // (seq_len + 1)
        count = n_windows if max_windows is None else min(int(max_windows), n_windows)
        starts = [int(i * n_windows / count) * (seq_len + 1) for i in range(count)]
        xs = torch.stack([ids[s:s + seq_len] for s in starts])
        ys = torch.stack([ids[s + 1:s + seq_len + 1] for s in starts])
        yls = torch.stack([lens[s + 1:s + seq_len + 1] for s in starts])
        if cache is not None:
            cache[key] = (xs, ys, yls)
    count = xs.shape[0]
    total_nll = 0.0
    total_tokens = 0
    total_chars = 0
    t0 = time.time()
    for i in range(0, count, batch_size):
        x = xs[i:i + batch_size]
        y = ys[i:i + batch_size]
        yl = yls[i:i + batch_size]
        logits = model(x)["logits"]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                              reduction="sum")
        total_nll += float(nll)
        total_tokens += int(y.numel())
        total_chars += int(yl.sum())
    return {
        "val_loss": total_nll / max(total_tokens, 1),
        "val_bpc": total_nll / (total_chars * LN2),
        "val_tokens": total_tokens,
        "val_chars": total_chars,
        "windows": count,
        "seconds": time.time() - t0,
    }


def _preparer_phrases(tok, rows):
    items = []
    for row in rows:
        ids, lens = tok.encode_with_lengths(row["text"])
        items.append((ids[:-1], ids[1:], lens[1:]))
    items.sort(key=lambda z: len(z[0]))
    return items


@torch.no_grad()
def evaluer_phrases(model, tok, rows, batch_size: int = 16,
                    task_labels: torch.Tensor | None = None,
                    items_cache: list | None = None) -> dict:
    model.eval()
    items = items_cache if items_cache is not None else _preparer_phrases(tok, rows)
    total_nll = total_chars = total_tokens = 0
    sel_hits = sel_total = 0
    target_deciles: list[int] = []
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
        logits = model(x)["logits"]
        logp = F.log_softmax(logits, dim=-1)
        nll_tok = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        real = yl > 0
        total_nll += float((nll_tok * real).sum())
        total_tokens += int(real.sum())
        total_chars += int(yl.sum())
        if task_labels is not None:
            pred = logits.argmax(dim=-1)
            yreal = y[real]
            preal = pred[real]
            hit = task_labels[preal] == task_labels[yreal]
            sel_hits += int(hit.sum())
            sel_total += int(yreal.numel())
            target_deciles.extend(task_labels[yreal].tolist())
    out = {
        "test_bpc": total_nll / (total_chars * LN2),
        "test_nll": total_nll, "test_chars": total_chars,
        "test_tokens": total_tokens, "test_phrases": len(rows),
    }
    if task_labels is not None:
        out["selection_decile_acc"] = sel_hits / max(sel_total, 1)
        if target_deciles:
            counts = [target_deciles.count(k) for k in range(10)]
            out["selection_decile_majority"] = max(counts) / len(target_deciles)
        out["selection_decile_tokens"] = sel_total
    return out


# --------------------------------------------------------------------------- #
# Checkpoints / hash / RSS
# --------------------------------------------------------------------------- #
def sauver_atomique(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def hash_etat(model_or_sd) -> str:
    sd = model_or_sd.state_dict() if hasattr(model_or_sd, "state_dict") else model_or_sd
    h = hashlib.sha256()
    for k in sorted(sd):
        v = sd[k]
        if isinstance(v, torch.Tensor):
            h.update(k.encode())
            h.update(str(tuple(v.shape)).encode())
            h.update(str(v.dtype).encode())
            h.update(v.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rss_gib() -> float:
    import psutil
    return psutil.Process().memory_info().rss / (1024 ** 3)


def peak_rss_bytes() -> int:
    """Pic RSS du processus (Windows PeakWorkingSetSize, Linux VmHWM).

    Sous Windows, ``peak_wset`` est fiable. Sous Linux, psutil n'expose pas
    ``peak_wset`` : on lit ``VmHWM`` dans ``/proc/self/status``. Repli sur le
    RSS courant si la lecture echoue. Le chemin Linux n'est pas executable sur
    cette machine Windows ; il est teste sur un faux contenu ``status``.
    """
    try:
        import psutil
        proc = psutil.Process()
        mi = proc.memory_info()
        pk = int(getattr(mi, "peak_wset", 0) or 0)
        if pk:
            return pk
        if os.name != "nt":
            try:
                with open("/proc/self/status", "r", encoding="ascii", errors="replace") as f:
                    for line in f:
                        if line.startswith("VmHWM:"):
                            parts = line.split()
                            if len(parts) >= 2:
                                return int(parts[1]) * 1024
            except OSError:
                pass
        return int(mi.rss)
    except Exception:
        return 0


class PicRSS:
    """Suit le pic RSS du processus et applique la garde 5,80 Gio."""

    def __init__(self, label: str = "pulse", limit_gib: float = 5.80,
                 interval: float = 0.05):
        import threading
        self.label = label
        self.limit = float(limit_gib)
        self.interval = float(interval)
        self.peak = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        import psutil
        proc = psutil.Process()
        while not self._stop.is_set():
            rss = proc.memory_info().rss / (1024 ** 3)
            if rss > self.peak:
                self.peak = rss
            if rss > self.limit:
                print(f"[GARDE MEMOIRE] {self.label}: RSS {rss:.3f} GiB > {self.limit:.2f}",
                      file=sys.stderr, flush=True)
                os._exit(42)
            self._stop.wait(self.interval)

    def start(self):
        self._thread.start()
        return self

    def stop(self) -> float:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.peak = max(self.peak, rss_gib(), peak_rss_bytes() / (1024 ** 3))
        return self.peak

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


def hash_structure(obj) -> str:
    """Hash reproductible d'une structure imbriquee (etat d'optimiseur, gradients...)."""
    h = hashlib.sha256()

    def rec(o, path: str) -> None:
        if torch.is_tensor(o):
            h.update(path.encode())
            h.update(str(tuple(o.shape)).encode())
            h.update(str(o.dtype).encode())
            h.update(o.detach().contiguous().numpy().tobytes())
        elif isinstance(o, dict):
            for k in sorted(o, key=str):
                rec(o[k], path + "/" + str(k))
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                rec(v, path + f"/{i}")
        else:
            h.update(path.encode())
            h.update(repr(o).encode())

    rec(obj, "")
    return h.hexdigest()
