"""Corpus en shards memmap : echantillonnage deterministe et lecture sans RAM.

Le tirage des lots reprend exactement la formule de token_batch :
generator.manual_seed(seed * 1_000_003 + step), offsets = randint(0, n - seq_len, (batch_size,)).
Pour corpus2, les jetons et longueurs sont identiques a e10_tok.pt (verifie etape 2).
"""
from __future__ import annotations

import bisect
from pathlib import Path

import numpy as np
import torch


class ShardedCorpus:
    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.manifest = __import__("json").loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.splits: dict[str, list[dict]] = {"train": [], "val": []}
        for rec in self.manifest["shards"]:
            split = rec["split"]
            d = self.root / rec["chemin_relatif"]
            n = int(rec["n_tokens"])
            toks = np.memmap(d / "tokens.u32", dtype="<u4", mode="r", shape=(n,))
            lens = np.memmap(d / "lens.u16", dtype="<u2", mode="r", shape=(n,))
            self.splits[split].append({"index": int(rec["index"]), "offset": 0,
                                       "n_tokens": n, "tokens": toks, "lens": lens,
                                       "rec": rec})
        for split in ("train", "val"):
            self.splits[split].sort(key=lambda r: r["index"])
            off = 0
            for r in self.splits[split]:
                r["offset"] = off
                off += r["n_tokens"]
        self._starts = {s: [r["offset"] for r in self.splits[s]] for s in ("train", "val")}
        self.counts = {s: sum(r["n_tokens"] for r in self.splits[s]) for s in ("train", "val")}
        self.chars = {s: sum(int(r["rec"]["n_chars"]) for r in self.splits[s]) for s in ("train", "val")}

    def _gather(self, split: str, start: int, length: int) -> tuple[np.ndarray, np.ndarray]:
        toks = np.empty(length, dtype=np.int64)
        lens = np.empty(length, dtype=np.int64)
        pos = 0
        rs_list = self.splits[split]
        starts = self._starts[split]
        if not rs_list:
            raise IndexError(f"split vide : {split}")
        # Recherche dichotomique du shard contenant le debut (au lieu de
        # parcourir les 91 shards a chaque fenetre) ; memes donnees, memes bits.
        i = bisect.bisect_right(starts, start) - 1
        if i < 0:
            i = 0
        for r in rs_list[i:]:
            rs, re = r["offset"], r["offset"] + r["n_tokens"]
            if re <= start:
                continue
            if rs >= start + length:
                break
            lo = max(start, rs)
            hi = min(start + length, re)
            a = lo - rs
            b = hi - rs
            n = hi - lo
            toks[pos:pos + n] = r["tokens"][a:b]
            lens[pos:pos + n] = r["lens"][a:b]
            pos += n
            if pos == length:
                break
        if pos != length:
            raise IndexError(f"lecture hors corpus : {start}+{length} > {self.counts[split]}")
        return toks, lens

    def batch(self, step: int, seed: int, batch_size: int = 8, seq_len: int = 128):
        values = self.splits["train"]
        n = self.counts["train"]
        generator = torch.Generator(device="cpu").manual_seed(
            (int(seed) * 1_000_003 + int(step)) % (2 ** 63 - 1))
        offsets = torch.randint(0, n - seq_len, (batch_size,), generator=generator).tolist()
        xs, ys, yls = [], [], []
        for o in offsets:
            toks, lens = self._gather("train", int(o), seq_len + 1)
            xs.append(toks[:-1])
            ys.append(toks[1:])
            yls.append(lens[1:])
        return (torch.tensor(np.stack(xs), dtype=torch.long),
                torch.tensor(np.stack(ys), dtype=torch.long),
                torch.tensor(np.stack(yls), dtype=torch.long))

    def val_windows(self, seq_len: int = 128, max_batches: int | None = None):
        n_windows = self.counts["val"] // (seq_len + 1)
        if n_windows < 1:
            raise ValueError("validation trop courte")
        count = n_windows if max_batches is None else min(int(max_batches), n_windows)
        starts = [int(i * n_windows / count) * (seq_len + 1) for i in range(count)]
        for s in starts:
            toks, lens = self._gather("val", s, seq_len + 1)
            yield (torch.tensor(toks[:-1], dtype=torch.long).unsqueeze(0),
                   torch.tensor(toks[1:], dtype=torch.long).unsqueeze(0),
                   torch.tensor(lens[1:], dtype=torch.long).unsqueeze(0))

    def sample_flat(self, split: str, start: int, length: int) -> tuple[np.ndarray, np.ndarray]:
        return self._gather(split, start, length)
