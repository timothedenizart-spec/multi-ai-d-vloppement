"""Clé de reconnaissance : base symbole + chiffre de tâche, révision, session.

Format validé : ``A7§1§12§`` = base A7, 1re modification, session de 12 neurones.
Les 260 bases (A0..Z9) sont réutilisées avec une révision croissante, ce qui
donne une clé unique pour chaque neurone, sans collision.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

KEY_RE = re.compile(r"^[A-Z][0-9]§[0-9]+§[0-9]+§$")
N_BASES = 260


def key_parts(index: int) -> tuple[str, int, int]:
    base_idx = index % N_BASES
    symbol = chr(ord("A") + base_idx // 10)
    task = base_idx % 10
    revision = index // N_BASES + 1
    session = index % 4096 + 1
    return f"{symbol}{task}", revision, session


def make_key(index: int) -> str:
    base, revision, session = key_parts(index)
    return f"{base}§{revision}§{session}§"


def check_collisions(n: int) -> dict:
    seen = set()
    collisions = 0
    bad_format = 0
    for i in range(n):
        k = make_key(i)
        if k in seen:
            collisions += 1
        else:
            seen.add(k)
        if i < 1000 and not KEY_RE.match(k):
            bad_format += 1
    return {
        "neurons": n,
        "unique_keys": len(seen),
        "collisions": collisions,
        "bad_format_first_1000": bad_format,
        "example_index_7": make_key(7),
        "example_index_0": make_key(0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_433_600)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    res = check_collisions(args.n)
    text = json.dumps(res, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
