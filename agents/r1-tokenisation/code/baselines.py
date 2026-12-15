"""Baselines de controle sur la validation (100 k caracteres, livre tenu a part).

bpc = log-perte en bits / nombre de CARACTERES (pas d'octets).
"""
import csv
import math
import os

import numpy as np

import tokexp as T

HERE = T.HERE
vt = T.valid_text()
v = np.frombuffer(vt.encode(), dtype=np.uint8).astype(np.int64)
n_char = len(vt)
bpc = lambda bits: bits / n_char  # bits deja en bits

tr = np.frombuffer(T.raw_train_text(1_000_000).encode(), dtype=np.uint8).astype(np.int64)
rows = []
rows.append(("octet uniforme", 8.0 * len(v) / n_char))

cnt = np.bincount(tr, minlength=256) + 1.0
p = cnt / cnt.sum()
rows.append(("unigramme octet", -np.log2(p[v[1:]]).sum() * len(v) / (len(v) - 1) / n_char))

# trigramme d'octets, add-0.1
key = (tr[:-2].astype(np.int64) << 16) | (tr[1:-1].astype(np.int64) << 8) | tr[2:]
uk, uc = np.unique(key, return_counts=True)
key2 = (tr[:-1].astype(np.int64) << 8) | tr[1:]
uk2, uc2 = np.unique(key2, return_counts=True)
c3 = dict(zip(uk.tolist(), uc.tolist()))
c2 = dict(zip(uk2.tolist(), uc2.tolist()))
tot = 0.0
for i in range(len(v) - 2):
    k3 = (int(v[i]) << 16) | (int(v[i + 1]) << 8) | int(v[i + 2])
    k2 = (int(v[i]) << 8) | int(v[i + 1])
    tot += -math.log2((c3.get(k3, 0) + 0.1) / (c2.get(k2, 0) + 0.1 * 256))
rows.append(("trigramme octet", tot / n_char))
rows.append(("_contexte", "bytes/char=%.4f n_char=%d" % (len(v) / n_char, n_char)))

with open(os.path.join(HERE, "dedup", "baselines.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["modele", "bpc"])
    w.writerows(rows)
for r in rows:
    print(r)
