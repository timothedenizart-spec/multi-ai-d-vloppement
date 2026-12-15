"""Processus étalon pulse-essaim (même forme et même profil mémoire que le réseau décrit).

Réseau : L couches x 4096 neurones = 4096*L neurones.
Chaque neurone porte 512 poids float32 + 1 biais float32 (2048+4 octets) :
350 couches -> 1 433 600 neurones -> 2,94 Go de poids.
Clé de reconnaissance : A7§1§12§ (graine déterministe des poids et du vecteur d'entrée).
Calcul par neurone : score de proximité = produit scalaire déterministe (somme en arbre
binaire de produits float64) + biais. Sélection : 25 % des neurones par couche (les scores
les plus proches de la clé, c.-à-d. les plus élevés). Signature compacte 24 bits (3 octets)
par neurone : 4,3 Mo pour 1 433 600 neurones. Pour le meilleur neurone de chaque couche,
les 50 plus proches voisins par distance de Hamming sur la signature 24 bits.

Aucune partie de ce fichier ne dépend de l'ordonnanceur : le calcul de référence et les
workers appellent exactement les mêmes fonctions make_block() / compute_task() /
aggregate_layer() / finalize_layers().
"""
import hashlib
import os
import struct

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import numpy as np

KEY = "A7§1§12§"
WIDTH = 4096
DIM = 512
BLOCK = 256  # neurones par tâche / par bloc de génération
N_SELECT = WIDTH // 4  # 25 % = 1024 neurones par couche
N_NEIGH = 50

# Table de popcount pour la distance de Hamming sur signatures 24 bits (3 octets).
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def derive_master_seed(key=KEY):
    h = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def key_vector(key=KEY, dim=DIM):
    """Vecteur d'entrée float64 déterministe, normalisé, dérivé de la clé."""
    master = derive_master_seed(key)
    ss = np.random.PCG64([master, 0x5EED, 999999])
    x = np.random.Generator(ss).standard_normal(dim).astype(np.float64)
    x /= np.linalg.norm(x)
    return x


def make_block(master_seed, layer, block_idx, count=BLOCK, dim=DIM):
    """Poids d'un bloc de `count` neurones d'une couche (déterministe)."""
    ss = np.random.PCG64([master_seed, int(layer), int(block_idx), 0xB10C])
    rng = np.random.Generator(ss)
    W = rng.standard_normal((count, dim), dtype=np.float32)
    bias = rng.standard_normal(count, dtype=np.float32)
    return W, bias


def dot_det(W32, x64):
    """Produit scalaire déterministe : produits en float64, somme en arbre binaire.

    Indépendant de la taille du lot : chaque ligne est réduite de la même façon.
    """
    p = W32.astype(np.float64) * x64[None, :]
    p = p.reshape(p.shape[0], x64.shape[0])
    while p.shape[1] > 1:
        p = p[:, 0::2] + p[:, 1::2]
    return p[:, 0].copy()


def signature24(W32):
    """Signature compacte 24 bits par neurone : signe des 24 premiers poids."""
    bits = W32[:, :24] > 0
    return np.packbits(bits, axis=1, bitorder="little")


def compute_task(W32, bias32, x64):
    """Fonction de calcul unique (référence et worker)."""
    scores = dot_det(W32, x64) + bias32.astype(np.float64)
    sigs = signature24(W32)
    return scores, sigs


def build_layer(master_seed, layer, width=WIDTH, dim=DIM, block=BLOCK):
    ws = []
    bs = []
    blocks_per_layer = (width + block - 1) // block
    for b in range(blocks_per_layer):
        start = b * block
        cnt = min(block, width - start)
        W, bias = make_block(master_seed, layer, b, cnt, dim)
        ws.append(W)
        bs.append(bias)
    return np.concatenate(ws, axis=0), np.concatenate(bs)


def aggregate_layer(scores, sigs, layer, width=WIDTH):
    """Réduction d'une couche entière, en ordre neurone fixe."""
    sc = np.ascontiguousarray(scores, dtype="<f8")
    sg = np.ascontiguousarray(sigs, dtype=np.uint8)
    h = hashlib.sha256()
    h.update(sc.tobytes())
    h.update(sg.tobytes())
    scores_digest = h.hexdigest()

    ids = np.arange(width)
    order = np.lexsort((ids, -sc))
    sel = np.sort(order[: width // 4])
    sel_sum = float(np.sum(sc[sel]))
    best = int(order[0])

    diff = np.bitwise_xor(sg, sg[best][None, :])
    dist = POPCOUNT[diff].sum(axis=1, dtype=np.int64)
    dist[best] = 1 << 30
    norder = np.lexsort((ids, dist))
    neighbors = norder[:N_NEIGH]
    return {
        "layer": layer,
        "scores_digest": scores_digest,
        "sel_sum": sel_sum,
        "best": best,
        "neighbors": neighbors.tolist(),
    }


def finalize_layers(records):
    """Empreinte finale à partir des enregistrements de couches (ordre couche fixe)."""
    h_scores = hashlib.sha256()
    h_summary = hashlib.sha256()
    tot = 0.0
    for rec in records:
        h_scores.update(bytes.fromhex(rec["scores_digest"]))
        h_summary.update(struct.pack("<i", rec["layer"]))
        h_summary.update(rec["scores_digest"].encode())
        h_summary.update(struct.pack("<d", rec["sel_sum"]))
        h_summary.update(struct.pack("<i", rec["best"]))
        h_summary.update(np.asarray(rec["neighbors"], dtype="<i4").tobytes())
        tot += rec["sel_sum"]
    h_summary.update(struct.pack("<d", tot))
    return {
        "layers": len(records),
        "scores_digest": h_scores.hexdigest(),
        "summary_digest": h_summary.hexdigest(),
        "total_sel_sum": tot,
    }


def run_reference(layers, width=WIDTH, dim=DIM, key=KEY, keep_records=True):
    """Exécution de référence en mémoire (toutes les couches, une par une)."""
    master = derive_master_seed(key)
    x = key_vector(key, dim)
    records = []
    for layer in range(layers):
        W, bias = build_layer(master, layer, width, dim)
        scores, sigs = compute_task(W, bias, x)
        records.append(aggregate_layer(scores, sigs, layer, width))
    res = finalize_layers(records)
    if keep_records:
        res["records"] = records
    return res


def finalize_from_result_files(done_rows, dim=DIM, width=WIDTH, layers=None):
    """Relit les fichiers de résultats (ordre seq fixe) et produit le résultat final."""
    records = []
    by_layer = {}
    for tid, seq, layer, block, count, rpath in done_rows:
        with open(rpath, "rb") as f:
            raw = f.read()
        sc_bytes = count * 8
        scores = np.frombuffer(raw[:sc_bytes], dtype="<f8")
        sigs = np.frombuffer(raw[sc_bytes:], dtype=np.uint8).reshape(count, 3)
        by_layer.setdefault(layer, []).append((block, scores, sigs))
    layer_ids = sorted(by_layer.keys())
    for layer in layer_ids:
        parts = sorted(by_layer[layer], key=lambda t: t[0])
        scores = np.concatenate([p[1] for p in parts])
        sigs = np.concatenate([p[2] for p in parts], axis=0)
        records.append(aggregate_layer(scores, sigs, layer, width))
    res = finalize_layers(records)
    res["records"] = records
    return res
