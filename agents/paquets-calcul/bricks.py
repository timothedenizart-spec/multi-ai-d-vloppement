"""Briques de pulse-essaim: une implémentation directe et une par paquets.

Toutes les briques utilisent exactement la même fonction de calcul par unité
dans les deux modes. Le mode « paquets » ajoute seulement le moteur.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import kernels

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

VOCAB_SIZE = 1024
BASE_BYTES = 256
N_MERGES = VOCAB_SIZE - BASE_BYTES
KEY_TEXT = "A7§1§12§"
KEY_BYTES = KEY_TEXT.encode("utf-8")
RECOGNITION_INDEX = (7 << 17) | (1 << 14) | 12  # 933 900
RECORD_BYTES = 99
NEURON_DIM = 512
LAYERS = 350
NEURONS_PER_LAYER = 4096
NEURONS_1X = LAYERS * NEURONS_PER_LAYER  # 1 433 600
PROX_TOPK = NEURONS_PER_LAYER // 4        # 25 %
NEIGHBORS_K = 50
SPECIALISTS_1X = 1_000_000
SOCLE_PARAMS_1X = 605_538
NORM_VECTORS_1X = NEURONS_PER_LAYER
NORM_PARAMS = 2 * NEURON_DIM  # gamma + beta = 1024
GEN_PROMPTS_1X = 32
GEN_STEPS = 24

TOKEN_RE = re.compile(r"\S+|\s+")

SENTENCES = [
    "Le pulse-essaim relie mille spécialistes compacts à un socle de traitement du langage.",
    "Chaque neurone décrit une parcelle de sens, et le réseau apprend à reconnaître les motifs utiles.",
    "La normalisation stabilise les valeurs avant le calcul des couches profondes.",
    "Une sélection par proximité garde le quart des candidats les plus proches du motif.",
    "Le réseau des cinquante voisins tisse un graphe local autour de chaque représentant.",
    "La clé de reconnaissance A7§1§12§ identifie un spécialiste précis sans ambiguïté.",
    "Les paquets de calcul permettent de dépasser la mémoire disponible sans perdre le résultat.",
    "Le moteur mesure la mémoire libre, le pic résident et l'occupation du processeur.",
    "Un paquet trop grand serait dangereux ; le gouverneur réduit la taille avant la saturation.",
    "Les résultats intermédiaires sont écrits sur le disque, puis réassemblés dans l'ordre.",
    "Le reste du travail attend dans une file persistante : rien n'est perdu si la mémoire manque.",
    "Un spécialiste compact tient en quatre-vingt-dix-neuf octets, poids, échelles et signature compris.",
    "Pour huit fois plus de neurones, seule la durée augmente ; le pic mémoire reste borné.",
    "La génération de texte suit les transitions apprises sur le corpus français.",
    "La mise à jour des poids applique une descente de gradient régularisée, paramètre par paramètre.",
    "Tester l'invariance exige le même résultat au bit près entre exécution directe et par paquets.",
    "Le disque conserve les unités en attente et les parties déjà calculées, dans des fichiers séparés.",
    "Une marge de sécurité de quatre-vingts pour cent du plafond mesuré protège contre les pics imprévus.",
    "Quand le processeur approche la saturation, le gouverneur espace les paquets suivants.",
    "Quand la mémoire libre baisse, le gouverneur diminue le nombre d'unités par paquet.",
    "Les petites briques passent aussi par le moteur, même si un seul paquet suffit à l'échelle un.",
    "Les grandes briques découpent le réseau en tranches, sans modifier les formules ni les poids.",
    "Un découpage BPE par pièces de texte donne exactement les mêmes identifiants que le découpage complet.",
    "La clé refuse une mauvaise terminaison : A7§1§13§ ne reconnaît aucun spécialiste.",
    "Le fichier de file d'attente est une base SQLite : les unités restantes y sont réellement stockées.",
    "Les noyaux de calcul matérialisent les descripteurs de neurones pour mesurer la mémoire réelle.",
    "Le débit est exprimé en unités par seconde, avec l'unité propre à chaque brique.",
    "Une exécution honnête publie ses chiffres mesurés, ses limites et ce qu'il reste à affiner.",
    "Le corpus répète des phrases variées pour entraîner les fusions de caractères et les transitions.",
    "Chaque essai ouvre un processus neuf afin que le pic RSS corresponde à la seule expérience.",
    "Le moteur écrit chaque partie de résultat de façon atomique : fichier temporaire puis renommage.",
    "Une panne de mémoire déclenche un paquet plus petit et un nouvel essai, sans supprimer la file.",
]

PROMPTS = [
    "Le pulse-essaim",
    "Chaque neurone",
    "La normalisation",
    "Une sélection par proximité",
    "Le réseau des cinquante voisins",
    "La clé de reconnaissance",
    "Les paquets de calcul",
    "Le moteur mesure",
]


def build_corpus() -> str:
    parts: list[str] = []
    for round_no in range(4):
        for i, s in enumerate(SENTENCES):
            if round_no == 0:
                parts.append(s)
            else:
                parts.append(f"{s} Variante {round_no}-{i} du protocole.")
    # Un paragraphe final pour la diversité des caractères et des accents.
    parts.append("Été, hiver, école, forêt, modèle, mémoire, clé, données, résultat, vérification.")
    return "\n".join(parts)


# ----------------------------- BPE -----------------------------
def _merge_pair(seq: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out: list[int] = []
    i = 0
    a, b = pair
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def train_bpe(corpus: str, n_merges: int = N_MERGES) -> list[tuple[int, int]]:
    words = Counter(TOKEN_RE.findall(corpus))
    seqs: list[list[int]] = [list(w.encode("utf-8")) for w in words]
    counts: list[int] = list(words.values())
    merges: list[tuple[int, int]] = []
    ranks: dict[tuple[int, int], int] = {}
    for m in range(n_merges):
        pair_counts: Counter[tuple[int, int]] = Counter()
        for seq, cnt in zip(seqs, counts):
            prev = seq[0] if seq else None
            for sym in seq[1:]:
                pair_counts[(prev, sym)] += cnt  # type: ignore[operator]
                prev = sym
        if not pair_counts:
            break
        # Départage déterministe: comptage max, puis plus petite paire.
        best_pair, best_count = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        new_id = BASE_BYTES + m
        ranks[best_pair] = new_id
        merges.append(best_pair)
        for i, seq in enumerate(seqs):
            if len(seq) >= 2:
                seqs[i] = _merge_pair(seq, best_pair, new_id)
    return merges


class BpeModel:
    def __init__(self, merges: list[tuple[int, int]], transitions: dict[int, list[list[int]]] | None = None) -> None:
        self.merges = merges
        self.ranks: dict[tuple[int, int], int] = {pair: BASE_BYTES + i for i, pair in enumerate(merges)}
        self.token_bytes: list[bytes] = [bytes([i]) for i in range(BASE_BYTES)]
        for a, b in merges:
            self.token_bytes.append(self.token_bytes[a] + self.token_bytes[b])
        self.transitions = transitions or {}
        self._piece_cache: dict[str, tuple[int, ...]] = {}

    def encode_piece(self, piece: str) -> list[int]:
        cached = self._piece_cache.get(piece)
        if cached is not None:
            return list(cached)
        ids = list(piece.encode("utf-8"))
        while len(ids) >= 2:
            best_rank = 1 << 60
            best_i = -1
            best_pair = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                r = self.ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_i = i
                    best_pair = pair
            if best_i < 0 or best_pair is None:
                break
            ids = _merge_pair(ids, best_pair, best_rank)
        tup = tuple(ids)
        self._piece_cache[piece] = tup
        return list(tup)

    def encode_text(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in TOKEN_RE.findall(text):
            out.extend(self.encode_piece(piece))
        return out

    def decode_tokens(self, ids: list[int]) -> bytes:
        return b"".join(self.token_bytes[i] for i in ids)

    def decode_text(self, ids: list[int]) -> str:
        return self.decode_tokens(ids).decode("utf-8", errors="replace")


def _bpc(token_ids: list[int], text_len: int) -> float:
    counts = Counter(token_ids)
    total = sum(counts.values())
    if total == 0 or text_len == 0:
        return 0.0
    bits = sum(-c * math.log2(c / total) for c in counts.values())
    return bits / text_len


def ensure_artifacts(force: bool = False) -> dict[str, Any]:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / "bpe_model.json"
    corpus = build_corpus()
    corpus_sha = hashlib.sha256(corpus.encode("utf-8")).hexdigest()
    if path.exists() and not force:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("corpus_sha256") == corpus_sha and len(data.get("merges", [])) == N_MERGES:
            return data
    merges = train_bpe(corpus, N_MERGES)
    if len(merges) != N_MERGES:
        raise RuntimeError(f"BPE: seulement {len(merges)} fusions obtenues, {N_MERGES} attendues")
    model = BpeModel(merges)
    pretokens = TOKEN_RE.findall(corpus)
    token_stream: list[int] = []
    piece_counts: Counter[tuple[int, ...]] = Counter()
    for piece in pretokens:
        ids = model.encode_piece(piece)
        piece_counts[tuple(ids)] += 1
        token_stream.extend(ids)
    # Transitions de bigrammes: 16 meilleures suites par jeton précédent.
    trans_counts: dict[int, Counter[int]] = {}
    prev = 32
    for tok in token_stream:
        trans_counts.setdefault(prev, Counter())[tok] += 1
        prev = tok
    transitions: dict[str, list[list[int]]] = {}
    for p, c in trans_counts.items():
        top = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:16]
        transitions[str(p)] = [[int(t), int(n)] for t, n in top]
    data = {
        "vocab_size": VOCAB_SIZE,
        "n_merges": len(merges),
        "merges": [[int(a), int(b)] for a, b in merges],
        "transitions": transitions,
        "corpus_sha256": corpus_sha,
        "corpus_chars": len(corpus),
        "corpus_pretokens": len(pretokens),
        "corpus_tokens": len(token_stream),
        "bpc_unigram": _bpc(token_stream, len(corpus)),
        "norm_params": NORM_PARAMS,
        "socle_params_update": SOCLE_PARAMS_1X,
        "network": {
            "layers": LAYERS,
            "neurons_per_layer": NEURONS_PER_LAYER,
            "neurons_1x": NEURONS_1X,
            "descriptor_bytes": NEURON_DIM * 4,
            "simulated_1x_bytes": NEURONS_1X * NEURON_DIM * 4,
        },
        "key": KEY_TEXT,
        "recognition_index": RECOGNITION_INDEX,
        "specialist_bytes": RECORD_BYTES,
    }
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return data


def load_bpe() -> tuple[BpeModel, dict[str, Any], str, list[str]]:
    data = ensure_artifacts()
    merges = [(int(a), int(b)) for a, b in data["merges"]]
    trans = {int(k): [(int(t), int(n)) for t, n in v] for k, v in data["transitions"].items()}
    model = BpeModel(merges, trans)
    corpus = build_corpus()
    pretokens = TOKEN_RE.findall(corpus)
    return model, data, corpus, pretokens


def bpe_encode_units(model: BpeModel, pieces: list[str]) -> bytes:
    out = bytearray()
    for piece in pieces:
        for tid in model.encode_piece(piece):
            out += struct.pack("<H", tid)
    return bytes(out)


def bpe_direct(model: BpeModel, pieces: list[str]) -> bytes:
    return bpe_encode_units(model, pieces)


# ----------------------------- Génération -----------------------------
def generate_one(model: BpeModel, prompt_id: int, steps: int = GEN_STEPS) -> bytes:
    prompt = PROMPTS[prompt_id % len(PROMPTS)]
    if prompt_id >= len(PROMPTS):
        prompt = prompt + f" numéro {prompt_id}"
    ids = model.encode_text(prompt)
    out: list[int] = []
    rng = (0x9E3779B97F4A7C15 * (prompt_id + 1)) & 0xFFFFFFFFFFFFFFFF
    trans = model.transitions
    for _ in range(steps):
        prev = ids[-1] if ids else 32
        cands = trans.get(prev)
        if not cands:
            cands = trans.get(32)
        if not cands:
            break
        total = sum(c for _t, c in cands)
        rng = (rng * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        r = (rng >> 33) % total
        acc = 0
        nxt = cands[0][0]
        for t, c in cands:
            acc += c
            if r < acc:
                nxt = t
                break
        if nxt == 10:
            break
        ids.append(nxt)
        out.append(nxt)
    return model.decode_tokens(out)


def generation_units(model: BpeModel, ids: list[int]) -> bytes:
    out = bytearray()
    for pid in ids:
        out += generate_one(model, pid) + b"\x00"
    return bytes(out)


# ----------------------------- Spécifications des briques -----------------------------
@dataclass
class BrickSpec:
    name: str
    label: str
    unit_name: str
    base_units: int
    bpu: int
    compute: Callable[[Any], bytes]
    make_units: Callable[[int], Any]
    direct_units: Any
    result_bytes_per_unit: float
    test_cap_bytes: int
    float_output: bool = False
    note: str = ""


def build_specs(workers_threads: int | None = None) -> dict[str, BrickSpec]:
    ensure_artifacts()
    model, data, corpus, pretokens = load_bpe()
    kernels.lib()
    specs: dict[str, BrickSpec] = {}

    # 1. Découpage BPE
    base_bpe = len(pretokens)
    specs["bpe"] = BrickSpec(
        name="bpe",
        label="Découpage BPE 1024",
        unit_name="pièces de texte",
        base_units=base_bpe,
        bpu=512,
        compute=lambda units: bpe_encode_units(model, list(units)),
        make_units=lambda scale: list(pretokens) * int(scale),
        direct_units=list(pretokens),
        result_bytes_per_unit=2.0,
        test_cap_bytes=max(200_000, int(base_bpe * 512 * 0.625)),
        note="Corpus français, 1024 jetons (256 octets + 768 fusions), file générique picklée sur disque.",
    )

    # 2. Normalisation
    specs["normalisation"] = BrickSpec(
        name="normalisation",
        label="Normalisation (1024 paramètres gamma/beta)",
        unit_name="vecteurs 512-d",
        base_units=NORM_VECTORS_1X,
        bpu=4200,
        compute=lambda r: kernels.norm(r.start, r.stop),
        make_units=lambda scale: range(0, NORM_VECTORS_1X * int(scale)),
        direct_units=range(0, NORM_VECTORS_1X),
        result_bytes_per_unit=NEURON_DIM * 4,
        test_cap_bytes=int(NORM_VECTORS_1X * 4200 * 0.625),
        float_output=True,
        note="Chaque vecteur est normalisé indépendamment (moyenne/variance, gamma, beta).",
    )

    # 3. Calcul des couches
    specs["layers"] = BrickSpec(
        name="layers",
        label="Calcul des couches (350 × 4096 neurones)",
        unit_name="neurones",
        base_units=NEURONS_1X,
        bpu=2080,
        compute=lambda r: kernels.layers(r.start, r.stop),
        make_units=lambda scale: range(0, NEURONS_1X * int(scale)),
        direct_units=range(0, NEURONS_1X),
        result_bytes_per_unit=4.0,
        test_cap_bytes=int(NEURONS_1X * 2080 * 0.625),
        float_output=True,
        note="Descripteur 512 float32 (2048 o) par neurone, poids 512 float32, ReLU.",
    )

    # 4. Sélection proximité 25 %
    specs["proximite"] = BrickSpec(
        name="proximite",
        label="Sélection proximité 25 % (top 1024 / 4096)",
        unit_name="requêtes (couches)",
        base_units=LAYERS,
        bpu=NEURONS_PER_LAYER * 2080 + 8192,
        compute=lambda r: kernels.select(r.start, len(r), NEURONS_PER_LAYER, PROX_TOPK, 0),
        make_units=lambda scale: range(0, LAYERS * int(scale)),
        direct_units=range(0, LAYERS),
        result_bytes_per_unit=PROX_TOPK * 4,
        test_cap_bytes=int(LAYERS * (NEURONS_PER_LAYER * 2080 + 8192) * 0.625),
        note="Score = produit scalaire ; égalité départagée par le plus petit indice.",
    )

    # 5. Réseau 50 voisins
    specs["voisins50"] = BrickSpec(
        name="voisins50",
        label="Réseau 50 voisins (distance L2)",
        unit_name="requêtes (graphes locaux)",
        base_units=LAYERS,
        bpu=NEURONS_PER_LAYER * 2080 + 8192,
        compute=lambda r: kernels.select(r.start, len(r), NEURONS_PER_LAYER, NEIGHBORS_K, 1),
        make_units=lambda scale: range(0, LAYERS * int(scale)),
        direct_units=range(0, LAYERS),
        result_bytes_per_unit=NEIGHBORS_K * 4,
        test_cap_bytes=int(LAYERS * (NEURONS_PER_LAYER * 2080 + 8192) * 0.625),
        note="Score = distance euclidienne au carré, les 50 plus proches en tête.",
    )

    # 6. Clé de reconnaissance
    specs["cle"] = BrickSpec(
        name="cle",
        label="Clé de reconnaissance A7§1§12§",
        unit_name="enregistrements testés",
        base_units=SPECIALISTS_1X,
        bpu=16,
        compute=lambda r: kernels.key(r.start, r.stop, KEY_BYTES),
        make_units=lambda scale: range(0, SPECIALISTS_1X * int(scale)),
        direct_units=range(0, SPECIALISTS_1X),
        result_bytes_per_unit=1.0,
        test_cap_bytes=int(SPECIALISTS_1X * 16 * 0.625),
        note="Un seul enregistrement correspond (indice 933 900) ; une clé fausse donne zéro.",
    )

    # 7. Spécialistes compacts 99 octets
    specs["specialistes"] = BrickSpec(
        name="specialistes",
        label="Spécialistes compacts 99 octets (1 M = 99 Mo)",
        unit_name="spécialistes",
        base_units=SPECIALISTS_1X,
        bpu=2300,
        compute=lambda r: kernels.specialists(r.start, r.stop),
        make_units=lambda scale: range(0, SPECIALISTS_1X * int(scale)),
        direct_units=range(0, SPECIALISTS_1X),
        result_bytes_per_unit=float(RECORD_BYTES),
        test_cap_bytes=int(SPECIALISTS_1X * 2300 * 0.625),
        note="Descripteur 512-d lu, puis compacté en 99 octets (en-tête, 8 poids, 4 échelles, signature 16 o, étiquette 29 o).",
    )

    # 8. Génération de texte
    specs["generation"] = BrickSpec(
        name="generation",
        label="Génération de texte (bigrammes, 24 jetons)",
        unit_name="prompts",
        base_units=GEN_PROMPTS_1X,
        bpu=4096,
        compute=lambda ids: generation_units(model, list(ids)),
        make_units=lambda scale: list(range(0, GEN_PROMPTS_1X * int(scale))),
        direct_units=list(range(0, GEN_PROMPTS_1X)),
        result_bytes_per_unit=250.0,
        test_cap_bytes=max(100_000, int(GEN_PROMPTS_1X * 4096 * 0.625)),
        note="Chaque prompt est généré indépendamment (échantillonnage déterministe, 24 pas).",
    )

    # 9. Mise à jour des poids
    specs["maj_poids"] = BrickSpec(
        name="maj_poids",
        label="Mise à jour des poids (605 538 paramètres)",
        unit_name="paramètres",
        base_units=SOCLE_PARAMS_1X,
        bpu=8,
        compute=lambda r: kernels.update(r.start, r.stop, 0.01, 1e-4),
        make_units=lambda scale: range(0, SOCLE_PARAMS_1X * int(scale)),
        direct_units=range(0, SOCLE_PARAMS_1X),
        result_bytes_per_unit=4.0,
        test_cap_bytes=int(SOCLE_PARAMS_1X * 8 * 0.625),
        float_output=True,
        note="SGD régularisée: w' = w - lr * ((w - cible) + wd * w), lr=0,01, wd=1e-4.",
    )
    return specs


BRICK_ORDER = ["bpe", "normalisation", "layers", "proximite", "voisins50", "cle", "specialistes", "generation", "maj_poids"]


def run_direct(spec: BrickSpec) -> bytes:
    return spec.compute(spec.direct_units)
