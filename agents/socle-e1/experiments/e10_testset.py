"""Build and freeze the E10 held-out test set.

The 40 sentences below were written for E10.  They are checked against the
E10 training text by exact word 5-gram overlap, not by eye.  The SHA-256 of the
CSV is written next to it; ``tests/test_e10.py`` fails if the file changes.
Run this once before any E10 training.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from pulse.corpus import load_corpus, tokenize_words

ROOT = Path("data/corpus2")
OUT = ROOT / "e10_test_phrases.csv"
SHA = ROOT / "e10_test_phrases.sha256"

SENTENCES = [
    "la petite fille pose un livre sur la table.",
    "mon voisin cultive des tomates derriere sa maison.",
    "le train vert arrive avec un peu de retard.",
    "nous cherchons une cle sous le banc du jardin.",
    "elle ecrit une lettre a sa cousine de lyon.",
    "le chien noir dort au pied du vieux mur.",
    "ce matin le boulanger a prepare du pain chaud.",
    "les enfants courent autour de la vieille ecole.",
    "un homme porte une caisse jusqu au grenier.",
    "la pluie tombe doucement sur les toits gris.",
    "il faut fermer la porte avant de partir.",
    "ma soeur range ses chaussures dans le placard.",
    "le facteur passe devant la maison chaque matin.",
    "nous avons vu un oiseau sur la branche.",
    "le vieux chat cherche un coin chaud.",
    "elle prepare une soupe avec des legumes du jardin.",
    "les voyageurs attendent le bateau sur le quai.",
    "un enfant dessine une maison au crayon rouge.",
    "le vent pousse les feuilles vers la riviere.",
    "mon oncle repare une chaise dans son atelier.",
    "la lune brille au dessus des champs.",
    "ils prennent le chemin qui longe le bois.",
    "le marchand vend des pommes et des poires.",
    "je range mes livres sur l etagere du haut.",
    "la voisine arrose les fleurs avant le repas.",
    "un chat gris dort sur le fauteuil.",
    "nous entendons une cloche au loin.",
    "le cuisinier coupe des carottes dans la cuisine.",
    "elle ouvre la fenetre pour laisser entrer l air.",
    "les eleves lisent un texte court en classe.",
    "le berger marche avec son chien dans la plaine.",
    "un bateau blanc quitte le port ce soir.",
    "la serveuse apporte deux tasses sur le plateau.",
    "il pleut sans arret depuis hier soir.",
    "mon pere plante un arbre pres du mur.",
    "les oiseaux chantent dans le jardin calme.",
    "elle prend un parapluie avant de sortir.",
    "le garcon remplit un seau avec de l eau.",
    "nous regardons les nuages depuis la fenetre.",
    "la vieille dame tricote pres de la cheminee.",
]


def main() -> int:
    if OUT.exists() and SHA.exists():
        current = hashlib.sha256(OUT.read_bytes()).hexdigest()
        frozen = SHA.read_text(encoding="utf-8").split()[0]
        if current != frozen:
            raise SystemExit("test set already changed; refusing to rewrite a frozen artifact")
        print(f"already frozen: {OUT} | sha256 {current}")
        return 0
    corpus = load_corpus(ROOT)
    train_words = tokenize_words(corpus.train)
    train_5 = set(zip(train_words, train_words[1:], train_words[2:],
                      train_words[3:], train_words[4:]))
    rows = []
    overlaps = []
    for i, text in enumerate(SENTENCES, 1):
        words = tokenize_words(text)
        grams = list(zip(words, words[1:], words[2:], words[3:], words[4:]))
        hit = next((g for g in grams if g in train_5), None)
        if hit:
            overlaps.append((i, " ".join(hit)))
        if text in corpus.train:
            overlaps.append((i, "whole sentence"))
        rows.append({"id": i, "text": text, "words": len(words),
                     "chars": len(text), "held_out": "written for E10; 5-gram clean"})
    if overlaps:
        for row in overlaps:
            print("overlap", row)
        raise SystemExit(f"{len(overlaps)} overlap(s); edit before freezing")
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    SHA.write_text(f"{digest}  e10_test_phrases.csv\n", encoding="utf-8")
    print(f"froze {len(rows)} sentences | {sum(r['chars'] for r in rows)} chars | "
          f"{len(train_5)} train 5-grams | sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
