# P.U.L.S.E. — dépôt expérimental

Ce dépôt contient le code, les expériences, les tests et les résultats mesurés du projet P.U.L.S.E. : un modèle de langage toy CPU (CTM/TRM/DeltaNet/BLT) et les pièces E1 à E24.

Le socle de référence a **605 538 paramètres** (d48, BPE 1024, corpus2). Les checkpoints binaires ne sont pas versionnés ; ils se reconstruisent avec les commandes ci-dessous.

## Cloner depuis la machine

Le dépôt commun est `https://github.com/timothedenizart-spec/multi-ai-d-vloppement` (branche `freebuff/socle-e1`, dossier `agents/socle-e1/`).

```bash
git clone --branch freebuff/socle-e1 https://github.com/timothedenizart-spec/multi-ai-d-vloppement.git multi-ai
cd multi-ai/agents/socle-e1
```

Si Git refuse avec `dubious ownership`, utiliser une configuration temporaire sans toucher au dépôt :

```bash
printf '[safe]\n\tdirectory = *\n' > /tmp/pulse_gitconfig
GIT_CONFIG_GLOBAL=/tmp/pulse_gitconfig git clone \
  --branch freebuff/socle-e1 https://github.com/timothedenizart-spec/multi-ai-d-vloppement.git multi-ai
cd multi-ai/agents/socle-e1
```

## Installation

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Vérifier

```bash
PYTHONPATH=. TORCH_NUM_THREADS=1 .venv/bin/python -m pytest tests -q
```

Le dépôt contient **218 tests**. Le test E15 charge un petit checkpoint de fixture, `results/e13_runs/s0/current_120.pt` (548 Kio), volontairement versionné.

## Reconstruire le corpus

Les livres bruts sont dans `data/corpus2/raw/` et ne sont pas versionnés. La liste reproductible est `data/corpus2/sources.csv` : chaque ligne donne le titre, l’auteur et l’URL Project Gutenberg.

1. Télécharger chaque `url` de `data/corpus2/sources.csv` dans `data/corpus2/raw/<filename>`.
2. Reconstruire :

```bash
PYTHONPATH=. .venv/bin/python -m pulse.corpus \
  --root data/corpus2 --manifest data/corpus2/sources.csv --rebuild
```

Les fichiers `train.txt`, `val.txt`, `corpus.txt`, `meta.json` et les manifestes sont versionnés ; les `.pt` de tokenizer et le corpus brut ne le sont pas.

## Artefacts binaires ignorés et leur reconstruction

| fichier ignoré | producteur |
|---|---|
| `data/corpus2/tok_bpe.pt`, `tok_word.pt`, `tok_byte.pt` | `experiments/e8_tokens.py` |
| `data/corpus2/tok_bpe_oov.pt` | `experiments/e9_langue.py` |
| `data/corpus2/e10_tok.pt` | `experiments/e10_data.py` |
| `data/corpus2/e20_long_tok.pt`, `e20_long_train.txt` | `experiments/e20_data.py` |
| `data/corpus2/e23_boundaries.pt` | `experiments/e23_data.py` |
| `results/**/checkpoint*.pt` | le script `e*_train.py` du run, avec les arguments de son `summary.json` |
| `data/**/raw/*.txt` | URLs Project Gutenberg de `data/corpus2/sources.csv` |

Les deux fixtures `data/chat/copy.pt` et `data/chat/compose.pt` sont volontairement versionnées pour les tests du chat.

## Reconstruire les token arrays

```bash
PYTHONPATH=. .venv/bin/python experiments/e10_data.py
```

Cela écrit `data/corpus2/e10_bpe1024.json`, `e10_bpe1024_oov.json` et `e10_tok.pt`. Les autres tokenizers `.pt` se reconstruisent avec les producteurs listés dans le tableau des artefacts ci-dessus.

## Reconstruire le socle 605 538 paramètres

```bash
PYTHONPATH=. TORCH_NUM_THREADS=1 .venv/bin/python experiments/e17_train.py \
  --objective next --seed 0 --steps 2800 --minutes 15 --d-model 48 \
  --adapter-hidden 4842 --seq-len 128 --threads 1 --run e17_next2800_d48_s0
```

Le checkpoint est écrit dans `results/e17_runs/e17_next2800_d48_s0/checkpoint.pt`. Il est exclu de Git ; le résumé JSON et les CSV restent versionnés.

## Résultats

Les CSV, JSON, logs et notes sont versionnés dans `results/` et `docs/`. Les checkpoints `*.pt` sont exclus, sauf la fixture E15 et les deux petits checkpoints de test du chat (`data/chat/copy.pt`, `data/chat/compose.pt`). Le code `chat/` est versionné ; l’état interne `.orch/` est exclu.
