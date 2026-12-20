"""Mesures legeres pour la conception du systeme en deux phases.

Aucun entrainement long, aucun poids sauvegarde. Le script lit le socle
P.U.L.S.E. existant, le corpus deja tokenise et le corpus texte, puis ecrit
un JSON de mesures dans mesures/mesures_conception.json.

Usage (depuis la racine du workspace) :
  python systeme-deux-phases/agents/systeme-deux-phases/src/mesurer_conception.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve()
WORKSPACE = HERE.parents[4]
OUT = HERE.parents[1] / "mesures" / "mesures_conception.json"
VENDOR = WORKSPACE / "repo" / "agents" / "assemblage-v6" / "vendor" / "socle_e1"
TOKENIZED = WORKSPACE / "pulse-essaim-axone-couche" / "work" / "e10_tok.pt"
CORPUS2 = WORKSPACE / "socle" / "agents" / "socle-e1" / "data" / "corpus2"
ASSETS = WORKSPACE / "repo" / "agents" / "assemblage-v6" / "assets"
LOGIC_BANK = WORKSPACE / "sg-jepa-causal" / "agents" / "sg-jepa-causal" / "assets" / "banc_logique_mots.csv"

if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from pulse.langue import LangueConfig, build_model  # noqa: E402
from pulse.tokenizer import BPETokenizer, BPECharFallback, TokenizedCorpus, token_batch  # noqa: E402


def rss_mb() -> float:
    p = psutil.Process(os.getpid())
    mi = p.memory_info()
    peak = getattr(mi, "peak_wset", None)
    return round(max(mi.rss, peak or 0) / (1024 ** 2), 1)


def main() -> int:
    torch.set_num_threads(1)
    vm = psutil.virtual_memory()
    guard = min(vm.total - 3_000_000_000, vm.available - 1_500_000_000, 12_000_000_000)
    disk = psutil.disk_usage(str(WORKSPACE))
    out: dict = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "machine": {
            "ram_total_bytes": int(vm.total),
            "ram_available_bytes": int(vm.available),
            "guard_dynamic_bytes": int(guard),
            "disk_total_bytes": int(disk.total),
            "disk_free_bytes": int(disk.free),
            "cpu_logical": os.cpu_count(),
            "torch_version": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "python": sys.version.split()[0],
        },
    }

    cfg = LangueConfig(
        d_model=48, n_heads=2, n_subspaces=2, tie_output=True, adapter_hidden=4842,
        vocab_size=1024, tokenizer="bpe1024_oov", seq_len=128, batch_size=8,
        lr=3e-3, weight_decay=0.01, grad_clip=1.0, seed=0, max_steps=2800,
        max_seconds=1e9, eval_every=500, checkpoint_every=500, val_seq_len=128,
        val_batches=64,
    )
    model = build_model(cfg)
    named = dict(model.named_parameters())
    groups: dict[str, int] = {}
    for name, p in named.items():
        owner = name.split(".")[0]
        if name.startswith("ctm.readout"):
            owner = "head_et_ctm_readout_lies"
        groups[owner] = groups.get(owner, 0) + int(p.numel())
    out["modele"] = {
        "parametres": int(sum(p.numel() for p in model.parameters())),
        "tenseurs_de_parametres": len(named),
        "groupes": groups,
        "noms_tenseurs": sorted(named.keys()),
        "config": {
            "d_model": cfg.d_model, "n_heads": cfg.n_heads, "n_ticks": 1, "n_steps": 1,
            "adapter_hidden": cfg.adapter_hidden, "vocab_size": cfg.vocab_size,
            "seq_len": cfg.seq_len, "batch_size": cfg.batch_size,
            "tie_output": cfg.tie_output,
        },
        "nb_layers_explicite_dans_le_code": None,
    }

    meta = json.loads((CORPUS2 / "meta.json").read_text(encoding="utf-8"))
    data = TokenizedCorpus.load(TOKENIZED)
    train_tok = int(data.train_ids.numel())
    val_tok = int(data.val_ids.numel())
    out["corpus2"] = {
        "livres": len(meta.get("books", [])),
        "caracteres": int(meta["characters"]),
        "mots": int(meta["words"]),
        "train_caracteres": int(meta["train_characters"]),
        "val_caracteres": int(meta["val_characters"]),
        "train_jetons_bpe": train_tok,
        "val_jetons_bpe": val_tok,
        "jetons_par_caractere_train": round(train_tok / int(meta["train_characters"]), 6),
        "jetons_par_mot_train": round(train_tok / int(meta["train_words"]), 6),
        "octets_shard_uint32_uint16": int(6 * train_tok),
        "taille_e10_tok_octets": int(TOKENIZED.stat().st_size),
    }

    # Debit de tokenisation BPE sur un echantillon fixe de train.txt.
    sample_chars = 200_000
    text = (CORPUS2 / "train.txt").read_text(encoding="utf-8")[:sample_chars]
    bpe = BPETokenizer.load(ASSETS / "e10_bpe1024.json")
    tok = BPECharFallback.load(ASSETS / "e10_bpe1024_oov.json", bpe)
    t0 = time.time()
    ids, lens = tok.encode_with_lengths(text)
    dt_tok = time.time() - t0
    out["tokenisation"] = {
        "echantillon_caracteres": len(text),
        "jetons": len(ids),
        "secondes": round(dt_tok, 3),
        "caracteres_par_seconde": round(len(text) / dt_tok, 1),
        "jetons_par_seconde": round(len(ids) / dt_tok, 1),
    }

    # 2 pas d'echauffement + 3 pas chronometres, batch 8 x seq 128, AdamW.
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    model.train()

    def one_step(step: int) -> float:
        x, y, _ = token_batch(data, cfg.batch_size, cfg.seq_len, step, seed=cfg.seed)
        opt.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        return float(loss.detach())

    for s in (3601, 3602):
        one_step(s)
    times = []
    losses = []
    for s in (3603, 3604, 3605):
        t0 = time.time()
        losses.append(one_step(s))
        times.append(time.time() - t0)
    out["temps_pas"] = {
        "batch": cfg.batch_size, "seq_len": cfg.seq_len, "jetons_par_pas": cfg.batch_size * cfg.seq_len,
        "threads": 1, "echo_fahrenheit": "2 pas echauffement puis 3 pas chronometres",
        "secondes_par_pas": [round(t, 4) for t in times],
        "moyenne_secondes_par_pas": round(sum(times) / len(times), 4),
        "jetons_par_seconde": round(cfg.batch_size * cfg.seq_len * len(times) / sum(times), 1),
        "pertes": [round(v, 4) for v in losses],
        "pic_rss_mo": rss_mb(),
    }

    # Banc logique existant (comptage seul).
    if LOGIC_BANK.exists():
        rows = list(csv.DictReader(LOGIC_BANK.open(encoding="utf-8")))
        from collections import Counter
        out["banc_logique_mots"] = {
            "lignes": len(rows),
            "taches": dict(Counter(r.get("tache", "") for r in rows)),
            "gravites": dict(Counter(r.get("gravite", "") for r in rows)),
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
