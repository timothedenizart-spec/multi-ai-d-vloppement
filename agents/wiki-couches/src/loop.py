"""Couche 5 : boucle complete question -> ignorance -> Wikipedia -> 5 pages x 200 passes -> reponse.

Chaque cycle est journalise (JSONL) et reprenable : un cycle porte un run_id ;
si le journal existe, on reprend a la premiere page non terminee, avec l'etat
sauvegarde de la derniere page finie.
"""
from __future__ import annotations

import datetime
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (WORK, evaluate_val_batched, ensure_dirs, forward_logits, load_bench_rows,
                    load_json, load_tokenizer, load_val_corpus, normaliser_texte, retention_report, save_json)
from ignorance import IgnoranceGate, confidence_features
from train_page import evaluate_passages, passages_from_ids, restore_state, save_state, train_on_passages
from wiki_api import WikipediaClient, build_query, rank_and_select, tokenize_words

DEFAULT_CFG = {
    "pages_target": 5,
    "epochs_per_page": 200,
    "lr": 1e-5,
    "seq_len": 128,
    "search_limit": 5,
    "lang": "fr",
    "det_reruns": 1,
    "max_new_tokens": 32,
}


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


@torch.no_grad()
def greedy_generate(model, tok, question: str, max_new_tokens: int = 32) -> dict:
    """Generation gloutonne a partir de la question. Retourne texte + confiance."""
    model.eval()
    ids, _ = tok.encode_with_lengths(normaliser_texte(question))
    ids = list(ids)
    if not ids:
        ids = [0]
    prompt_len = len(ids)
    pieces = []
    confs = []
    for _ in range(max_new_tokens):
        ctx = ids[-(128):]
        x = torch.tensor([ctx], dtype=torch.long)
        logits = forward_logits(model, x)[0, -1]
        p = F.softmax(logits, dim=-1)
        top_p, top_i = p.max(dim=-1)
        confs.append(float(-torch.log(top_p.clamp_min(1e-12))))
        next_id = int(top_i)
        ids.append(next_id)
        pieces.append(next_id)
        if hasattr(tok, "eos_id") and next_id == tok.eos_id:
            break
    model.train()
    try:
        text = tok.decode(pieces) if hasattr(tok, "decode") else " ".join(str(i) for i in pieces)
    except Exception:
        text = " ".join(str(i) for i in pieces)
    return {"text": text, "prompt_len": prompt_len, "new_tokens": len(pieces),
            "mean_neg_logprob": sum(confs) / max(1, len(confs))}


def run_cycle(question: str, model, gate: IgnoranceGate, client: WikipediaClient, cfg: dict,
              run_dir: Path, seed: int = 0, tok=None, data=None, benches=None) -> dict:
    ensure_dirs()
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    tok = tok or load_tokenizer()
    data = data or load_val_corpus()
    benches = benches or load_bench_rows()
    run_dir.mkdir(parents=True, exist_ok=True)
    journal = run_dir / "journal.jsonl"
    state_path = run_dir / "state_current.pt"
    summary_path = run_dir / "result.json"

    if summary_path.exists():
        return load_json(summary_path)

    # 1. reponse directe + confiance
    t0 = time.time()
    direct = greedy_generate(model, tok, question, cfg["max_new_tokens"])
    feats = {"mean_neg_logprob": direct["mean_neg_logprob"]}
    decision = gate.decide(feats)
    append_jsonl(journal, {"ts": now(), "event": "gate", "question": question,
                           "features": feats, "decision": decision,
                           "threshold": gate.cfg.threshold, "direct_text": direct["text"],
                           "direct_seconds": round(time.time() - t0, 3)})
    result = {
        "question": question, "seed": seed, "cfg": cfg, "started": now(),
        "direct": {"text": direct["text"], "mean_neg_logprob": direct["mean_neg_logprob"]},
        "gate": {"decision": decision, "threshold": gate.cfg.threshold},
        "pages": [], "status": "running",
    }
    if decision == "answer":
        result["status"] = "answered_without_wiki"
        result["finished"] = now()
        append_jsonl(journal, {"ts": now(), "event": "done", "status": result["status"]})
        save_json(summary_path, result)
        return result

    # si on reprend : etat de la derniere page terminee
    if state_path.exists():
        restore_state(model, state_path)

    # 2. requete + recherche
    query = build_query(question)
    try:
        search = client.search(query, limit=cfg["search_limit"])
    except Exception as exc:  # reseau absent et rien en cache
        result["status"] = "blocked_wikipedia_unreachable"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["finished"] = now()
        append_jsonl(journal, {"ts": now(), "event": "blocked", "error": result["error"]})
        save_json(summary_path, result)
        return result
    append_jsonl(journal, {"ts": now(), "event": "search", "query": query,
                           "url": search.get("url"), "from_cache": search.get("from_cache"),
                           "n_results": len(search.get("results", []))})

    # 3. selection de page(s), une nouvelle a chaque tour, jusqu'a pages_target
    seen: set[str] = set()
    before_state = run_dir / "state_before.pt"
    if not before_state.exists():
        save_state(model, before_state)
    for page_no in range(1, cfg["pages_target"] + 1):
        if any(p.get("page_no") == page_no for p in result["pages"]):
            continue
        selection = rank_and_select(question, search.get("results", []),
                                    client.summary, exclude_titles=seen)
        append_jsonl(journal, {"ts": now(), "event": "selection", "page_no": page_no,
                               "ranking": selection["ranking"],
                               "selected": selection["selected"]})
        title = selection["selected"]
        if not title:
            trained = sum(1 for p in result["pages"] if not p.get("skipped"))
            if trained == 0:
                result["status"] = "blocked_not_enough_pages"
                result["error"] = (f"0 page differente trouvee sur {cfg['pages_target']} demandees "
                                   f"(requete={query!r})")
                result["finished"] = now()
                append_jsonl(journal, {"ts": now(), "event": "blocked", "error": result["error"]})
                save_json(summary_path, result)
                return result
            # moins de pages que demandees : on garde celles trouvees et on termine
            append_jsonl(journal, {"ts": now(), "event": "pages_short",
                                   "trained": trained, "pages_target": cfg["pages_target"]})
            break
        seen.add(title.lower())
        page = client.summary(title)
        ids, lens = tok.encode_with_lengths(page["text"])
        passages = passages_from_ids(list(ids), cfg["seq_len"])
        if not passages:
            result["pages"].append({"page_no": page_no, "title": page["title"],
                                    "chars": page["chars"], "skipped": "page_vide_ou_trop_courte"})
            append_jsonl(journal, {"ts": now(), "event": "page_skipped", "title": title})
            continue
        tp = time.time()
        before_loss = evaluate_passages(model, passages)["loss_nats"]
        log_rows: list = []
        train_info = train_on_passages(model, passages, epochs=cfg["epochs_per_page"],
                                       lr=cfg["lr"], seed=seed + page_no, log=log_rows)
        after_loss = evaluate_passages(model, passages)["loss_nats"]
        version_path = run_dir / f"page_{page_no}.pt"
        digest = save_state(model, version_path)
        save_state(model, state_path)
        entry = {
            "page_no": page_no, "title": page["title"], "url": page["url"],
            "fetched_at": page["fetched_at"], "from_cache": page.get("from_cache"),
            "sha256": page["sha256"], "chars": page["chars"],
            "passages": len(passages), "epochs": cfg["epochs_per_page"],
            "lr": cfg["lr"], "loss_before": before_loss, "loss_after": after_loss,
            "train": train_info, "epoch_log": log_rows,
            "seconds": round(time.time() - tp, 2), "state_version": str(version_path),
            "state_sha256": digest,
        }
        result["pages"].append(entry)
        append_jsonl(journal, {"ts": now(), "event": "page_done", **{k: v for k, v in entry.items()
                                                                     if k != "epoch_log"}})
        save_json(summary_path, {**result, "status": "running"})

    # 4. retention sur les bancs v6 (avant / apres)
    tr = time.time()
    after_ret = retention_report(model, tok, data, benches)
    before_state_obj = torch.load(before_state, map_location="cpu", weights_only=False)
    model.load_state_dict(before_state_obj["state_dict"], strict=True)
    before_ret = retention_report(model, tok, data, benches)
    restore_state(model, state_path)
    result["retention"] = {"before": before_ret, "after": after_ret,
                           "seconds": round(time.time() - tr, 2)}
    append_jsonl(journal, {"ts": now(), "event": "retention", **result["retention"]})

    # 5. generation finale apres apprentissage
    tg = time.time()
    final = greedy_generate(model, tok, question, cfg["max_new_tokens"])
    result["final"] = {"text": final["text"], "new_tokens": final["new_tokens"],
                       "seconds": round(time.time() - tg, 2)}
    # chaque question repart du modele de reference : l'apprentissage d'une page
    # ne doit pas contaminer la question suivante (ni le portail d'ignorance).
    restore_state(model, before_state)
    result["status"] = "completed"
    result["finished"] = now()
    result["total_seconds"] = round(time.time() - t0, 2)
    append_jsonl(journal, {"ts": now(), "event": "done", "status": result["status"],
                           "text": final["text"]})
    save_json(summary_path, result)
    return result
