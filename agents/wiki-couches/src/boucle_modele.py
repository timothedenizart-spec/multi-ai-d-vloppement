"""Vraie boucle : le modele choisit la page Wikipedia, s'entraine 200 fois dessus,
puis choisit une autre page, jusqu'a 5 pages differentes, puis genere la reponse.

Deroulement d'un cycle (une question, une graine) :
1. reponse directe + portail d'ignorance (comme la couche existante) ;
2. recherche Wikipedia (API MediaWiki fr, cache local URL/date/sha256/extrait) ;
3. pour chaque tour de 1 a pages_target (5 par defaut) :
   - le modele CLASSE les pages candidates (non encore vues) selon la perte
     moyenne par jeton qu'il a sur le texte de la page (extrait normalise) ;
     plus la perte est basse, mieux le modele juge la page ;
   - la page choisie est la meilleure ; le classement complet et la raison du
     choix sont journalises ;
   - la page est apprise : « 200 fois » = 200 epoques sur les passages de la
     page (seq 128 jetons BPE, un pas de gradient par passage et par epoque,
     AdamW lr 1e-5, clip 1,0) ; le nombre de passages est journalise ;
   - apres chaque page : perte avant/apres sur la page, mesure d'oubli
     (val_full, test40, test large, test externe), temps et pic RSS ;
   - version sauvegardee (page_<k>.pt) + etat courant ;
4. sauvegarde de l'etat avant la boucle, rollback verifie bit a bit ;
5. generation gloutonne de la reponse a la question de depart.

Reprenable : un resultat final (completed, answered_without_wiki,
blocked_not_enough_pages) n'est jamais rejoue ; un cycle coupe reprend a la
premiere page non terminee avec l'etat sauvegarde.

Un seul entrainement lourd a la fois : la garde verifie les processus Python
actifs. Garde memoire : 5,80 Go de RSS (arret bloque_memoire au-dela).

Usage :
  python src/boucle_modele.py --questions ../../wiki-work/questions.csv --question-index 1 --dry-run
  python src/boucle_modele.py --questions ../../wiki-work/questions.csv --question-index 1 --run-id boucle_20261220
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import sys
import time
from pathlib import Path

import torch

from common import (AXONE_WORK, WORK, ensure_dirs, load_bench_rows, load_tokenizer,
                    load_val_corpus, load_v6_model, normaliser_texte, retention_report, save_json)
from ignorance import IgnoranceConfig, IgnoranceGate
from loop import greedy_generate
from train_page import (evaluate_passages, passages_from_ids, restore_state, save_state,
                        state_hash, train_on_passages)
from wiki_api import WikipediaClient, build_query

DEFAULT_CFG = {
    "pages_target": 5,
    "epochs_per_page": 200,
    "lr": 1e-5,
    "seq_len": 128,
    "search_limit": 5,
    "lang": "fr",
    "max_new_tokens": 32,
    "threshold": 1.5,
    "guard_memoire_go": 5.80,
}
TERMINAL_STATUSES = {"completed", "answered_without_wiki", "blocked_not_enough_pages"}
RETRYABLE_STATUSES = {"running", "blocked_wikipedia_unreachable", "blocked_memoire"}
HEAVY_MARKERS = ("run_palier2.py", "supervise_palier2.py", "chain_axone_ablations.py",
                 "train_arms.py", "train_sgjepa.py", "base_train_local.py", "run_wiki.py",
                 "boucle_modele.py", "arms_q001.py")


class MemoireDepassee(RuntimeError):
    pass


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def rss_go() -> float:
    import psutil
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)


def check_memoire(guard_go: float) -> float:
    val = rss_go()
    if guard_go and val > guard_go:
        raise MemoireDepassee(f"RSS {val:.2f} Go > garde {guard_go:.2f} Go")
    return val


def heavy_active() -> list[dict]:
    """Autres processus Python d'entrainement lourd actifs (hors soi et parents)."""
    import psutil
    me = os.getpid()
    ancestors = {me}
    try:
        cur = psutil.Process(me)
        while cur is not None:
            ancestors.add(cur.pid)
            cur = cur.parent()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["pid"] in ancestors:
                continue
            name = (p.info.get("name") or "").lower()
            if "python" not in name:
                continue
            cmd = " ".join(p.info.get("cmdline") or [])
            if any(m in cmd for m in HEAVY_MARKERS):
                out.append({"pid": p.info["pid"], "cmd": cmd[:200]})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def _read_result(path: Path) -> dict | None:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def _state_ok(path: Path) -> bool:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return False
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return isinstance(payload, dict) and "state_dict" in payload and "sha256" in payload
    except Exception:
        return False


@torch.no_grad()
def score_page_modele(model, passages: list[tuple[list[int], list[int]]]) -> float | None:
    """Perte moyenne par jeton du modele courant sur les passages d'une page (plus bas = mieux)."""
    if not passages:
        return None
    model.eval()
    val = evaluate_passages(model, passages)["loss_nats"]
    model.train()
    return float(val)


@torch.no_grad()
def classer_pages_modele(model, tok, question: str, search_results: list[dict],
                         client: WikipediaClient, exclude: set[str], seq_len: int) -> dict:
    """Classe les pages candidates par perte du modele (sans entrainement)."""
    exclude_l = {t.lower() for t in exclude}
    ranking = []
    for hit in search_results:
        title = hit.get("title", "")
        if not title:
            continue
        if title.lower() in exclude_l:
            ranking.append({"title": title, "skipped": "deja_vue"})
            continue
        page = client.summary(title)
        norm = normaliser_texte(page.get("text", ""))
        ids, _ = tok.encode_with_lengths(norm)
        passages = passages_from_ids(list(ids), seq_len)
        loss = score_page_modele(model, passages)
        if loss is None:
            ranking.append({"title": title, "page_sha256": page.get("sha256"),
                            "chars": page.get("chars"), "tokens": len(ids),
                            "passages": 0, "perte_modele": None,
                            "skipped": "page_vide_ou_trop_courte"})
            continue
        ranking.append({"title": title, "page_sha256": page.get("sha256"),
                        "url": page.get("url"), "chars": page.get("chars"),
                        "tokens": len(ids), "passages": len(passages),
                        "perte_modele": round(loss, 6)})
    usable = [r for r in ranking if r.get("perte_modele") is not None]
    usable.sort(key=lambda r: (r["perte_modele"], r["title"]))
    skipped = [r for r in ranking if r.get("perte_modele") is None]
    ranking = usable + skipped
    selected = usable[0]["title"] if usable else None
    reason = None
    if usable:
        reason = (f"le modele a la perte la plus basse sur cette page "
                  f"({usable[0]['perte_modele']:.4f} nats/jeton sur {usable[0]['passages']} passage(s)) "
                  f"parmi {len(usable)} page(s) candidate(s)")
    return {"question": question, "ranking": ranking, "selected": selected, "raison": reason}


def run_boucle(question: str, model, gate: IgnoranceGate, client: WikipediaClient, cfg: dict,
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
    before_state = run_dir / "state_before.pt"

    existing = _read_result(summary_path)
    if isinstance(existing, dict) and existing.get("status") in TERMINAL_STATUSES:
        return existing
    resuming = isinstance(existing, dict) and existing.get("status") in RETRYABLE_STATUSES
    if resuming:
        result = dict(existing)
        result["status"] = "running"
        append_jsonl(journal, {"ts": now(), "event": "resume",
                               "previous_status": existing.get("status"),
                               "pages_done": [p.get("page_no") for p in result.get("pages", [])]})
        if _state_ok(state_path):
            restore_state(model, state_path)
        elif before_state.exists() and _state_ok(before_state):
            restore_state(model, before_state)
    else:
        result = None

    t0 = time.time()
    if result is None:
        direct = greedy_generate(model, tok, question, cfg["max_new_tokens"])
        feats = {"mean_neg_logprob": direct["mean_neg_logprob"]}
        decision = gate.decide(feats)
        append_jsonl(journal, {"ts": now(), "event": "gate", "question": question,
                               "features": feats, "decision": decision,
                               "threshold": gate.cfg.threshold,
                               "direct_text": direct["text"]})
        result = {
            "question": question, "seed": seed, "cfg": cfg, "started": now(),
            "direct": {"text": direct["text"], "mean_neg_logprob": direct["mean_neg_logprob"]},
            "gate": {"decision": decision, "threshold": gate.cfg.threshold},
            "pages": [], "status": "running", "peak_rss_go": round(rss_go(), 3),
        }
        if decision == "answer":
            result["status"] = "answered_without_wiki"
            result["finished"] = now()
            append_jsonl(journal, {"ts": now(), "event": "done", "status": result["status"]})
            save_json(summary_path, result)
            return result

    if not before_state.exists() or not _state_ok(before_state):
        save_state(model, before_state)

    # 2. requete + recherche
    query = build_query(question)
    try:
        search = client.search(query, limit=cfg["search_limit"])
    except Exception as exc:
        result["status"] = "blocked_wikipedia_unreachable"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["finished"] = now()
        append_jsonl(journal, {"ts": now(), "event": "blocked", "error": result["error"],
                               "retryable": True})
        save_json(summary_path, result)
        restore_state(model, before_state)
        return result
    append_jsonl(journal, {"ts": now(), "event": "search", "query": query,
                           "url": search.get("url"), "from_cache": search.get("from_cache"),
                           "n_results": len(search.get("results", []))})

    seen = {p["title"].lower() for p in result.get("pages", []) if p.get("title")}
    guard = cfg["guard_memoire_go"]
    try:
        for page_no in range(1, cfg["pages_target"] + 1):
            if any(p.get("page_no") == page_no for p in result["pages"]):
                continue
            selection = classer_pages_modele(model, tok, question, search.get("results", []),
                                             client, seen, cfg["seq_len"])
            append_jsonl(journal, {"ts": now(), "event": "selection_modele", "page_no": page_no,
                                   "ranking": selection["ranking"],
                                   "selected": selection["selected"],
                                   "raison": selection["raison"]})
            title = selection["selected"]
            if not title:
                trained = sum(1 for p in result["pages"] if not p.get("skipped"))
                if trained == 0:
                    result["status"] = "blocked_not_enough_pages"
                    result["error"] = (f"0 page differente trouvee sur {cfg['pages_target']} "
                                       f"demandees (requete={query!r})")
                    result["finished"] = now()
                    append_jsonl(journal, {"ts": now(), "event": "blocked", "error": result["error"]})
                    save_json(summary_path, result)
                    return result
                append_jsonl(journal, {"ts": now(), "event": "pages_short", "trained": trained,
                                       "pages_target": cfg["pages_target"]})
                break
            seen.add(title.lower())
            page = client.summary(title)
            norm = normaliser_texte(page["text"])
            ids, _ = tok.encode_with_lengths(norm)
            passages = passages_from_ids(list(ids), cfg["seq_len"])
            if not passages:
                result["pages"].append({"page_no": page_no, "title": page["title"],
                                        "chars": page["chars"], "skipped": "page_vide_ou_trop_courte"})
                append_jsonl(journal, {"ts": now(), "event": "page_skipped", "title": title})
                save_json(summary_path, {**result, "status": "running"})
                continue
            tp = time.time()
            before_loss = evaluate_passages(model, passages)["loss_nats"]
            log_rows: list = []
            train_info = train_on_passages(model, passages, epochs=cfg["epochs_per_page"],
                                           lr=cfg["lr"], seed=seed + page_no, log=log_rows)
            after_loss = evaluate_passages(model, passages)["loss_nats"]
            # mesure d'oubli apres chaque page
            apres = retention_report(model, tok, data, benches)
            version_path = run_dir / f"page_{page_no}.pt"
            digest = save_state(model, version_path)
            save_state(model, state_path)
            rss = check_memoire(guard)
            entry = {
                "page_no": page_no, "title": page["title"], "url": page["url"],
                "fetched_at": page["fetched_at"], "from_cache": page.get("from_cache"),
                "sha256": page["sha256"], "chars": page["chars"],
                "tokens": len(ids), "passages": len(passages),
                "epochs": cfg["epochs_per_page"], "lr": cfg["lr"], "seq_len": cfg["seq_len"],
                "ranking": selection["ranking"], "raison_choix": selection["raison"],
                "loss_before": before_loss, "loss_after": after_loss,
                "train": train_info, "epoch_log": log_rows,
                "retention_apres": apres,
                "seconds_page": round(time.time() - tp, 2),
                "rss_go": round(rss, 3),
                "state_version": str(version_path), "state_sha256": digest,
            }
            result["pages"].append(entry)
            result["peak_rss_go"] = max(result.get("peak_rss_go", 0.0), round(rss, 3))
            append_jsonl(journal, {"ts": now(), "event": "page_done",
                                   **{k: v for k, v in entry.items()
                                      if k not in ("epoch_log", "ranking", "retention_apres")},
                                   "val_bpc_full": apres.get("val_bpc_full"),
                                   "test40_bpc": apres.get("test40_bpc"),
                                   "test_large_bpc": apres.get("test_large_bpc"),
                                   "test_ext_bpc": apres.get("test_ext_bpc")})
            save_json(summary_path, {**result, "status": "running"})
    except MemoireDepassee as exc:
        result["status"] = "blocked_memoire"
        result["error"] = str(exc)
        result["finished"] = now()
        append_jsonl(journal, {"ts": now(), "event": "blocked", "error": str(exc),
                               "retryable": True})
        save_json(summary_path, result)
        if _state_ok(before_state):
            restore_state(model, before_state)
        return result

    # 4. etat avant = reference ; rollback verifie bit a bit
    before_obj = torch.load(before_state, map_location="cpu", weights_only=False)
    trained_hash = state_hash(model)
    # 5. generation finale sur le modele entraine
    tg = time.time()
    final = greedy_generate(model, tok, question, cfg["max_new_tokens"])
    result["final"] = {"text": final["text"], "new_tokens": final["new_tokens"],
                       "seconds": round(time.time() - tg, 2)}
    # rollback vers l'etat avant la boucle (verification sha256 par restore_state)
    try:
        digest_avant = restore_state(model, before_state)
        rollback_ok = digest_avant == before_obj.get("sha256") and state_hash(model) == before_obj.get("sha256")
    except Exception as exc:
        rollback_ok = False
        append_jsonl(journal, {"ts": now(), "event": "rollback_failed",
                               "error": f"{type(exc).__name__}: {exc}"})
    result["rollback"] = {"ok": bool(rollback_ok),
                          "sha256_avant": before_obj.get("sha256"),
                          "sha256_apres_entrainement": trained_hash}
    result["status"] = "completed"
    result["finished"] = now()
    result["total_seconds"] = round(time.time() - t0, 2)
    append_jsonl(journal, {"ts": now(), "event": "done", "status": result["status"],
                           "text": final["text"], "rollback_ok": bool(rollback_ok)})
    save_json(summary_path, result)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(WORK / "questions.csv"))
    ap.add_argument("--question-index", type=int, default=1)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--pages", type=int, default=DEFAULT_CFG["pages_target"])
    ap.add_argument("--epochs", type=int, default=DEFAULT_CFG["epochs_per_page"])
    ap.add_argument("--lr", type=float, default=DEFAULT_CFG["lr"])
    ap.add_argument("--lang", default=DEFAULT_CFG["lang"])
    ap.add_argument("--threshold", type=float, default=DEFAULT_CFG["threshold"])
    ap.add_argument("--guard-go", type=float, default=DEFAULT_CFG["guard_memoire_go"])
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    ensure_dirs()
    torch.set_num_threads(1)

    other = heavy_active()
    if other and not args.dry_run:
        save_json(WORK / "boucle_blocked.json", {"updated": now(), "blocked": True,
                                                 "reasons": [f"autre entrainement lourd actif : {other}"]})
        print("[boucle] BLOQUE : autre entrainement lourd actif :", other, flush=True)
        return 3
    if args.dry_run and other:
        print(f"[boucle] attn dry-run : autres processus lourds actifs : {other}", flush=True)
    (WORK / "boucle_blocked.json").unlink(missing_ok=True)

    questions = Path(args.questions)
    with questions.open(encoding="utf-8") as f:
        qrows = [r for r in csv.DictReader(f) if (r.get("question") or "").strip()]
    idx = args.question_index
    if idx < 1 or idx > len(qrows):
        print(f"[boucle] index de question invalide : {idx} (1..{len(qrows)})", flush=True)
        return 2
    q = qrows[idx - 1]["question"].strip()
    q_norm = normaliser_texte(q)
    tok = load_tokenizer()
    ids, _ = tok.encode_with_lengths(q_norm)
    if not ids:
        print(f"[boucle] question non encodable : {q!r}", flush=True)
        return 2
    seeds = [int(s) for s in args.seeds.replace(",", " ").split()]
    cfg = {**DEFAULT_CFG, "pages_target": args.pages, "epochs_per_page": args.epochs,
           "lr": args.lr, "lang": args.lang, "threshold": args.threshold,
           "guard_memoire_go": args.guard_go}
    print(f"[boucle] question {idx}/{len(qrows)} : {q}", flush=True)
    print(f"[boucle] normalisee ({len(ids)} jetons) : {q_norm}", flush=True)
    print(f"[boucle] cfg : lr={cfg['lr']} epochs={cfg['epochs_per_page']} "
          f"pages={cfg['pages_target']} seq={cfg['seq_len']} garde={cfg['guard_memoire_go']} Go", flush=True)

    if args.dry_run:
        data = None
        benches = load_bench_rows()
        gate = IgnoranceGate(IgnoranceConfig(threshold=cfg["threshold"]))
        client = WikipediaClient(WORK / "cache" / f"wikipedia_{args.lang}", lang=args.lang)
        model = load_v6_model(seed=seeds[0], weights="ref_v6")
        direct = greedy_generate(model, tok, q_norm, cfg["max_new_tokens"])
        dec = gate.decide({"mean_neg_logprob": direct["mean_neg_logprob"]})
        query = build_query(q_norm)
        search = client.search(query, limit=cfg["search_limit"])
        print(f"[boucle] dry-run portail : nll={direct['mean_neg_logprob']:.3f} -> {dec}", flush=True)
        print(f"[boucle] dry-run recherche {query!r} : {len(search['results'])} resultat(s) "
              f"(cache={search.get('from_cache')})", flush=True)
        sel = classer_pages_modele(model, tok, q_norm, search.get("results", []), client,
                                   set(), cfg["seq_len"])
        print(f"[boucle] dry-run classement modele : {sel['selected']} ({sel['raison']})", flush=True)
        for r in sel["ranking"]:
            if "perte_modele" in r and r.get("perte_modele") is not None:
                print(f"  - {r['title']}: perte={r['perte_modele']:.4f} "
                      f"tokens={r['tokens']} passages={r['passages']}", flush=True)
            else:
                print(f"  - {r.get('title')}: {r.get('skipped')}", flush=True)
        print("[boucle] dry-run termine : aucun entrainement lourd lance", flush=True)
        return 0

    data = load_val_corpus()
    benches = load_bench_rows()
    gate = IgnoranceGate(IgnoranceConfig(threshold=cfg["threshold"]))
    client = WikipediaClient(WORK / "cache" / f"wikipedia_{args.lang}", lang=args.lang)
    run_id = args.run_id or datetime.datetime.now().strftime("boucle_%Y%m%d_%H%M%S")
    print(f"[boucle] run_id={run_id}", flush=True)
    t0 = time.time()
    results = []
    for seed in seeds:
        model = load_v6_model(seed=seed, weights="ref_v6")
        run_dir = WORK / "runs" / run_id / f"seed{seed}" / f"q{idx:03d}"
        res = run_boucle(q_norm, model, gate, client, cfg, run_dir, seed=seed,
                         tok=tok, data=data, benches=benches)
        print(f"[boucle] statut={res.get('status')} ; temps={res.get('total_seconds')} s ; "
              f"pic_rss={res.get('peak_rss_go')} Go", flush=True)
        if res.get("final"):
            print(f"[boucle] reponse generee : {res['final']['text']!r}", flush=True)
        results.append({"seed": seed, "question": q, "question_index": idx,
                        "status": res.get("status"), "run_dir": str(run_dir),
                        "pages": [p.get("title") for p in res.get("pages", []) if "title" in p]})
        save_json(WORK / "runs" / run_id / "summary.json",
                  {"run_id": run_id, "updated": now(), "seconds": round(time.time() - t0, 1),
                   "cfg": cfg, "results": results})
    print(f"[boucle] fini : {len(results)} cycle(s) en {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
