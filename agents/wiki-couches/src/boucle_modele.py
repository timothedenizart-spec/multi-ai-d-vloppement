"""Vraie boucle : le modele choisit la page Wikipedia, s'entraine 200 fois dessus,
puis choisit une autre page, jusqu'a 5 pages differentes, puis genere la reponse.

Deroulement d'un cycle (une question, une graine) :
1. reponse directe + portail d'ignorance (comme la couche existante) ;
2. recherche Wikipedia (API MediaWiki fr, cache local URL/date/sha256/extrait) ;
3. pour chaque tour de 1 a pages_target (5 par defaut) :
   - le modele CLASSE les pages candidates (non encore vues) selon deux termes
     mesures et journalises separement :
       * perte_modele : perte moyenne par jeton du modele sur la page (plus bas
         = mieux) ;
       * correspondance : part des mots utiles de la question (sans mots vides,
         normalises) retrouves dans le titre ou le resume de la page (plus haut
         = mieux) ;
     score combine = correspondance - 0.05 * perte_modele (plus haut = mieux).
     Le classement par perte seule est garde comme bras de controle (les deux
     classements sont journalises cote a cote). La page choisie est la premiere
     du classement actif (--score combine par defaut, ou perte) ;
   - la page est apprise : « 200 fois » = 200 epoques sur les passages de la
     page (seq 128 jetons BPE, un pas de gradient par passage et par epoque,
     AdamW lr 1e-5, clip 1,0) ; le nombre de passages est journalise ;
   - apres chaque page : perte avant/apres sur la page, mesure d'oubli
     (val_full, test40, test large, test externe), temps et pic RSS ;
   - version sauvegardee (page_<k>.pt) + etat courant ;
4. sauvegarde de l'etat avant la boucle, rollback verifie bit a bit ;
5. generation gloutonne de la reponse a la question de depart.

Garde memoire dynamique (constantes validees par Timothee) :
  garde_dynamique = min(RAM_totale - 3,0 Go, RAM_disponible - 1,5 Go, 12,0 Go)
  garde_effective = min(garde_dynamique, valeur_du_plan)   (le plan ne peut que brider)
La valeur retenue est ecrite dans plan.json, summary.json et trace.jsonl du run.

Reprenable : un resultat final (completed, answered_without_wiki,
blocked_not_enough_pages) n'est jamais rejoue ; un cycle coupe reprend a la
premiere page non terminee avec l'etat sauvegarde.

Un seul entrainement lourd a la fois : la garde verifie les processus Python
actifs.

Usage :
  python src/boucle_modele.py --questions ../../../wiki-work/questions.csv --question-index 1 --dry-run
  python src/boucle_modele.py --questions ../../../wiki-work/questions.csv --question-index 1 --run-id boucle_20261220
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import time
from pathlib import Path

import torch

from common import (AXONE_WORK, WORK, ensure_dirs, load_bench_rows, load_tokenizer,
                    load_val_corpus, load_v6_model, normaliser_texte, retention_report, save_json)
from ignorance import IgnoranceConfig, IgnoranceGate
from loop import greedy_generate
from train_page import (evaluate_passages, passages_from_ids, restore_state, save_state,
                        state_hash, train_on_passages)
from wiki_api import WikipediaClient, build_query, tokenize_words

# Garde memoire dynamique (memes constantes que moteur-ram / paquets-calcul).
OS_RESERVE_BYTES = 3_000_000_000
SAFETY_MARGIN_BYTES = 1_500_000_000
FALLBACK_CEILING_BYTES = 12_000_000_000
MIN_GUARD_BYTES = 512_000_000
LEGACY_FALLBACK_BYTES = 5_800_000_000

# Poids de la perte dans le score combine (1 unite de perte = 0.05 de correspondance).
LOSS_WEIGHT = 0.05

DEFAULT_CFG = {
    "pages_target": 5,
    "epochs_per_page": 200,
    "lr": 1e-5,
    "seq_len": 128,
    "search_limit": 5,
    "lang": "fr",
    "max_new_tokens": 32,
    "threshold": 1.5,
    "score": "regle",
    "guard_plan_bytes": None,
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


# ---- memoire ----
def rss_bytes() -> int:
    import psutil
    try:
        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return 0


def peak_rss_bytes() -> int:
    """Pic RSS du processus depuis son demarrage (peak_wset Windows, sinon rss)."""
    import psutil
    try:
        mi = psutil.Process(os.getpid()).memory_info()
        pk = getattr(mi, "peak_wset", None)
        return int(max(mi.rss, pk or 0))
    except Exception:
        return 0


def rss_go() -> float:
    return rss_bytes() / (1024 ** 3)


def resolve_guard(plan_bytes: int | None = None) -> dict:
    """Garde dynamique : min(total - 3 Go, disponible - 1,5 Go, 12 Go), bridable par plan."""
    import psutil
    vm = psutil.virtual_memory()
    total = int(vm.total)
    avail = int(vm.available)
    if total <= 0 or avail <= 0:
        dynamic = LEGACY_FALLBACK_BYTES
    else:
        dynamic = max(MIN_GUARD_BYTES, min(total - OS_RESERVE_BYTES,
                                          avail - SAFETY_MARGIN_BYTES,
                                          FALLBACK_CEILING_BYTES))
    plan = int(plan_bytes) if plan_bytes else None
    effective = min(dynamic, plan) if plan else dynamic
    return {
        "effective_bytes": int(effective),
        "dynamic_bytes": int(dynamic),
        "plan_bytes": plan,
        "source": "plan" if (plan and plan < dynamic) else "dynamic",
        "capped_by_plan": bool(plan and plan < dynamic),
        "system_total_bytes": total,
        "system_available_bytes": avail,
        "os_reserve_bytes": OS_RESERVE_BYTES,
        "safety_margin_bytes": SAFETY_MARGIN_BYTES,
        "fallback_ceiling_bytes": FALLBACK_CEILING_BYTES,
    }


def check_memoire(guard_bytes: int) -> int:
    val = peak_rss_bytes()
    if guard_bytes and val > guard_bytes:
        raise MemoireDepassee(f"RSS {val / 1e9:.3f} Go > garde {guard_bytes / 1e9:.3f} Go ({guard_bytes} octets)")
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


# ---- choix de page ----
@torch.no_grad()
def score_page_modele(model, passages: list[tuple[list[int], list[int]]]) -> float | None:
    """Perte moyenne par jeton du modele courant sur les passages d'une page (plus bas = mieux)."""
    if not passages:
        return None
    model.eval()
    val = evaluate_passages(model, passages)["loss_nats"]
    model.train()
    return float(val)


def mots_question(question: str) -> list[str]:
    """Mots utiles de la question : normalises, sans mots vides, longueur > 1."""
    return build_query(normaliser_texte(question)).split()


MOTS_TETE = {"le", "la", "les", "l", "un", "une", "des", "du", "de", "d",
             "the", "a", "an", "of"}


def _mots_bruts(question: str) -> list[str]:
    import re
    return re.findall(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ]+", question or "")


def entite_cle(question: str, question_brute: str | None = None,
               titres_candidats: list[str] | None = None) -> tuple[str, str]:
    """Entite cle de la question, sans jamais regarder la reponse attendue.

    1. nom propre : mot capitalise de la question brute (hors premier mot et mots
       vides), par exemple France, Paris, Soleil, Joconde ;
    2. sinon groupe nominal principal : mot utile de la question le plus present
       dans les titres candidats (frequence de titres) ; a egalite, le dernier mot
       utile de la question.
    Retourne (entite, methode).
    """
    mots = mots_question(question)
    bruts = _mots_bruts(question_brute) if question_brute else []
    for i, mot in enumerate(bruts):
        if i == 0 and len(bruts) > 1:
            continue
        if mot[:1].isupper() and mot.lower() not in STOPWORDS_LOCAL and len(mot) > 1:
            cle = normaliser_texte(mot)
            if cle in mots:
                return cle, f"nom propre '{mot}' dans la question brute"
    if not mots:
        return "", "aucun mot utile"
    titres = titres_candidats or []
    titres_tokens = [set(tokenize_words(normaliser_texte(t))) for t in titres]
    df = {m: sum(1 for tt in titres_tokens if m in tt) for m in mots}
    best = max(df.values()) if df else 0
    if best > 0:
        exaequo = [m for m in mots if df[m] == best]
        cle = exaequo[-1]
        return cle, f"groupe nominal principal : mot utile le plus present dans les titres ({cle} dans {best} titre(s) sur {len(titres)})"
    cle = mots[-1]
    return cle, f"dernier mot utile de la question ('{cle}')" 


STOPWORDS_LOCAL = {"quel", "quelle", "quels", "quelles", "qui", "que", "quoi", "combien",
                    "comment", "pourquoi", "quand", "ou", "en", "est", "sont", "a",
                    "le", "la", "les", "un", "une", "des", "de", "du", "et", "au",
                    "aux", "dans", "sur", "pour", "par", "avec", "sans", "ce", "cet",
                    "cette", "ces", "il", "elle", "ils", "elles", "on", "ne", "pas"}


def premiere_phrase(text: str) -> str:
    """Premiere phrase du resume (texte normalise, coupee sur . ! ? ou retour ligne)."""
    import re
    norm = normaliser_texte(text or "")
    parts = [p.strip() for p in re.split(r"[.!?\n]+", norm) if p.strip()]
    return parts[0] if parts else ""


def _tete_titre(title: str) -> str:
    toks = tokenize_words(normaliser_texte(title))
    for t in toks:
        if t in MOTS_TETE:
            continue
        return t
    return toks[0] if toks else ""


def _mots_parentheses(title: str) -> list[str]:
    import re
    out = []
    for inner in re.findall(r"\(([^)]*)\)", title or ""):
        out += tokenize_words(normaliser_texte(inner))
    return out


def correspondance_question_page(question_terms: list[str], title: str, text: str) -> dict:
    """Part des mots de la question retrouves dans le titre ou le resume (normalises)."""
    q = list(dict.fromkeys(question_terms))
    t_tokens = set(tokenize_words(normaliser_texte(title)))
    b_tokens = set(tokenize_words(normaliser_texte(text)))
    titre_hits = sorted(w for w in q if w in t_tokens)
    resume_hits = sorted(w for w in q if w in b_tokens)
    trouves = sorted(w for w in q if w in t_tokens or w in b_tokens)
    corr = (len(trouves) / len(q)) if q else 0.0
    return {
        "correspondance": round(corr, 6),
        "question_mots": q,
        "titre_hits": titre_hits,
        "resume_hits": resume_hits,
        "mots_trouves": trouves,
        "raison": f"{len(trouves)}/{len(q)} mots de la question dans la page "
                  f"(titre: {titre_hits}, resume: {resume_hits})",
    }


def porte_entite(title: str, text: str, cle: str, question_terms: list[str] | None = None) -> dict:
    """Porte : l'entite cle doit etre dans le titre (comme sujet du titre) ou dans
    la premiere phrase du resume. Un titre dont la tete est un autre mot (hors mots
    de la question) ou qui ajoute une qualification hors question est elimine."""
    qterms = set(question_terms or [])
    t_tokens = set(tokenize_words(normaliser_texte(title)))
    p1 = premiere_phrase(text)
    p_tokens = set(tokenize_words(p1))
    if not cle:
        return {"passe_porte": True, "ou": "aucune entite cle (question vide)",
                "raison": "porte non applicable : pas de mot utile dans la question"}
    if cle in t_tokens:
        tete = _tete_titre(title)
        if tete != cle and tete not in qterms:
            return {"passe_porte": False, "ou": None,
                    "raison": f"porte fermee : titre '{title}' parle d'autre chose "
                              f"(tete '{tete}' differente de l'entite cle '{cle}')"}
        parens = [w for w in _mots_parentheses(title) if w not in qterms and w not in MOTS_TETE]
        if parens:
            return {"passe_porte": False, "ou": None,
                    "raison": f"porte fermee : titre '{title}' qualifie l'entite par "
                              f"{sorted(set(parens))} (hors question : autre sujet)"}
        return {"passe_porte": True, "ou": "titre",
                "raison": f"porte OK : entite cle '{cle}' en tete du titre '{title}'"}
    if cle in p_tokens:
        return {"passe_porte": True, "ou": "premiere_phrase",
                "raison": f"porte OK : entite cle '{cle}' dans la premiere phrase du resume"}
    return {"passe_porte": False, "ou": None,
            "raison": f"porte fermee : entite cle '{cle}' absente du titre '{title}' "
                      f"et de la premiere phrase '{p1[:120]}'"}


@torch.no_grad()
def classer_pages_modele(model, tok, question: str, search_results: list[dict],
                         client: WikipediaClient, exclude: set[str], seq_len: int,
                         score: str = "combine", question_brute: str | None = None) -> dict:
    """Classe les pages candidates : perte du modele + correspondance question/page.

    Les deux termes sont mesures et journalises separement pour chaque page.
    Le classement par perte seule est toujours calcule (bras de controle).
    """
    exclude_l = {t.lower() for t in exclude}
    q_terms = mots_question(question)
    vus = [h.get("title", "") for h in search_results if h.get("title")]
    cle, methode_cle = entite_cle(question, question_brute, vus)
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
        corr = correspondance_question_page(q_terms, title, page.get("text", ""))
        porte = porte_entite(title, page.get("text", ""), cle, q_terms)
        row = {"title": title, "page_sha256": page.get("sha256"), "url": page.get("url"),
               "chars": page.get("chars"), "tokens": len(ids), "passages": len(passages),
               "perte_modele": round(loss, 6) if loss is not None else None,
               "correspondance": corr["correspondance"],
               "titre_hits": corr["titre_hits"], "resume_hits": corr["resume_hits"],
               "raison_correspondance": corr["raison"],
               "passe_porte": porte["passe_porte"], "porte_ou": porte["ou"],
               "raison_porte": porte["raison"]}
        if loss is None:
            row["skipped"] = "page_vide_ou_trop_courte"
            row["score_combine"] = None
        else:
            row["score_combine"] = round(corr["correspondance"] - LOSS_WEIGHT * loss, 6)
        ranking.append(row)

    usable = [r for r in ranking if r.get("perte_modele") is not None]
    skipped = [r for r in ranking if r.get("perte_modele") is None]
    # bras de controle 1 : classement par perte seule (plus bas = mieux)
    par_perte = sorted(usable, key=lambda r: (r["perte_modele"], r["title"]))
    # bras de controle 2 : score combine = correspondance - 0.05 * perte (plus haut = mieux)
    par_combine = sorted(usable, key=lambda r: (-r["score_combine"], r["perte_modele"], r["title"]))
    # nouvelle regle : porte (entite cle dans le titre ou la premiere phrase) puis
    # tri par correspondance decroissante, perte moyenne croissante a egalite.
    gated = [r for r in usable if r.get("passe_porte")]
    elimines = [r for r in usable if not r.get("passe_porte")]
    par_regle = sorted(gated, key=lambda r: (-r["correspondance"], r["perte_modele"], r["title"]))
    repli_sans_porte = False
    if not par_regle and usable:
        par_regle = list(par_combine)
        repli_sans_porte = True
    if score == "regle":
        classement = par_regle + elimines
    elif score == "combine":
        classement = par_combine
    else:
        classement = par_perte
    selected = classement[0]["title"] if classement else None
    reason = None
    if selected:
        best = next(r for r in classement if r["title"] == selected)
        if score == "regle":
            if repli_sans_porte:
                reason = (f"aucune page ne passe la porte '{cle}' : repli sur le classement "
                          f"combine ; {best['raison_correspondance']}")
            else:
                reason = (f"passe la porte ({best['raison_porte']}) et gagne le tri : correspondance "
                          f"{best['correspondance']:.3f} ({best['raison_correspondance']}), "
                          f"departage par perte {best['perte_modele']:.4f} nats/jeton "
                          f"sur {best['passages']} passage(s) ; {len(gated)} page(s) passent la porte, "
                          f"{len(elimines)} eliminee(s)")
        elif score == "combine":
            reason = (f"score combine le plus haut ({best['score_combine']:.4f} = correspondance "
                      f"{best['correspondance']:.3f} - {LOSS_WEIGHT} x perte {best['perte_modele']:.4f}) "
                      f"sur {len(usable)} page(s) candidate(s); {best['raison_correspondance']}")
        else:
            reason = (f"perte du modele la plus basse ({best['perte_modele']:.4f} nats/jeton sur "
                      f"{best['passages']} passage(s)) parmi {len(usable)} page(s) candidate(s)")
    return {
        "question": question, "score_utilise": score,
        "question_mots": q_terms, "entite_cle": cle, "methode_entite_cle": methode_cle,
        "repli_sans_porte": repli_sans_porte,
        "classement": classement + skipped,
        "classement_perte_seule": [r["title"] for r in par_perte],
        "classement_combine": [r["title"] for r in par_combine],
        "classement_regle": [r["title"] for r in par_regle],
        "elimines": [{"title": r["title"], "raison": r["raison_porte"]} for r in elimines],
        "selected": selected, "raison": reason,
    }


def run_boucle(question: str, model, gate: IgnoranceGate, client: WikipediaClient, cfg: dict,
               run_dir: Path, seed: int = 0, tok=None, data=None, benches=None,
               question_brute: str | None = None) -> dict:
    ensure_dirs()
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    tok = tok or load_tokenizer()
    data = data or load_val_corpus()
    benches = benches or load_bench_rows()
    run_dir.mkdir(parents=True, exist_ok=True)
    journal = run_dir / "journal.jsonl"
    trace = run_dir / "trace.jsonl"
    state_path = run_dir / "state_current.pt"
    summary_path = run_dir / "result.json"
    summary_copy = run_dir / "summary.json"
    plan_path = run_dir / "plan.json"
    before_state = run_dir / "state_before.pt"

    existing = _read_result(summary_path)
    if isinstance(existing, dict) and existing.get("status") in TERMINAL_STATUSES:
        return existing
    resuming = isinstance(existing, dict) and existing.get("status") in RETRYABLE_STATUSES

    # garde memoire dynamique, figee dans plan.json (reprise = meme valeur)
    existing_plan = _read_result(plan_path)
    plan_bytes = cfg.get("guard_plan_bytes")
    if resuming and isinstance(existing_plan, dict) and existing_plan.get("guard_bytes"):
        plan_bytes = int(existing_plan["guard_bytes"])
    guard_info = resolve_guard(plan_bytes)
    guard_bytes = guard_info["effective_bytes"]
    if resuming:
        result = dict(existing)
        result["status"] = "running"
        append_jsonl(journal, {"ts": now(), "event": "resume",
                               "previous_status": existing.get("status"),
                               "pages_done": [p.get("page_no") for p in result.get("pages", [])]})
        append_jsonl(trace, {"stage_id": "resume", "status": "ok", "timestamp": now(),
                             "resumed": True, "guard_bytes": guard_bytes,
                             "guard_dynamic_bytes": guard_info["dynamic_bytes"],
                             "guard_source": guard_info["source"],
                             "guard_system_available_bytes": guard_info["system_available_bytes"],
                             "killed_by_guard": False})
        if _state_ok(state_path):
            restore_state(model, state_path)
        elif before_state.exists() and _state_ok(before_state):
            restore_state(model, before_state)
    else:
        result = None

    if not (resuming and isinstance(existing_plan, dict)):
        save_json(plan_path, {
            "created": now(), "question": question, "seed": seed, "cfg": cfg,
            "guard_bytes": guard_bytes, "guard_info": guard_info,
        })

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
            "pages": [], "status": "running",
            "guard_bytes": guard_bytes, "guard_info": guard_info,
            "peak_rss_go": round(peak_rss_bytes() / (1024 ** 3), 3),
        }
        if decision == "answer":
            result["status"] = "answered_without_wiki"
            result["finished"] = now()
            append_jsonl(journal, {"ts": now(), "event": "done", "status": result["status"]})
            save_json(summary_path, result)
            save_json(summary_copy, result)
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
    try:
        check_memoire(guard_bytes)
        for page_no in range(1, cfg["pages_target"] + 1):
            if any(p.get("page_no") == page_no for p in result["pages"]):
                continue
            selection = classer_pages_modele(model, tok, question, search.get("results", []),
                                             client, seen, cfg["seq_len"], cfg.get("score", "combine"),
                                             question_brute=question_brute)
            append_jsonl(journal, {"ts": now(), "event": "selection_modele", "page_no": page_no,
                                   "score_utilise": selection["score_utilise"],
                                   "entite_cle": selection["entite_cle"],
                                   "methode_entite_cle": selection["methode_entite_cle"],
                                   "repli_sans_porte": selection["repli_sans_porte"],
                                   "classement": selection["classement"],
                                   "classement_perte_seule": selection["classement_perte_seule"],
                                   "classement_combine": selection["classement_combine"],
                                   "classement_regle": selection["classement_regle"],
                                   "elimines": selection["elimines"],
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
            rss_start = rss_bytes()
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
            rss_peak = check_memoire(guard_bytes)
            entry = {
                "page_no": page_no, "title": page["title"], "url": page["url"],
                "fetched_at": page["fetched_at"], "from_cache": page.get("from_cache"),
                "sha256": page["sha256"], "chars": page["chars"],
                "tokens": len(ids), "passages": len(passages),
                "epochs": cfg["epochs_per_page"], "lr": cfg["lr"], "seq_len": cfg["seq_len"],
                "classement": selection["classement"],
                "classement_perte_seule": selection["classement_perte_seule"],
                "classement_combine": selection["classement_combine"],
                "classement_regle": selection["classement_regle"],
                "entite_cle": selection["entite_cle"],
                "methode_entite_cle": selection["methode_entite_cle"],
                "elimines": selection["elimines"],
                "score_utilise": selection["score_utilise"],
                "raison_choix": selection["raison"],
                "perte_modele_au_choix": next((r["perte_modele"] for r in selection["classement"]
                                               if r.get("title") == title), None),
                "correspondance_au_choix": next((r.get("correspondance") for r in selection["classement"]
                                                 if r.get("title") == title), None),
                "loss_before": before_loss, "loss_after": after_loss,
                "train": train_info, "epoch_log": log_rows,
                "retention_apres": apres,
                "seconds_page": round(time.time() - tp, 2),
                "rss_go": round(rss_peak / (1024 ** 3), 3),
                "guard_bytes": guard_bytes,
                "state_version": str(version_path), "state_sha256": digest,
            }
            result["pages"].append(entry)
            result["peak_rss_go"] = max(result.get("peak_rss_go", 0.0),
                                        round(peak_rss_bytes() / (1024 ** 3), 3))
            append_jsonl(trace, {
                "stage_id": f"page_{page_no}", "label": page["title"], "status": "ok",
                "timestamp": now(), "wall_s": entry["seconds_page"],
                "rss_start": rss_start, "child_peak_rss": rss_peak,
                "live_peak_rss": rss_bytes(),
                "guard_bytes": guard_bytes,
                "guard_dynamic_bytes": guard_info["dynamic_bytes"],
                "guard_source": guard_info["source"],
                "guard_system_available_bytes": guard_info["system_available_bytes"],
                "killed_by_guard": False, "guard_tripped": False, "resumed": False,
                "metrics": {"val_bpc_full": apres.get("val_bpc_full"),
                            "test40_bpc": apres.get("test40_bpc"),
                            "test_large_bpc": apres.get("test_large_bpc"),
                            "test_ext_bpc": apres.get("test_ext_bpc"),
                            "loss_before": before_loss, "loss_after": after_loss,
                            "passages": len(passages), "steps": train_info.get("steps")},
            })
            append_jsonl(journal, {"ts": now(), "event": "page_done",
                                   **{k: v for k, v in entry.items()
                                      if k not in ("epoch_log", "classement", "retention_apres")},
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
        append_jsonl(trace, {"stage_id": "guard", "status": "guard_killed", "timestamp": now(),
                             "guard_bytes": guard_bytes,
                             "guard_dynamic_bytes": guard_info["dynamic_bytes"],
                             "guard_source": guard_info["source"],
                             "child_peak_rss": peak_rss_bytes(),
                             "killed_by_guard": True, "guard_tripped": True,
                             "error": str(exc)})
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
    result["peak_rss_go"] = round(peak_rss_bytes() / (1024 ** 3), 3)
    result["guard_bytes"] = guard_bytes
    result["guard_info"] = guard_info
    append_jsonl(trace, {"stage_id": "generation", "status": "ok", "timestamp": now(),
                         "wall_s": result["final"]["seconds"],
                         "guard_bytes": guard_bytes,
                         "guard_dynamic_bytes": guard_info["dynamic_bytes"],
                         "guard_source": guard_info["source"],
                         "child_peak_rss": peak_rss_bytes(),
                         "killed_by_guard": False, "guard_tripped": False,
                         "rollback_ok": bool(rollback_ok)})
    append_jsonl(journal, {"ts": now(), "event": "done", "status": result["status"],
                           "text": final["text"], "rollback_ok": bool(rollback_ok)})
    save_json(summary_path, result)
    save_json(summary_copy, result)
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
    ap.add_argument("--score", choices=["regle", "combine", "perte"], default=DEFAULT_CFG["score"])
    ap.add_argument("--guard-plan-bytes", type=int, default=None)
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
           "score": args.score, "guard_plan_bytes": args.guard_plan_bytes}
    guard_info = resolve_guard(args.guard_plan_bytes)
    print(f"[boucle] question {idx}/{len(qrows)} : {q}", flush=True)
    print(f"[boucle] normalisee ({len(ids)} jetons) : {q_norm}", flush=True)
    print(f"[boucle] cfg : lr={cfg['lr']} epochs={cfg['epochs_per_page']} "
          f"pages={cfg['pages_target']} seq={cfg['seq_len']} score={cfg['score']}", flush=True)
    print(f"[boucle] garde memoire : effective={guard_info['effective_bytes']} octets "
          f"({guard_info['effective_bytes'] / 1e9:.2f} Go), dynamique={guard_info['dynamic_bytes']}, "
          f"source={guard_info['source']}, total={guard_info['system_total_bytes']}, "
          f"disponible={guard_info['system_available_bytes']}", flush=True)

    if args.dry_run:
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
                                   set(), cfg["seq_len"], cfg["score"], question_brute=q)
        print(f"[boucle] dry-run classement {cfg['score']} : {sel['selected']} ({sel['raison']})", flush=True)
        print(f"[boucle] mots de la question : {sel['question_mots']} ; entite cle : {sel['entite_cle']} ({sel['methode_entite_cle']})", flush=True)
        print(f"[boucle] classement perte seule : {sel['classement_perte_seule']}", flush=True)
        print(f"[boucle] classement combine    : {sel['classement_combine']}", flush=True)
        print(f"[boucle] classement regle      : {sel['classement_regle']} (repli={sel['repli_sans_porte']})", flush=True)
        for e in sel["elimines"]:
            print(f"  x {e['title']}: {e['raison']}", flush=True)
        for r in sel["classement"]:
            if r.get("perte_modele") is not None:
                print(f"  - {r['title']}: perte={r['perte_modele']:.4f} "
                      f"correspondance={r['correspondance']:.3f} score={r['score_combine']:.4f} "
                      f"porte={r['passe_porte']} tokens={r['tokens']} passages={r['passages']}", flush=True)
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
        run_dir.mkdir(parents=True, exist_ok=True)
        save_json(run_dir / "plan.json", {
            "created": now(), "run_id": run_id, "question": q, "question_index": idx,
            "seed": seed, "cfg": cfg, "guard_bytes": guard_info["effective_bytes"],
            "guard_info": guard_info,
        })
        res = run_boucle(q_norm, model, gate, client, cfg, run_dir, seed=seed,
                         tok=tok, data=data, benches=benches, question_brute=q)
        print(f"[boucle] statut={res.get('status')} ; temps={res.get('total_seconds')} s ; "
              f"pic_rss={res.get('peak_rss_go')} Go ; guard_bytes={res.get('guard_bytes')}", flush=True)
        if res.get("final"):
            print(f"[boucle] reponse generee : {res['final']['text']!r}", flush=True)
        results.append({"seed": seed, "question": q, "question_index": idx,
                        "status": res.get("status"), "run_dir": str(run_dir),
                        "pages": [p.get("title") for p in res.get("pages", []) if "title" in p],
                        "guard_bytes": res.get("guard_bytes")})
        save_json(WORK / "runs" / run_id / "summary.json",
                  {"run_id": run_id, "updated": now(), "seconds": round(time.time() - t0, 1),
                   "cfg": cfg, "guard_bytes": res.get("guard_bytes"),
                   "guard_info": res.get("guard_info"), "results": results})
    print(f"[boucle] fini : {len(results)} cycle(s) en {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
