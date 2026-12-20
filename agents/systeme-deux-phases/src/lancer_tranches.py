"""Enchainement automatique des tranches de 20 000 pas jusqu'a 97 656 pas.

- Une seule tranche lourde a la fois ; attente que la machine soit libre avant
  chaque tranche (aucun Python lourd ni chantier Wikipedia, garde >= 1,5 Go).
- Chaque tranche reprend le checkpoint atomique de work/phase1_100m ; en cas de
  coupure, relancer ce script reprend au dernier pas fait sans rien perdre.
- Apres chaque tranche : mesures de la tranche (duree, s/pas, jetons/s, RSS,
  garde, val_bpc_full, test40, test_large, test_ext, ecarts), mise a jour de
  RAPPORT.md, commit et push sur freebuff/systeme-deux-phases.
- A la fin : verdict honnete etape 5 (baisse de validation >= 0,10 nat/jeton,
  aucune garde v6 degradee de plus de 0,02 bpc, aucun depassement de garde).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import torch

HERE = Path(__file__).resolve()
SRC = HERE.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from systeme_common import (AGENT, BRANCH, MESURES, WORK_DIR, atomic_write_json,
                            garde_memoire, rss_mo)

FINAL_DEFAULT = 97_656
TRANCHE_DEFAULT = 20_000
RAPPORT = AGENT / "RAPPORT.md"
MARK_DEB = "<!-- ETAPE5_AUTO_DEBUT -->"
MARK_FIN = "<!-- ETAPE5_AUTO_FIN -->"


def log(out: Path, msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (out / "orchestrateur.log").open("a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def targets_list(tranche: int, final: int) -> list[int]:
    t = tranche
    out = []
    while t < final:
        out.append(t)
        t += tranche
    out.append(final)
    return out


def checkpoint_step(out: Path) -> int:
    p = out / "checkpoint.pt"
    if not p.exists():
        return 0
    try:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        return int(ck.get("step", 0))
    except Exception as exc:  # checkpoint atomique : ancien ou nouveau, jamais partiel
        log(out, f"AVERTISSEMENT lecture checkpoint impossible ({exc}) ; pas=0")
        return 0


def result_valid(out: Path, target: int) -> bool:
    p = out / f"resultat_{target}.json"
    if not p.exists():
        return False
    try:
        r = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (int(r.get("steps", -1)) == int(target) and r.get("verdict") == "reussi"
            and r.get("evaluation_apres") is not None and int(r.get("pas_tranche", -1)) == int(target - int(r.get("slice_start", -1))))


def busy_processes() -> list[dict]:
    out = []
    me = os.getpid()
    for p in psutil.process_iter(["pid", "name", "memory_info", "cmdline"]):
        try:
            info = p.info
            if int(info["pid"]) == me:
                continue
            name = (info["name"] or "").lower()
            if "python" not in name:
                continue
            cmd = " ".join(info["cmdline"] or [])
            if "lancer_tranches.py" in cmd:
                continue
            mem = info["memory_info"]
            rss_mb = round((mem.rss if mem else 0) / 1024 ** 2, 1)
            wiki = ("boucle_modele.py" in cmd or "lancer_boucle_5.py" in cmd or "wiki-couches" in cmd)
            if wiki or rss_mb > 150.0:
                out.append({"pid": int(info["pid"]), "rss_mb": rss_mb, "cmd": cmd[-120:]})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return out


def wait_free(out: Path, poll: float = 5.0) -> None:
    free = 0
    last_report = 0.0
    while True:
        guard = garde_memoire()
        busy = busy_processes()
        if busy:
            free = 0
            if time.time() - last_report >= 30:
                log(out, f"attente machine : occupe {busy} ; garde={guard['garde_go']} Go")
                last_report = time.time()
        elif guard["garde_octets"] < 1_500_000_000:
            free = 0
            if time.time() - last_report >= 30:
                log(out, f"attente machine : garde trop basse {guard['garde_go']} Go")
                last_report = time.time()
        else:
            free += 1
            if free >= 2:
                log(out, f"machine libre ; garde={guard['garde_go']} Go")
                return
        time.sleep(poll)


def slice_summary(r: dict) -> dict:
    def bpc(k):
        return (r.get("evaluation_apres") or {}).get(k)
    return {
        "tranche": int(r["steps"]),
        "pas_tranche": int(r["pas_tranche"]),
        "pas_cumules": int(r["steps"]),
        "date": r.get("date"),
        "verdict": r.get("verdict"),
        "reprise": bool(r.get("reprise")),
        "duree_s": r.get("duree_s"),
        "duree_pas_s": r.get("duree_pas_s_tranche"),
        "secondes_par_pas": r.get("secondes_par_pas_moyenne"),
        "jetons_par_seconde": r.get("jetons_par_seconde_moyen"),
        "rss_mo": r.get("rss_mo"),
        "garde_min_go": r.get("garde_min_go_tranche"),
        "val_loss": (r.get("evaluation_apres") or {}).get("val_loss"),
        "val_bpc_full": bpc("val_bpc_full"),
        "test40_bpc": bpc("test40_bpc"),
        "test_large_bpc": bpc("test_large_bpc"),
        "test_ext_bpc": bpc("test_ext_bpc"),
        "ecart_tranche": r.get("ecart_tranche"),
        "ecart_cumule": r.get("ecart_cumule_depuis_step0"),
        "pertes_fin": r.get("pertes_fin"),
        "checkpoint_sha256": r.get("checkpoint_sha256"),
    }


def update_rapport(summaries: list[dict], final_verdict: dict | None) -> None:
    lines = [
        MARK_DEB,
        "",
        "## Étape 5 — tranches de 20 000 pas (section automatique)",
        "",
        "Note : la cible JEPA utilisée ici est la cible provisoire de smoke (code projeté fixe du mot suivant), "
        "pas la JEPA finale ; elle sera remplacée par la cible solveur logique à l'étape 9.",
        "",
        "| tranche | pas cumulés | durée (s) | s/pas | jetons/s | pic RSS (Mo) | garde min (Go) | val_bpc_full | test40 | test_large | test_ext | écart val_loss | verdict |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in summaries:
        ec = s.get("ecart_tranche") or {}
        def f(v, nd=4):
            return "—" if v is None else (f"{v:.{nd}f}")
        lines.append(
            f"| {s['tranche']} | {s['pas_cumules']} | {f(s.get('duree_s'), 1)} | {f(s.get('secondes_par_pas'), 4)} | "
            f"{f(s.get('jetons_par_seconde'), 1)} | {f(s.get('rss_mo'), 1)} | {f(s.get('garde_min_go'), 2)} | "
            f"{f(s.get('val_bpc_full'), 6)} | {f(s.get('test40_bpc'), 6)} | {f(s.get('test_large_bpc'), 6)} | "
            f"{f(s.get('test_ext_bpc'), 6)} | {f(ec.get('val_loss'), 6)} | {s.get('verdict')} |")
    if final_verdict is not None:
        lines += ["", f"**Verdict étape 5 : {final_verdict['verdict']}.**", ""]
        for k, v in final_verdict.get("criteres", {}).items():
            lines.append(f"- {k} : {v}")
        lines += ["", f"Baseline (pas 0) : val_loss={final_verdict['baseline']['val_loss']:.6f}, "
                       f"val_bpc_full={final_verdict['baseline']['val_bpc_full']:.6f}, "
                       f"test40={final_verdict['baseline'].get('test40_bpc')}, "
                       f"test_large={final_verdict['baseline'].get('test_large_bpc')}, "
                       f"test_ext={final_verdict['baseline'].get('test_ext_bpc')}.",
                  f"Final (pas {final_verdict['final']['step']}) : val_loss={final_verdict['final']['val_loss']:.6f}, "
                  f"val_bpc_full={final_verdict['final']['val_bpc_full']:.6f}, "
                  f"test40={final_verdict['final'].get('test40_bpc')}, "
                  f"test_large={final_verdict['final'].get('test_large_bpc')}, "
                  f"test_ext={final_verdict['final'].get('test_ext_bpc')}."]
    lines += ["", MARK_FIN]
    block = "\n".join(lines)
    txt = RAPPORT.read_text(encoding="utf-8") if RAPPORT.exists() else ""
    if MARK_DEB in txt and MARK_FIN in txt:
        a = txt.index(MARK_DEB)
        b = txt.index(MARK_FIN) + len(MARK_FIN)
        txt = txt[:a] + block + txt[b:]
    else:
        txt = txt.rstrip() + "\n\n" + block + "\n"
    tmp = RAPPORT.with_name(RAPPORT.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, RAPPORT)


def git_commit_push(out: Path, files: list[Path], message: str) -> None:
    try:
        rels = [str(p.resolve().relative_to(BRANCH.resolve())) for p in files if p.exists()]
        if not rels:
            return
        subprocess.run(["git", "add", "--"] + rels, cwd=str(BRANCH), check=True,
                       capture_output=True, text=True)
        st = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=str(BRANCH))
        if st.returncode == 0:
            log(out, "git : rien de nouveau a committer")
            return
        msg = message + "\n\n🤖 Generated with Freebuff\nCo-Authored-By: Freebuff <noreply@freebuff.com>"
        r = subprocess.run(["git", "commit", "-m", msg], cwd=str(BRANCH), capture_output=True, text=True)
        if r.returncode != 0:
            log(out, f"git commit echec : {r.stderr[-300:]}")
            return
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_ASKPASS="echo")
        p = subprocess.run(["git", "push", "origin", "HEAD:refs/heads/freebuff/systeme-deux-phases"],
                           cwd=str(BRANCH), env=env, capture_output=True, text=True)
        if p.returncode == 0:
            log(out, "git : commit et push OK")
        else:
            log(out, f"git push echec (sera retente au prochain commit) : {p.stderr[-300:]}")
    except Exception as exc:
        log(out, f"git exception : {exc}")


def compute_final(out: Path, summaries: list[dict], final: int) -> dict:
    evals = json.loads((out / "evaluations.json").read_text(encoding="utf-8"))
    base = [e for e in evals if int(e["step"]) == 0][-1]
    fin = [e for e in evals if int(e["step"]) == int(final)][-1]
    baisse = float(base["val_loss"]) - float(fin["val_loss"])
    guards = {}
    for k in ("test40_bpc", "test_large_bpc", "test_ext_bpc"):
        a, b = base.get(k), fin.get(k)
        guards[k] = None if (a is None or b is None) else round(float(b) - float(a), 6)
    guards_final_ok = all(v is not None and v <= 0.02 for v in guards.values())
    max_slice_guard = {}
    for k in ("test40_bpc", "test_large_bpc", "test_ext_bpc"):
        vals = [(s.get("ecart_tranche") or {}).get(k) for s in summaries]
        vals = [float(v) for v in vals if v is not None]
        max_slice_guard[k] = max(vals) if vals else None
    slices_ok = all(s.get("verdict") == "reussi" for s in summaries) and len(summaries) == len(targets_list(TRANCHE_DEFAULT, final))
    # la garde memoire n'a pas ete depassee : RSS (Mo) << garde (Go)
    garde_ok = all((s.get("rss_mo") is not None and s.get("garde_min_go") is not None
                    and float(s["rss_mo"]) / 1000.0 < float(s["garde_min_go"])) for s in summaries)
    if slices_ok and garde_ok and baisse >= 0.10 and guards_final_ok:
        verdict = "reussi"
    elif slices_ok and garde_ok and baisse >= 0.03 and guards_final_ok:
        verdict = "partiel"
    else:
        verdict = "echoue"
    criteres = {
        "baisse_val_loss_nat_par_jeton": round(baisse, 6),
        "baisse_val_loss_min_requise": 0.10,
        "baisse_val_loss_ok": bool(baisse >= 0.10),
        "seuil_partiel_baisse": 0.03,
        "ecart_gardes_v6_final_moins_baseline_bpc": guards,
        "gardes_v6_seuil_degradation_max_bpc": 0.02,
        "gardes_v6_ok": bool(guards_final_ok),
        "ecart_gardes_v6_max_par_tranche_bpc": max_slice_guard,
        "tranches_toutes_reussies": bool(slices_ok),
        "garde_memoire_non_depassee": bool(garde_ok),
    }
    return {"etape": 5, "verdict": verdict, "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "final_step": int(final), "criteres": criteres,
            "baseline": base, "final": fin, "tranches": summaries}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(WORK_DIR / "shards" / "frwiki_livres_100m"))
    ap.add_argument("--out", default=str(WORK_DIR / "phase1_100m"))
    ap.add_argument("--final", type=int, default=FINAL_DEFAULT)
    ap.add_argument("--tranche", type=int, default=TRANCHE_DEFAULT)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lambda-rec", type=float, default=0.1)
    ap.add_argument("--lambda-jepa", type=float, default=0.1)
    ap.add_argument("--checkpoint-every", type=int, default=25)
    ap.add_argument("--poll-seconds", type=float, default=5.0)
    ap.add_argument("--sans-git", action="store_true")
    args = ap.parse_args()
    if args.threads != 1:
        raise SystemExit("un seul thread est autorise")
    out = Path(args.out)
    if not out.is_absolute():
        out = (AGENT / out).resolve()
    corpus = Path(args.corpus)
    if not corpus.is_absolute():
        corpus = (AGENT / corpus).resolve()
    out.mkdir(parents=True, exist_ok=True)
    targets = targets_list(args.tranche, args.final)
    log(out, f"orchestrateur demarre : cibles={targets} corpus={corpus} out={out}")

    while True:
        cur = checkpoint_step(out)
        next_target = None
        for t in targets:
            if result_valid(out, t):
                continue
            next_target = t
            break
        if next_target is None:
            break
        idx = targets.index(next_target)
        slice_start = 0 if idx == 0 else targets[idx - 1]
        # Si un checkpoint est deja au-dela de la cible (cas anormal), on le signale.
        if cur > next_target:
            log(out, f"ERREUR : checkpoint {cur} > cible {next_target} sans resultat valide ; arret")
            return 3
        wait_free(out, args.poll_seconds)
        log(out, f"lancement tranche cible={next_target} slice_start={slice_start} checkpoint_actuel={cur}")
        cmd = [sys.executable, str(SRC / "phase1_train.py"),
               "--corpus", str(corpus), "--out", str(out),
               "--steps", str(next_target), "--slice-start", str(slice_start),
               "--slice-tag", str(next_target), "--etape", "5",
               "--threads", "1", "--seed", str(args.seed),
               "--lr", str(args.lr), "--weight-decay", str(args.weight_decay),
               "--lambda-rec", str(args.lambda_rec), "--lambda-jepa", str(args.lambda_jepa),
               "--checkpoint-every", str(args.checkpoint_every), "--eval-val"]
        log_path = out / f"tranche_{next_target}.log"
        t0 = time.time()
        with log_path.open("a", encoding="utf-8", newline="\n") as lf:
            lf.write("\n=== " + time.strftime("%Y-%m-%dT%H:%M:%S") + " " + " ".join(cmd) + "\n")
            lf.flush()
            rc = subprocess.run(cmd, cwd=str(BRANCH), stdout=lf, stderr=subprocess.STDOUT).returncode
        duree = round(time.time() - t0, 3)
        if rc != 0:
            log(out, f"tranche {next_target} : phase1_train code={rc} ; voir {log_path}")
            # Si le checkpoint a progresse mais que l'echec est apres (ex. evaluation),
            # une relance reprend ; on s'arrete pour ne pas enchainer a l'aveugle.
            return rc
        rp = out / f"resultat_{next_target}.json"
        if not rp.exists():
            log(out, f"tranche {next_target} : resultat manquant ; arret")
            return 4
        r = json.loads(rp.read_text(encoding="utf-8"))
        log(out, f"tranche {next_target} terminee en {duree}s (processus) ; verdict={r.get('verdict')} "
            f"s/pas={r.get('secondes_par_pas_moyenne')} val_bpc={r.get('val_bpc_full')} "
            f"test40={((r.get('test40') or {}).get('bpc'))} test_ext={((r.get('test_ext') or {}).get('bpc'))}")
        summaries = []
        for t in targets:
            p = out / f"resultat_{t}.json"
            if p.exists():
                try:
                    rr = json.loads(p.read_text(encoding="utf-8"))
                    if int(rr.get("steps", -1)) == t:
                        summaries.append(slice_summary(rr))
                except (OSError, ValueError):
                    pass
        atomic_write_json(MESURES / "etape5_tranches.json", {"etape": 5, "final": args.final,
                                                              "tranche": args.tranche,
                                                              "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                              "tranches": summaries})
        atomic_write_json(out / "tranches.json", {"tranches": summaries})
        is_final = (next_target == args.final)
        final_verdict = compute_final(out, summaries, args.final) if is_final else None
        update_rapport(summaries, final_verdict)
        if is_final:
            atomic_write_json(MESURES / "etape5_verdict.json", {**final_verdict,
                                                                 "final_verdict": final_verdict["verdict"]})
            # Copie lisible dans le rapport
            log(out, f"VERDICT ETAPE 5 : {final_verdict['verdict']} ; criteres={final_verdict['criteres']}")
        if not args.sans_git:
            files = [MESURES / f"etape5_tranche_{next_target}pas.json", MESURES / "etape5_tranches.json", RAPPORT]
            if is_final:
                files.append(MESURES / "etape5_verdict.json")
            msg = (f"Etape 5 : tranche {next_target}/{args.final} pas "
                   f"({len(summaries)}/{len(targets)} tranches) ; mesures et verdict={final_verdict['verdict'] if final_verdict else r.get('verdict')}")
            git_commit_push(out, files, msg)
    log(out, "toutes les tranches sont terminees")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
