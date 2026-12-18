"""Second script d'attente : lance Wikipedia apres la fin complete de la chaine AXONE.

Attend que la chaine AXONE soit finie :
- aucun processus chain_axone_ablations.py / train_arms.py / palier2 actif ;
- chain_axone/chain_state.json a l'etat "complete" avec aggregate_rc == 0.
Si la chaine AXONE a echoue (failed / aggregate_failed), il s'arrete en etat
bloque sans lancer Wikipedia.

Ensuite il fait le preflight Wikipedia (fichier de questions, poids v6) :
- si un prerequis manque, il ecrit un etat « bloque » clair et ne lance rien ;
- sinon il lance src/run_wiki.py (un seul calcul lourd).

Logs : pulse-essaim-axone-couche/work/logs/chain_wikipedia/
  chain.out.log / chain.err.log / chain_state.json / chain_trace.jsonl
  stdout_wiki.log
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

ROOT = Path(__file__).resolve().parent
WORKSPACE = Path(__file__).resolve().parents[3]
AXONE_WORK = WORKSPACE / "pulse-essaim-axone-couche" / "work"
AXONE_LOGS = AXONE_WORK / "logs" / "chain_axone"
AXONE_STATE = AXONE_LOGS / "chain_state.json"
WIKI_WORK = WORKSPACE / "wiki-work"
QUESTIONS = WIKI_WORK / "questions.csv"
LOGS = AXONE_WORK / "logs" / "chain_wikipedia"
STATE = LOGS / "chain_state.json"
TRACE = LOGS / "chain_trace.jsonl"
MARKERS = ("chain_axone_ablations.py", "launch_chain_axone", "train_arms.py",
           "run_palier2.py", "supervise_palier2.py")
POLL_S = 60


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[chain-wikipedia {now()}] {msg}", flush=True)


def write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def append_trace(row: dict) -> None:
    TRACE.parent.mkdir(parents=True, exist_ok=True)
    with TRACE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def heavy_active() -> list[dict]:
    if psutil is None:
        raise RuntimeError("psutil requis pour verifier les processus actifs")
    me = os.getpid()
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["pid"] == me:
                continue
            name = (p.info.get("name") or "").lower()
            cmd = " ".join(p.info.get("cmdline") or [])
            if "python" not in name and "python" not in cmd.lower():
                continue
            if any(m in cmd for m in MARKERS):
                out.append({"pid": p.info["pid"], "cmd": cmd[:200]})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def read_axone_state() -> dict:
    try:
        return json.loads(AXONE_STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def wait_axone_done() -> tuple[bool, str]:
    announced = False
    while True:
        st = read_axone_state()
        state = st.get("state", "absent")
        active = heavy_active()
        if state in ("failed", "aggregate_failed"):
            return False, f"chaine AXONE en echec (state={state})"
        if state == "complete" and st.get("aggregate_rc") == 0 and not active:
            log("chaine AXONE terminee (complete, aggregate_rc=0, aucun processus actif)")
            return True, "ok"
        if not announced:
            log(f"attente de la chaine AXONE : state={state}, processus actifs={len(active)}")
            write_json_atomic(STATE, {"updated": now(), "state": "waiting_axone",
                                      "axone_state": state, "axone_active": len(active)})
            announced = True
        time.sleep(POLL_S)


def preflight() -> list[str]:
    reasons = []
    if not QUESTIONS.exists():
        reasons.append(
            f"fichier de questions de test absent : {QUESTIONS} (colonnes attendues : question). "
            "Le plan exige des questions de test dont la reponse est dans les pages recuperees ; "
            "aucun jeu de questions n'existe dans le depot.")
    for s in (0,):
        w = AXONE_WORK / "full" / f"ref_v6_s{s}.pt"
        if not w.exists():
            reasons.append(f"poids de reference v6 (d) absent : {w}")
    if heavy_active():
        reasons.append("un autre entrainement lourd est encore actif")
    return reasons


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    log(f"demarrage ; etat AXONE={AXONE_STATE} ; logs={LOGS}")
    ok, why = wait_axone_done()
    if not ok:
        log(f"BLOQUE : {why} ; Wikipedia non lance")
        write_json_atomic(STATE, {"updated": now(), "state": "blocked_axone_failed",
                                  "reason": why})
        return 1
    reasons = preflight()
    if reasons:
        log("BLOQUE : prerequis Wikipedia manquants, rien n'est lance")
        for r in reasons:
            log("  - " + r)
        write_json_atomic(STATE, {"updated": now(), "state": "blocked_missing_prerequisites",
                                  "reasons": reasons})
        append_trace({"ts": now(), "status": "blocked", "reasons": reasons})
        return 3
    cmd = [sys.executable, "-u", str(ROOT / "src" / "run_wiki.py"),
           "--questions", str(QUESTIONS), "--seeds", "0"]
    out_log = LOGS / "stdout_wiki.log"
    write_json_atomic(STATE, {"updated": now(), "state": "running_wikipedia",
                              "cmd": " ".join(cmd)})
    log("lance Wikipedia : " + " ".join(cmd))
    t0 = time.time()
    with out_log.open("a", encoding="utf-8") as fh:
        fh.write(f"\n=== {now()} {' '.join(cmd)} ===\n")
        fh.flush()
        rc = subprocess.call(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    wall = round(time.time() - t0, 1)
    status = "complete" if rc == 0 else f"failed_rc{rc}"
    append_trace({"ts": now(), "status": status, "rc": rc, "wall_s": wall})
    log(f"Wikipedia rc={rc} wall={wall}s log={out_log}")
    write_json_atomic(STATE, {"updated": now(), "state": status, "rc": rc,
                              "wall_s": wall, "log": str(out_log)})
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
