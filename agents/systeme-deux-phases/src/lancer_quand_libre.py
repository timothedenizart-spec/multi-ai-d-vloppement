"""Attend que la machine soit libre puis lance la commande fournie.

Usage :
  python agents/systeme-deux-phases/src/lancer_quand_libre.py [--poll-seconds 5] [--max-wait-minutes 180] -- <script> [args...]

Attend la disparition de tout processus Python lourd (RSS > 150 Mo) ou du
chantier Wikipedia (boucle_modele.py, lancer_boucle_5.py, chemin wiki-couches).
Verifie aussi que la garde memoire dynamique vaut au moins 1,5 Go. Ensuite
lance la commande dans la racine de la branche, avec la sortie dans le journal
du processus courant.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve()
BRANCH = HERE.parents[3]
sys.path.insert(0, str(HERE.parent))
from systeme_common import garde_memoire  # noqa: E402


def python_processes() -> list[dict]:
    out = []
    for p in psutil.process_iter(["pid", "name", "memory_info", "cmdline"]):
        try:
            info = p.info
            if not info["name"] or "python" not in info["name"].lower():
                continue
            if int(info["pid"]) == os.getpid():
                continue
            mem = info["memory_info"]
            rss_mb = round((mem.rss if mem else 0) / 1024 ** 2, 1)
            cmd = " ".join(info["cmdline"] or [])
            out.append({"pid": int(info["pid"]), "rss_mb": rss_mb, "cmd": cmd,
                        "self_script": "lancer_quand_libre.py" in cmd,
                        "wiki": ("boucle_modele.py" in cmd or "lancer_boucle_5.py" in cmd
                                 or "wiki-couches" in cmd),
                        "heavy": rss_mb > 150.0})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return out


def busy_processes() -> list[dict]:
    out = []
    for p in python_processes():
        if p["self_script"]:
            continue
        if p["wiki"] or p["heavy"]:
            out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poll-seconds", type=float, default=5.0)
    ap.add_argument("--max-wait-minutes", type=float, default=180.0)
    args, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    if not rest:
        raise SystemExit("commande manquante apres --")
    cmd = [sys.executable] + rest
    print(f"[attente] debut {time.strftime('%Y-%m-%dT%H:%M:%S')} ; commande: {cmd}", flush=True)
    t0 = time.time()
    free_polls = 0
    last_report = 0.0
    while True:
        elapsed = time.time() - t0
        if elapsed > args.max_wait_minutes * 60:
            print(f"[attente] delai max depasse ({args.max_wait_minutes} min) ; commande non lancee", flush=True)
            return 2
        guard = garde_memoire()
        busy = busy_processes()
        if busy:
            free_polls = 0
            if time.time() - last_report >= 30 or last_report == 0.0:
                parts = [f"PID {p['pid']} {p['rss_mb']} Mo {p['cmd'][-80:]}" for p in busy]
                print(f"[attente] {time.strftime('%H:%M:%S')} garde={guard['garde_go']} Go ; occupe: {' | '.join(parts)}", flush=True)
                last_report = time.time()
        elif guard["garde_octets"] < 1_500_000_000:
            free_polls = 0
            if time.time() - last_report >= 30 or last_report == 0.0:
                print(f"[attente] {time.strftime('%H:%M:%S')} machine libre mais garde trop basse: {guard['garde_go']} Go", flush=True)
                last_report = time.time()
        else:
            free_polls += 1
            print(f"[attente] {time.strftime('%H:%M:%S')} libre (controle {free_polls}/2), garde={guard['garde_go']} Go", flush=True)
            if free_polls >= 2:
                break
        time.sleep(max(1.0, args.poll_seconds))
    print(f"[lancement] {time.strftime('%Y-%m-%dT%H:%M:%S')} {cmd}", flush=True)
    rc = subprocess.run(cmd, cwd=str(BRANCH)).returncode
    print(f"[fin] {time.strftime('%Y-%m-%dT%H:%M:%S')} code={rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
