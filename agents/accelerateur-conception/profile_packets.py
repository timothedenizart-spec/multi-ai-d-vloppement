"""Profil cProfile du moteur de référence et de l'accélérateur (décomposition).

Le profil ajoute une surcharge ; il sert à expliquer où passe le temps, pas à
remplacer les mesures de bench_packets.py. Sortie : mesures/profile.json.

Usage : python profile_packets.py
"""
from __future__ import annotations

import cProfile
import hashlib
import io
import json
import os
import pstats
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from accel import AcceleratedPacketEngine, AccelConfig, resources_nt  # noqa: E402
from accel.baseline_loader import load_baseline_engine  # noqa: E402


def ub(u) -> bytes:
    return hashlib.sha256(str(u).encode("utf-8")).digest()


def concat_units(units) -> bytes:
    return b"".join(ub(u) for u in units)


def profile_run(tag: str, cls, cfg, units, psize: int) -> dict:
    tmp = tempfile.mkdtemp(prefix=f"prof_{tag}_")
    try:
        eng = cls(os.path.join(tmp, "w"), cfg)
        pr = cProfile.Profile()
        pr.enable()
        eng.run("p", units, concat_units, 512, keep_parts=True, log_events=False)
        pr.disable()
        eng.close()
        st = pstats.Stats(pr)
        out = {
            "tag": tag, "packet_size": psize, "units": len(units),
            "total_seconds_profiled": st.total_tt,
            "functions": [],
        }
        stats = []
        for func, (cc, nc, tt, ct, callers) in st.stats.items():
            stats.append((tt, ct, nc, func))
        stats.sort(reverse=True)
        for tt, ct, nc, func in stats[:20]:
            out["functions"].append({
                "function": f"{func[0]}:{func[2]}({func[1]})" if isinstance(func, tuple) else str(func),
                "ncalls": nc, "tottime": tt, "cumtime": ct,
            })
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    resources_nt.lower_priority()
    bl = load_baseline_engine()
    results = []
    micro = [f"unite-{i:04d}" for i in range(600)]
    results.append(profile_run("baseline_micro200", bl.PacketEngine,
                               bl.EngineConfig(max_packet_units=1), micro, 1))
    results.append(profile_run("accel_micro200", AcceleratedPacketEngine,
                               AccelConfig(max_packet_units=1), micro, 1))
    rng = range(0, 4096)
    results.append(profile_run("baseline_range_ps64", bl.PacketEngine,
                               bl.EngineConfig(max_packet_units=64), rng, 64))
    results.append(profile_run("accel_range_ps64", AcceleratedPacketEngine,
                               AccelConfig(max_packet_units=64), rng, 64))
    out_path = HERE / "mesures" / "profile.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in results:
        print(f"== {r['tag']} total={r['total_seconds_profiled']:.3f}s")
        for fn in r["functions"][:8]:
            print(f"   {fn['function']}: tt={fn['tottime']:.4f} ct={fn['cumtime']:.4f} n={fn['ncalls']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
