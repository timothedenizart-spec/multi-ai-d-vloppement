"""Agrege l'avancement et les resultats du palier 2 par 2 (sans torch).

Lit work/run_palier2 (trace.jsonl, steps.jsonl, eval.json) et ecrit :
  - mesures/progress_palier2.json : etat d'avancement (etapes, pas, temps, RSS)
  - mesures/resultats_palier2.json : deltas apparies contre le controle a
    budget egal (socle seul 1000 pas) et contre le controle statique (poids
    palier 1), avec moyenne, SE (ddof=1), graines gagnantes, t, p bilaterale.
  - mesures/resultats_palier2.md : tableaux lisibles.

Usage : python aggregate_palier2.py [--run-dir work/run_palier2]
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(ROOT, "work")
RUN_DEFAULT = os.path.join(WORK, "run_palier2")
MESURES = os.path.join(ROOT, "mesures")
PAIRS = ["socle+r1", "socle+r2", "socle+reseau", "socle+memoire", "socle+regles"]
SEEDS = [0, 1, 2]
BPC_KEYS = ["val_full_bpc", "test40_bpc", "test_large_bpc", "test_ext_bpc"]
LABELS = {
    "val_full_bpc": "val_full (bpc)",
    "test40_bpc": "test40 (bpc)",
    "test_large_bpc": "test elargi 24 827 j. (bpc)",
    "test_ext_bpc": "test externe 40 620 j. (bpc)",
}


def slug(pair: str) -> str:
    return pair.replace("+", "_")


def load_json(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_trace(run_dir: str) -> list[dict]:
    p = os.path.join(run_dir, "trace.jsonl")
    rows = []
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return rows


def latest_by_stage(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for r in rows:
        out[r.get("stage_id")] = r
    return out


def read_steps(path: str) -> list[dict]:
    rows = []
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return rows


def two_sided_t_p(t: float, df: int) -> float:
    if df <= 0 or not math.isfinite(t):
        return float("nan")
    try:
        from scipy import stats
        return float(2.0 * stats.t.sf(abs(t), df))
    except Exception:
        if df == 2:
            return float(1.0 - abs(t) / math.sqrt(2.0 + t * t))
        return float("nan")


def paired_stats(deltas: list[float], lower_is_better: bool = True) -> dict:
    n = len(deltas)
    if n == 0:
        return {"n": 0}
    mean = sum(deltas) / n
    out = {"n": n, "mean": mean, "deltas": list(deltas)}
    if n >= 2:
        var = sum((d - mean) ** 2 for d in deltas) / (n - 1)
        sd = math.sqrt(var)
        se = sd / math.sqrt(n)
        t = mean / se if se > 0 else float("inf") * (1 if mean > 0 else (-1 if mean < 0 else 0))
        p = two_sided_t_p(t, n - 1)
        wins = sum(1 for d in deltas if (d < 0 if lower_is_better else d > 0))
        out.update({
            "std": sd, "se": se, "t": t, "p_two_sided": p,
            "wins": wins, "win_rate": wins / n,
            "beats_2se": bool((mean <= -2.0 * se) if lower_is_better else (mean >= 2.0 * se)),
        })
    return out


def eval_path(run_dir: str, name: str) -> str:
    return os.path.join(run_dir, "ckpt", name, "eval.json")


def collect_progress(run_dir: str, trace: list[dict]) -> dict:
    latest = latest_by_stage(trace)
    ok_ids = [sid for sid, r in latest.items() if r.get("status") == "ok"]
    failed_ids = [sid for sid, r in latest.items() if r.get("status") not in ("ok",)]
    active = {}
    ck = os.path.join(run_dir, "ckpt")
    if os.path.isdir(ck):
        for sid in sorted(os.listdir(ck)):
            sp = os.path.join(ck, sid, "steps.jsonl")
            if os.path.exists(sp) and sid not in ok_ids:
                rows = read_steps(sp)
                if rows:
                    last = rows[-1]
                    active[sid] = {
                        "rows": len(rows),
                        "last_phase": last.get("phase"),
                        "last_global_step": last.get("global_step"),
                        "last_step_in_phase": last.get("step_in_phase"),
                        "last_ce": last.get("ce"), "last_kd": last.get("kd"),
                        "last_loss": last.get("loss"),
                        "elapsed_s_last": last.get("elapsed_s"),
                        "rss_gb_last": last.get("rss_gb"),
                    }
    peak = 0.0
    wall = 0.0
    for r in latest.values():
        if r.get("status") == "ok":
            peak = max(peak, float(r.get("child_peak_rss") or 0))
            wall += float(r.get("wall_s") or 0)
    return {
        "updated": datetime.datetime.now().isoformat(timespec="seconds"),
        "run_dir": run_dir,
        "stages_total": 69,
        "stages_ok": len(ok_ids),
        "stages_failed": failed_ids,
        "stages_ok_ids": sorted(ok_ids),
        "active_step_file": active,
        "completed_wall_s": wall,
        "max_child_peak_rss_bytes": peak,
        "max_child_peak_rss_gb": peak / 1e9 if peak else None,
        "trace_rows": len(trace),
    }


def collect_controls(run_dir: str) -> dict:
    out = {}
    for kind in ("budget_equal", "static"):
        per_seed = {}
        for s in SEEDS:
            if kind == "budget_equal":
                p = eval_path(run_dir, f"ctrl_budget_s{s}_eval")
            else:
                p = eval_path(run_dir, f"ctrl_s{s}_eval")
            obj = load_json(p)
            if obj:
                per_seed[str(s)] = obj
        out[kind] = per_seed
    return out


def compare_pair(run_dir: str, pair: str, controls: dict) -> dict:
    evals = {}
    gates = {}
    params = None
    for s in SEEDS:
        obj = load_json(eval_path(run_dir, f"{slug(pair)}_s{s}_eval"))
        if obj:
            evals[str(s)] = obj
            gates[str(s)] = obj.get("gates")
            params = obj.get("params", params)
    res = {
        "pair": pair, "eval_seeds": sorted(int(k) for k in evals),
        "complete_3seeds": len(evals) == 3,
        "params": params, "gates": gates, "metrics": {},
    }
    for key in BPC_KEYS:
        metric = {"pair_mean": None, "controls": {}}
        pair_vals = {s: evals[s].get(key) for s in evals}
        if pair_vals and all(v is not None for v in pair_vals.values()):
            metric["pair_mean"] = sum(pair_vals.values()) / len(pair_vals)
            metric["pair_values"] = pair_vals
        for kind in ("budget_equal", "static"):
            ctrl = controls.get(kind, {})
            seeds = sorted(set(evals) & set(ctrl))
            deltas, cv = [], []
            for s in seeds:
                pv = evals[s].get(key)
                cvv = ctrl[s].get(key)
                if pv is not None and cvv is not None:
                    deltas.append(float(pv) - float(cvv))
                    cv.append(float(cvv))
            entry = {"control_mean": (sum(cv) / len(cv)) if cv else None,
                     "paired": paired_stats(deltas, lower_is_better=True) if deltas else {"n": 0}}
            metric["controls"][kind] = entry
        res["metrics"][key] = metric
    # selection : aux_head du reseau ; controle statique/budget n'a pas de tete aux
    sel_vals = {s: evals[s].get("selection_acc") for s in evals
                if evals[s].get("selection_acc") is not None}
    sel_val = {s: evals[s].get("selection_val_acc") for s in evals
               if evals[s].get("selection_val_acc") is not None}
    if sel_vals:
        arr = list(sel_vals.values())
        res["selection"] = {
            "metric": "selection_acc (aux_head 10 classes, test elargi)",
            "values": sel_vals,
            "mean": sum(arr) / len(arr),
            "chance": 0.10,
            "delta_vs_chance": sum(arr) / len(arr) - 0.10,
            "threshold_plus_5pts_met": bool(sum(arr) / len(arr) >= 0.15),
            "val_selection_values": sel_val,
        }
    # verdict principal (test elargi) contre controle a budget egal
    m = res["metrics"].get("test_large_bpc", {})
    b = m.get("controls", {}).get("budget_equal", {}).get("paired", {})
    st = m.get("controls", {}).get("static", {}).get("paired", {})
    if b.get("n", 0) >= 3:
        res["verdict"] = {
            "primary_control": "budget_equal",
            "test_large_delta_mean": b.get("mean"),
            "test_large_se": b.get("se"),
            "test_large_wins": b.get("wins"),
            "test_large_t": b.get("t"),
            "test_large_p": b.get("p_two_sided"),
            "reussi": bool(b.get("beats_2se") and b.get("wins", 0) >= 3),
        }
        if res.get("selection"):
            res["verdict"]["selection_ok"] = res["selection"]["threshold_plus_5pts_met"]
    else:
        res["verdict"] = {"primary_control": "budget_equal", "status": "en attente des 3 graines"}
    return res


def write_markdown(out: dict, path: str) -> None:
    lines = []
    lines.append("# Palier 2 par 2 — resultats agreges (auto)")
    lines.append("")
    lines.append(f"Genere le {out['generated']} depuis `{out['run_dir']}`.")
    lines.append("")
    lines.append(f"- Etapes terminees : {out['progress']['stages_ok']}/{out['progress']['stages_total']}")
    lines.append(f"- Pic RSS max : {out['progress']['max_child_peak_rss_gb']} Go")
    lines.append("")
    lines.append("## Controles (bpc)")
    lines.append("")
    lines.append("| controle | graines | val_full | test40 | test elargi | test externe |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for kind, label in (("budget_equal", "socle seul 1000 pas (budget egal)"),
                        ("static", "socle seul poids palier 1 (statique)")):
        cs = out["controls"].get(kind, {})
        if not cs:
            continue
        vals = {}
        for k in BPC_KEYS:
            arr = [v.get(k) for v in cs.values() if v.get(k) is not None]
            vals[k] = f"{sum(arr)/len(arr):.6f}" if arr else "—"
        lines.append(f"| {label} | {len(cs)} | {vals['val_full_bpc']} | {vals['test40_bpc']} | "
                     f"{vals['test_large_bpc']} | {vals['test_ext_bpc']} |")
    lines.append("")
    lines.append("## Paires — ecart apparie contre controle a budget egal (negatif = mieux)")
    lines.append("")
    for pair in PAIRS:
        res = out["pairs"].get(pair, {})
        lines.append(f"### {pair} (graines evaluees : {res.get('eval_seeds', [])})")
        lines.append("")
        lines.append("| metrique | paire | controle | delta moyen | SE | gagnantes | t | p | seuil 2 SE |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for k in BPC_KEYS:
            m = res.get("metrics", {}).get(k, {})
            pe = m.get("pair_mean")
            ce = m.get("controls", {}).get("budget_equal", {})
            pr = ce.get("paired", {})
            if pe is None or not pr.get("n"):
                lines.append(f"| {LABELS[k]} | — | — | — | — | — | — | — | en attente |")
                continue
            def fmt(x):
                return "—" if x is None else f"{x:.6f}"
            lines.append(
                f"| {LABELS[k]} | {fmt(pe)} | {fmt(ce.get('control_mean'))} | "
                f"{pr.get('mean', 0):+.6f} | {pr.get('se', 0):.6f} | "
                f"{pr.get('wins', 0)}/{pr.get('n', 0)} | {pr.get('t', 0):+.2f} | "
                f"{pr.get('p_two_sided', float('nan')):.4f} | "
                f"{'oui' if pr.get('beats_2se') else 'non'} |")
        if res.get("selection"):
            s = res["selection"]
            lines.append("")
            lines.append(f"Selection (test elargi) : moyenne {s['mean']:.4f} "
                         f"(hasard 0,10 ; +5 pts atteint : {s['threshold_plus_5pts_met']}).")
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=RUN_DEFAULT)
    ap.add_argument("--mesures-dir", default=MESURES)
    a = ap.parse_args()
    run_dir = os.path.abspath(a.run_dir)
    os.makedirs(a.mesures_dir, exist_ok=True)
    trace = load_trace(run_dir)
    progress = collect_progress(run_dir, trace)
    controls = collect_controls(run_dir)
    pairs = {p: compare_pair(run_dir, p, controls) for p in PAIRS}
    out = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "run_dir": run_dir,
        "progress": progress,
        "controls": controls,
        "pairs": pairs,
    }
    def dump(path, obj):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    dump(os.path.join(a.mesures_dir, "progress_palier2.json"), progress)
    dump(os.path.join(a.mesures_dir, "resultats_palier2.json"), out)
    write_markdown(out, os.path.join(a.mesures_dir, "resultats_palier2.md"))
    print(json.dumps({
        "stages_ok": progress["stages_ok"], "stages_total": progress["stages_total"],
        "active": progress["active_step_file"],
        "controls_budget_equal_seeds": sorted(controls["budget_equal"].keys()),
        "controls_static_seeds": sorted(controls["static"].keys()),
        "pairs_eval_seeds": {p: res["eval_seeds"] for p, res in pairs.items()},
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
