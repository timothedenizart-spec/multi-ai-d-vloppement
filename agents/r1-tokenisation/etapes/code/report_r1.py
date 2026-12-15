"""Rassemble les traces des cas R1 en tableaux (synthese.json + synthese.md)."""
import argparse
import json
import os


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fr(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


def mb(n):
    return fr((n or 0) / 1e6, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesures-dir", required=True)
    a = ap.parse_args()
    root = os.path.abspath(a.mesures_dir)
    cases = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "trace.jsonl")):
            continue
        rows = [json.loads(l) for l in open(os.path.join(d, "trace.jsonl"),
                                            encoding="utf-8") if l.strip()]
        ok = [r for r in rows if r.get("status") == "ok"]
        ref = load_json(os.path.join(d, "ref.json")) if os.path.exists(
            os.path.join(d, "ref.json")) else {}
        inv = load_json(os.path.join(d, "invariance.json")) if os.path.exists(
            os.path.join(d, "invariance.json")) else {}
        plan = load_json(os.path.join(d, "plan.json")) if os.path.exists(
            os.path.join(d, "plan.json")) else {}
        meta = plan.get("meta", {})
        peak_row = max(rows, key=lambda r: (r.get("child_peak_rss") or 0))
        wall = sum(r.get("wall_s", 0) for r in ok)
        comp = sum(r.get("compute_s") or 0 for r in ok)
        stages = []
        for r in rows:
            outs = r.get("outputs", [])
            out_bytes = sum(o.get("bytes", 0) for o in outs)
            stages.append({
                "stage_id": r["stage_id"], "status": r["status"],
                "wall_s": r.get("wall_s"), "compute_s": r.get("compute_s"),
                "child_peak_rss": r.get("child_peak_rss"),
                "rss_start": r.get("rss_start"), "rss_end": r.get("rss_end"),
                "alloc_bytes": r.get("alloc_bytes"),
                "input_bytes": r.get("input_bytes"),
                "output_bytes": out_bytes,
                "freed_bytes": r.get("freed_bytes", 0),
                "free_mem_before": r.get("free_mem_before"),
                "min_free_bytes": (r.get("metrics") or {}).get("min_free_bytes"),
                "free_bytes_before_disk": (r.get("metrics") or {}).get("free_bytes_before"),
                "guard_tripped": r.get("guard_tripped", False),
                "resumed": r.get("resumed", False),
                "note": r.get("note", ""),
            })
        case = {
            "name": name,
            "config": {"tok": f"bpe{meta.get('vocab_size')}",
                       "chars": meta.get("chars"), "tokchars": meta.get("tokchars"),
                       "packet_chars": meta.get("packet_chars"),
                       "n_packets": meta.get("n_packets")},
            "stages_total": len(rows), "stages_ok": len(ok),
            "staged": {
                "wall_total_s": wall, "compute_total_s": comp,
                "max_peak_rss_bytes": peak_row.get("child_peak_rss"),
                "peak_stage": peak_row["stage_id"],
                "max_alloc_bytes": max((r.get("alloc_bytes") or 0) for r in rows),
                "freed_bytes_total": sum(r.get("freed_bytes", 0) for r in rows),
            },
            "ref": {
                "wall_total_s": ref.get("wall_total_s"),
                "cpu_total_s": ref.get("cpu_total_s"),
                "import_wall_s": ref.get("import_wall_s"),
                "prep_wall_s": ref.get("prep_wall_s"),
                "bpe_wall_s": ref.get("bpe_wall_s"),
                "encode_wall_s": ref.get("encode_wall_s"),
                "peak_rss_bytes": ref.get("vmhwm_bytes"),
                "train_tokens": ref.get("train_tokens"),
                "valid_tokens": ref.get("valid_tokens"),
                "chars_per_tok": ref.get("chars_per_tok"),
            },
            "invariance_all_identical": inv.get("all_identical"),
            "stages": stages,
        }
        cases.append(case)
    guard = None
    gp = os.path.join(root, "guard_tests.json")
    if os.path.exists(gp):
        guard = load_json(gp)
    out = {"cases": cases, "guard_tests": guard}
    with open(os.path.join(root, "synthese.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    lines = []
    lines.append("# Synthese R1 par etapes (genere par report_r1.py)")
    lines.append("")
    lines.append("## Avant (execution normale, un processus) / apres (moteur par etapes)")
    lines.append("")
    lines.append("| cas | config | jetons train | avant pic RSS (Mo) | apres pic RSS (Mo) | "
                 "pic a l'etape | avant mur (s) | apres mur (s) | apres calcul (s) | identique au bit |")
    lines.append("|---|---|---:|---:|---:|---|---:|---:|---:|---|")
    for c in cases:
        ref, st, cfg = c["ref"], c["staged"], c["config"]
        lines.append(
            f"| {c['name']} | {cfg['tok']}, {cfg['chars']} car., tokchars {cfg['tokchars']}, "
            f"{cfg['n_packets']} paquet(s) | {ref['train_tokens']} | {mb(ref['peak_rss_bytes'])} | "
            f"{mb(st['max_peak_rss_bytes'])} | {st['peak_stage']} | {fr(ref['wall_total_s'])} | "
            f"{fr(st['wall_total_s'])} | {fr(st['compute_total_s'])} | "
            f"{'oui' if c['invariance_all_identical'] else 'NON'} |")
    lines.append("")
    lines.append("Note : pour `concat_train`, le moteur amont calcule `input_bytes` apres "
                 "avoir libere les paquets ; lire la colonne `libere (Mo)`.")
    lines.append("")
    lines.append("## Detail par etape")
    for c in cases:
        lines.append("")
        lines.append(f"### {c['name']} ({c['config']['tok']}, {c['config']['chars']} car.)")
        lines.append("")
        lines.append("| etape | statut | mur (s) | calcul (s) | pic RSS (Mo) | RSS fin (Mo) | "
                     "alloue (Mo) | entrees (Mo) | sorties (Mo) | libere (Mo) | disque libre avant (Go) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s in c["stages"]:
            lines.append(
                f"| {s['stage_id']} | {s['status']} | {fr(s['wall_s'] or 0, 3)} | "
                f"{fr(s['compute_s'] or 0, 3)} | {mb(s['child_peak_rss'])} | "
                f"{mb(s['rss_end'])} | {mb(s['alloc_bytes'])} | {mb(s['input_bytes'])} | "
                f"{mb(s['output_bytes'])} | {mb(s['freed_bytes'])} | "
                f"{('—' if s['free_bytes_before_disk'] is None else fr(s['free_bytes_before_disk'] / 1e9, 2))} |")
        r = c["ref"]
        lines.append("")
        lines.append(
            f"Temoin normal : mur {fr(r['wall_total_s'])} s (import compris), CPU {fr(r['cpu_total_s'])} s, "
            f"pic RSS {mb(r['peak_rss_bytes'])} Mo ; segments : import {fr(r['import_wall_s'])} s, "
            f"preparation {fr(r['prep_wall_s'])} s, BPE {fr(r['bpe_wall_s'])} s, "
            f"encodage {fr(r['encode_wall_s'])} s ; {r['train_tokens']} jetons train, "
            f"{r['valid_tokens']} validation, {fr(r['chars_per_tok'], 4)} car./jeton.")
    if guard:
        mg, dg = guard["memory_guard"], guard["disk_guard"]
        lines.append("")
        lines.append("## Gardes")
        lines.append("")
        lines.append(f"- Memoire (seuil de test {mb(mg['test_guard_bytes'])} Mo) : statut "
                     f"`{mg['status']}`, pic {mb(mg['child_peak_rss'])} Mo, tue par la garde "
                     f"= {mg['killed_by_guard']} ; seuil de production 5,80 Go (marge 0,41 Go sous "
                     f"6,21 Go, 0,24 Go sous l'OOM observe a 6,04 Go).")
        lines.append(f"- Disque (marge impossible 10^15 o) : statut `{dg['status']}`, "
                     f"sorties ecrites = {dg['outputs_exist']} ; message : "
                     f"`{(dg['error_head'] or '').splitlines()[0]}`.")
    with open(os.path.join(root, "synthese.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
