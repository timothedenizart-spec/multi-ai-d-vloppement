"""Tableau markdown de tous les runs (runs/*.csv + runs/*.json).
Usage: python3 report.py > table.md"""
import csv, glob, json, os, re
HERE = os.path.dirname(os.path.abspath(__file__))

def vocab_of(tag):
    m = re.search(r"bpe(\d+)|word|bytes", tag)
    if not m: return 0
    if m.group(1): return int(m.group(1))
    return 4096 if m.group(0) == "word" else 256

def at(rows, sec):
    ck = [r for r in rows if float(r["cpu_s"]) <= 620]
    best = min(ck, key=lambda r: abs(float(r["cpu_s"]) - sec))
    return float(best["bpc"])

def main():
    print("| run | vocab | params | car/jeton | bpc 1min | bpc 3min | bpc 10min "
          "| bits/jeton | car/s | pas | cpu_s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for f in sorted(glob.glob(os.path.join(HERE, "runs", "*.csv"))):
        tag = os.path.basename(f)[:-4]
        rows = list(csv.DictReader(open(f)))
        if not rows: continue
        j = f.replace(".csv", ".json")
        meta = json.load(open(j)) if os.path.exists(j) else {}
        V = meta.get("vocab", vocab_of(tag))
        P = meta.get("params", 99072 + 128 * V)
        cpt = meta.get("chars_per_tok", 0)
        last = rows[-1]
        cps = float(last["chars_seen"]) / max(1e-9, float(last["cpu_s"]))
        print(f"| {tag} | {V} | {P} | {cpt if cpt else '—'} | {at(rows,60):.3f} | "
              f"{at(rows,180):.3f} | {at(rows,600):.3f} | "
              f"{float(last['bits_per_token']):.3f} | {cps:,.0f} | "
              f"{last['step']} | {last['cpu_s']} |")

if __name__ == "__main__":
    main()
