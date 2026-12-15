"""Moyenne et etendue sur les graines, pour les runs ALLES AU BOUT (>= 599 s CPU).
Usage: python3 seeds.py [filtre]"""
import csv, glob, os, re, statistics as st, sys

filt = sys.argv[1] if len(sys.argv) > 1 else ""
rows = []
for f in sorted(glob.glob("runs/*.csv")):
    tag = os.path.basename(f)[:-4]
    m = re.match(r"(.*)_s(\d)$", tag)
    if not m or filt not in tag:
        continue
    base, seed = m.group(1), int(m.group(2))
    rs = list(csv.DictReader(open(f)))
    if not rs:
        continue
    cpu = float(rs[-1]["cpu_s"])
    if cpu < 599:
        print(f"  (partiel, ignore : {tag} a {cpu:.0f} s)")
        continue
    b3 = min(rs, key=lambda r: abs(float(r["cpu_s"]) - 180))
    rows.append((base, seed, float(rs[-1]["bpc"]), float(b3["bpc"]),
                 int(rs[-1]["step"]), float(rs[-1]["chars_seen"]), cpu))
print("| serie | graines | bpc 10min moyen | etendue | bpc 3min moyen | etendue | pas | car/s |")
print("|---|---|---|---|---|---|---|---|")
for base in sorted({r[0] for r in rows}):
    v = [r for r in rows if r[0] == base]
    fin = [x[2] for x in v]; tr = [x[3] for x in v]
    cps = st.mean([x[5] / max(1, x[6]) for x in v])
    print(f"| {base} | {len(v)} | {st.mean(fin):.3f} | [{min(fin):.3f} ; {max(fin):.3f}]"
          f" | {st.mean(tr):.3f} | [{min(tr):.3f} ; {max(tr):.3f}] | "
          f"{int(st.mean([x[4] for x in v]))} | {cps:,.0f} |")
