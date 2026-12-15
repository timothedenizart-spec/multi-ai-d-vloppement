"""Ce que le decoupage en mots ne modelise pas : couverture, <unk>, casse."""
import csv, re, tokexp as T
pat = r"\w+(?:['’]\w+)?|[^\s\w]"
tr, vt = T.raw_train_text(1_000_000), T.valid_text()
cnt = {}
for w in re.findall(pat, tr.lower()):
    cnt[w] = cnt.get(w, 0) + 1
top = set(w for w, _ in sorted(cnt.items(), key=lambda kv: -kv[1])[:4095])
toks = re.findall(pat, tr)
vtoks = re.findall(pat, vt.lower())
unk = [t for t in vtoks if t not in top]
rows = [dict(decoupage="word4096", vocab=4096,
             couverture_train=round(sum(map(len, toks)) / len(tr), 4),
             couverture_valid=round(sum(map(len, vtoks)) / len(vt), 4),
             espace_pct=round(100 * vt.count(" ") / len(vt), 2),
             unk_pct=round(100 * len(unk) / len(vtoks), 2),
             chars_dans_unk=round(sum(map(len, unk)) / len(vt), 4))]
with open("dedup/word_stats.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(rows[0])
