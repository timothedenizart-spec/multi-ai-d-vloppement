"""Frozen linear probe on LM hidden states: part-of-speech class of a word.

Labels come from a rule-based tagger (documented as noisy). The same tagger is
used for every arm, and the majority-class baseline is reported next to accuracy.
"""

import numpy as np
import torch
import torch.nn.functional as F

CLASSES = ["DET", "PREP", "PRON", "VERB", "OTHER"]

DET = set(
    """le la les l un une des du ce cet cette ces mon ma mes ton ta tes son sa ses
    notre nos votre vos leur leurs au aux quel quelle quels quelles chaque plusieurs
    certains certaines aucun aucune""".split()
)
PREP = set(
    """de d à a dans par pour sur sous avec sans chez en vers entre depuis pendant
    après avant contre malgré selon devant derrière outre parmi près loin jusque
    lorsqu """.split()
)
PRON = set(
    """il elle ils elles je j tu nous vous on se s me moi te toi lui leur y qui que
    qu quoi dont où celui celle ceux celles ceci cela ça rien personne chacun
    chacune eux elles-mêmes lui-même""".split()
)
AUX = set("""est sont était étaient a ai as ont avait avaient fut furent être avoir
    fait fit va vont aller vais vas allait avaient sera seront serait étaient""".split())
VERB_SUFFIX = (
    "ait", "aient", "ais", "aient", "é", "ée", "és", "ées", "ez", "er", "ir",
    "ons", "iez", "ant", "èrent", "rait", "ront", "rais", "iez", "îmes", "it",
)


def tag_word(w, prev="", nxt=""):
    lw = w.lower()
    if lw in DET:
        return "DET"
    if lw in PRON:
        return "PRON"
    if lw in PREP:
        return "PREP"
    if lw in AUX:
        return "VERB"
    if len(lw) > 2 and lw.endswith(VERB_SUFFIX):
        return "VERB"
    return "OTHER"


def tag_words(words):
    out = []
    for i, w in enumerate(words):
        prev = words[i - 1] if i > 0 else ""
        nxt = words[i + 1] if i + 1 < len(words) else ""
        out.append(tag_word(w, prev, nxt))
    return out


def word_entries(ids, words):
    """Group subtokens into word entries: (start, end, word)."""
    entries = []
    i = 0
    n = len(ids)
    while i < n:
        if words[i] is not None:
            j = i
            while j + 1 < n and words[j + 1] == words[i]:
                j += 1
            entries.append((i, j, words[i]))
            i = j + 1
        else:
            i += 1
    return entries


@torch.no_grad()
def extract_features(text, tok, model, ctx=128, max_words=6000, device="cpu"):
    """Hidden states at the last subtoken of each word, with POS class labels."""
    ids, words = tok.encode_with_words(text)
    entries = word_entries(ids, words)
    labels = tag_words([e[2] for e in entries])
    feats, ys = [], []
    n_win = 0
    for start in range(0, len(ids) - ctx - 1, ctx):
        win = np.asarray(ids[start : start + ctx], dtype=np.int64)
        # skip windows with no labelled word inside
        inside = [k for k, (s, e, _) in enumerate(entries) if start <= e < start + ctx]
        if not inside:
            continue
        x = torch.as_tensor(win, dtype=torch.long, device=device).unsqueeze(0)
        _, h = model(x, return_hidden=True)
        h = h[0].cpu().numpy()
        for k in inside:
            s, e, _ = entries[k]
            pos = e - start
            if pos < 1:  # need at least one token of left context
                continue
            feats.append(h[pos])
            ys.append(CLASSES.index(labels[k]))
        n_win += 1
        if len(feats) >= max_words:
            break
    if not feats:
        return np.zeros((0, model.d_model)), np.zeros((0,), dtype=np.int64)
    return np.stack(feats), np.asarray(ys, dtype=np.int64)


def run_probe(X, y, train_frac=0.7, steps=300, lr=0.05, seed=0, device="cpu"):
    """Linear softmax probe, chronological split. Returns accuracy dict."""
    if len(y) < 200:
        return {"probe_acc": float("nan"), "probe_majority": float("nan"), "probe_n": int(len(y))}
    cut = int(train_frac * len(y))
    Xtr, ytr = X[:cut], y[:cut]
    Xte, yte = X[cut:], y[cut:]
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-6
    Xtr = torch.as_tensor((Xtr - mu) / sd, dtype=torch.float32, device=device)
    Xte = torch.as_tensor((Xte - mu) / sd, dtype=torch.float32, device=device)
    ytr = torch.as_tensor(ytr, dtype=torch.long, device=device)
    yte = torch.as_tensor(yte, dtype=torch.long, device=device)
    torch.manual_seed(seed)
    clf = torch.nn.Linear(Xtr.shape[1], len(CLASSES)).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=lr, weight_decay=1e-3)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(clf(Xtr), ytr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = (clf(Xte).argmax(-1) == yte).float().mean().item()
    counts = np.bincount(yte.cpu().numpy(), minlength=len(CLASSES))
    majority = counts.max() / counts.sum()
    support = {
        f"probe_n_{c}": int(counts[i]) for i, c in enumerate(CLASSES)
    }
    return {
        "probe_acc": float(acc),
        "probe_majority": float(majority),
        "probe_n": int(len(y)),
        **support,
    }
