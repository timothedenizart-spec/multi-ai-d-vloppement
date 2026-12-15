"""Small word-level BPE. Trains on word types with a pair->words index (fast enough in pure python)."""
import re
from collections import Counter

PRETOK = re.compile(r"\s+|\w+|[^\w\s]")


def pretokenize(text):
    return PRETOK.findall(text)


def train_bpe(text, n_merges=1024):
    words = Counter(pretokenize(text))
    # keep only word types seen at least twice for merge counting; all others still encoded
    types = list(words.keys())
    seqs = [list(t.encode("utf-8")) for t in types]
    freqs = [words[t] for t in types]
    alphabet = sorted({b for s in seqs for b in s})
    tok2id = {bytes([b]): i for i, b in enumerate(alphabet)}
    merges = []
    ids_of = list(seqs)
    for _ in range(n_merges):
        pair_count = Counter()
        pair_words = {}
        for wi, s in enumerate(ids_of):
            f = freqs[wi]
            for i in range(len(s) - 1):
                p = (s[i], s[i + 1])
                pair_count[p] += f
                if p in pair_words:
                    pair_words[p].add(wi)
                else:
                    pair_words[p] = {wi}
        if not pair_count:
            break
        best = max(pair_count.items(), key=lambda kv: (kv[1], kv[0]))[0]
        new_id = len(alphabet) + len(merges)
        merges.append(best)
        for wi in pair_words[best]:
            s = ids_of[wi]
            out = []
            i = 0
            while i < len(s):
                if i < len(s) - 1 and s[i] == best[0] and s[i + 1] == best[1]:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(s[i])
                    i += 1
            ids_of[wi] = out
    return {"alphabet": alphabet, "merges": merges, "cache": dict(zip(types, ids_of))}


def _encode_word(word, tok2id, merges):
    s = list(word.encode("utf-8"))
    for new_id, (a, b) in enumerate(merges):
        out = []
        i = 0
        while i < len(s):
            if i < len(s) - 1 and s[i] == a and s[i + 1] == b:
                out.append(len(tok2id) if False else new_id)
                i += 2
            else:
                out.append(s[i])
                i += 1
        s = out
    return s


def encode(text, tok, cache=None):
    """Tokenize text. token id = alphabet id for single bytes, (n_alphabet + merge rank) for merges."""
    n_alpha = len(tok["alphabet"])
    byte2id = {b: i for i, b in enumerate(tok["alphabet"])}
    merges = tok["merges"]

    def enc_word(w):
        s = list(w.encode("utf-8"))
        for rank, (a, b) in enumerate(merges):
            if len(s) < 2:
                break
            out = []
            i = 0
            while i < len(s):
                if i < len(s) - 1 and s[i] == a and s[i + 1] == b:
                    out.append(n_alpha + rank)
                    i += 2
                else:
                    out.append(s[i])
                    i += 1
            s = out
        return [x if x >= n_alpha else byte2id[x] for x in s]

    mem = cache if cache is not None else {}
    ids = []
    for w in pretokenize(text):
        v = mem.get(w)
        if v is None:
            v = enc_word(w)
            mem[w] = v
        ids.extend(v)
    return ids


def vocab_size(tok):
    return len(tok["alphabet"]) + len(tok["merges"])
