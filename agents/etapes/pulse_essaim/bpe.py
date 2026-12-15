"""BPE 1024 entraine sur le corpus (vraies fusions, pas de simulation).

Predecoupage : mots avec espace initial, nombres, ponctuation, espaces.
Vocabulaire de base = caracteres du corpus (ids 0..B-1) ; la fusion d'indice r
recupere l'id B + r et le texte concatene des deux symboles fusionnes.
L'etat (mots types deja fusionnes + frequences + fusions) est sauvegarde en
checkpoint entre les blocs de fusions.
"""
import heapq
import pickle
import re
from collections import Counter, defaultdict

WORD_RE = re.compile(r" ?[A-Za-zÀ-ÖØ-öø-ÿ]+| ?[0-9]+| ?[^\sA-Za-zÀ-ÖØ-öø-ÿ0-9]|\s+")


def pretokenize(text):
    return WORD_RE.findall(text)


def count_words(text):
    return Counter(pretokenize(text))


def base_vocab_of(text):
    return sorted(set(text))


def _vocab_strings(base_vocab, merges):
    id2s = list(base_vocab)
    for a, b in merges:
        id2s.append(id2s[a] + id2s[b])
    return id2s


def _build_index(words, freqs):
    pair_counts = Counter()
    pair_words = defaultdict(set)
    for i, (w, f) in enumerate(zip(words, freqs)):
        for p in zip(w, w[1:]):
            pair_counts[p] += f
            pair_words[p].add(i)
    heap = [(-c, p[0], p[1]) for p, c in pair_counts.items()]
    heapq.heapify(heap)
    return pair_counts, pair_words, heap


def initial_state(word_counts, base_vocab):
    c2i = {c: i for i, c in enumerate(base_vocab)}
    words = []
    freqs = []
    for w, f in word_counts.items():
        words.append(tuple(c2i[ch] for ch in w))
        freqs.append(int(f))
    return {"base_vocab": list(base_vocab), "merges": [], "words": words, "freqs": freqs}


def train_merges(state, n_merges, progress=None):
    """Effectue n_merges fusions a partir de state ; renvoie un nouvel etat."""
    base_vocab = state["base_vocab"]
    words = list(state["words"])
    freqs = list(state["freqs"])
    merges = list(state["merges"])
    vocab = _vocab_strings(base_vocab, merges)
    vocab_ids = {s: i for i, s in enumerate(vocab)}
    # securite : les ids de words doivent correspondre au vocabulaire courant
    pair_counts, pair_words, heap = _build_index(words, freqs)
    new_merges = []
    for step in range(n_merges):
        a = b = None
        while heap:
            negc, pa, pb = heapq.heappop(heap)
            c = pair_counts.get((pa, pb), 0)
            if c <= 0:
                continue
            if -negc != c:
                heapq.heappush(heap, (-c, pa, pb))
                continue
            a, b = pa, pb
            break
        if a is None:
            break
        new_id = len(vocab)
        assert new_id == len(base_vocab) + len(merges)
        vocab.append(vocab[a] + vocab[b])
        merges.append((a, b))
        new_merges.append((a, b, new_id))
        affected = pair_words.pop((a, b), set())
        pair_counts.pop((a, b), None)
        for idx in affected:
            w = words[idx]
            has = False
            for k in range(len(w) - 1):
                if w[k] == a and w[k + 1] == b:
                    has = True
                    break
            if not has:
                continue
            f = freqs[idx]
            for p in zip(w, w[1:]):
                if p == (a, b):
                    continue
                c2 = pair_counts.get(p, 0) - f
                if c2 > 0:
                    pair_counts[p] = c2
                else:
                    pair_counts.pop(p, None)
            nw = []
            i = 0
            L = len(w)
            while i < L:
                if i < L - 1 and w[i] == a and w[i + 1] == b:
                    nw.append(new_id)
                    i += 2
                else:
                    nw.append(w[i])
                    i += 1
            nw = tuple(nw)
            words[idx] = nw
            for p in zip(nw, nw[1:]):
                c2 = pair_counts.get(p, 0) + f
                pair_counts[p] = c2
                pair_words[p].add(idx)
                heapq.heappush(heap, (-c2, p[0], p[1]))
        if len(heap) > 2 * len(pair_counts) + 200000:
            heap = [(-c, p[0], p[1]) for p, c in pair_counts.items()]
            heapq.heapify(heap)
        if progress and (step + 1) % 100 == 0:
            progress(step + 1)
    return {"base_vocab": base_vocab, "merges": merges, "words": words,
            "freqs": freqs, "new_merges": new_merges}


class Encoder:
    def __init__(self, base_vocab, merges):
        self.base_vocab = list(base_vocab)
        self.merges = list(merges)
        self.vocab = _vocab_strings(self.base_vocab, self.merges)
        self.ranks = {(a, b): r for r, (a, b) in enumerate(self.merges)}
        self.c2i = {c: i for i, c in enumerate(self.base_vocab)}
        self.cache = {}

    def encode_word(self, w):
        r = self.cache.get(w)
        if r is not None:
            return r
        sym = [self.c2i[c] for c in w]
        while len(sym) > 1:
            best_rank = None
            best_pos = -1
            for i in range(len(sym) - 1):
                rk = self.ranks.get((sym[i], sym[i + 1]))
                if rk is not None and (best_rank is None or rk < best_rank):
                    best_rank = rk
                    best_pos = i
            if best_rank is None:
                break
            nid = len(self.base_vocab) + best_rank
            sym = sym[:best_pos] + [nid] + sym[best_pos + 2:]
        r = tuple(sym)
        self.cache[w] = r
        return r

    def encode(self, text, max_tokens=None):
        out = []
        for w in pretokenize(text):
            out.extend(self.encode_word(w))
            if max_tokens is not None and len(out) >= max_tokens:
                return out[:max_tokens]
        return out

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)


def state_to_bytes(state):
    return pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)


def state_from_bytes(b):
    return pickle.loads(b)
