from types import SimpleNamespace

import torch

from experiments.e19_autopsy import bits, prose_prefixes, rank_of


def test_rank_of_true_token():
    prob = torch.tensor([0.5, 0.3, 0.2])
    assert rank_of(prob, 0) == 1
    assert rank_of(prob, 1) == 2
    assert rank_of(prob, 2) == 3


def test_bits_of_uniform_two_symbols():
    prob = torch.tensor([0.5, 0.5])
    assert abs(bits(prob) - 1.0) < 1e-9


def test_prose_filter_rejects_a_cast_list():
    corpus = SimpleNamespace(
        val=(
            "anselme harpagon elise mariane frosine valere un commissaire, "
            "deux valets et trois enfants. "
            "il etait une fois un roi, qui avait trois filles et un grand "
            "chateau au bord de la riviere."
        )
    )
    rows = prose_prefixes(corpus, 1)
    assert rows[0]["prompt"].startswith("il etait")
    assert rows[0]["next_words"][:2] == ["un", "roi"]
