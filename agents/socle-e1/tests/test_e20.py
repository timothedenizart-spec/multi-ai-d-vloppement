from types import SimpleNamespace

from experiments.e20_data import build_long_sentences
from experiments.e20_summarize import compute_decisions


def test_long_corpus_keeps_complete_sentences_and_deduplicates():
    nine = "il etait une fois un roi qui avait trois"
    ten = "il etait une fois un roi qui avait trois filles et un chateau."
    dup = ten
    corpus = SimpleNamespace(train=f"{nine}. {ten} {dup} une autre phrase complete, avec un verbe et assez de mots pour passer le filtre.")
    text, stats = build_long_sentences(corpus)
    lines = text.splitlines()
    assert lines[0] == ten
    assert lines.count(ten) == 1
    assert nine + "." not in text
    assert stats["duplicates_removed"] == 1
    assert stats["characters"] == len(text)


def test_long_corpus_does_not_cut_a_word():
    sentence = "les voyageurs regardent la mer, puis ils reprennent leur route vers la ville."
    corpus = SimpleNamespace(train=sentence)
    text, stats = build_long_sentences(corpus)
    assert text == sentence
    assert text.endswith(".")
    assert stats["sentences_kept"] == 1


def test_decision_threshold_is_five_points():
    positions = []
    for run, p1 in {"c0": 0.025, "c1": 0.025, "a0": 0.035, "a1": 0.035, "b0": 0.045}.items():
        for position in range(1, 5):
            positions.append({"run": run, "position": str(position),
                              "top1": str(p1 if position == 1 else 0.1)})
    _, rows = compute_decisions(positions, control=("c0", "c1"),
                                arms={"data": ("a0", "a1"), "capacity": ("b0",)})
    assert rows[0]["delta_points"] == 1.0
    assert rows[0]["passes"] == 0
    assert rows[1]["delta_points"] == 2.0
    assert rows[1]["passes"] == 0
