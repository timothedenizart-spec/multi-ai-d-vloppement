"""Tests for the chat layer: codec, routing, and real generation shapes."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from chat.brain import (
    CHAR_TO_SYMBOL,
    TEXT_LEN,
    ChatBrain,
    compose_generate,
    copy_generate,
    decode_symbols,
    describe_compose_symbol,
    encode_text,
    normalise,
    parse_intent,
)
from pulse import tasks
from pulse.model import PULSE


def test_normalise_folds_accents_and_punctuation():
    assert normalise("  Héllo,   wörld! ") == "HELLO WORLD"
    assert normalise("Ça va ? 2 fois.") == "CA VA FOIS"
    assert normalise("") == ""


def test_encode_pads_with_spaces_and_roundtrips():
    symbols, clean, truncated = encode_text("Bonjour")
    assert clean == "BONJOUR"
    assert len(symbols) == TEXT_LEN
    assert not truncated
    assert symbols[:7] == [CHAR_TO_SYMBOL[ch] for ch in "BONJOUR"]
    assert all(symbol == CHAR_TO_SYMBOL[" "] for symbol in symbols[7:])
    assert decode_symbols(symbols).rstrip() == "BONJOUR"


def test_encode_truncates_at_sixteen_letters():
    symbols, clean, truncated = encode_text("ABCDEFGHIJKLMNOPQRST")
    assert truncated is True
    assert clean == "ABCDEFGHIJKLMNOP"
    assert len(symbols) == TEXT_LEN


def test_parse_help():
    for message in ("Aide", "aide", "Que sais-tu faire ?", "Qui es-tu ?", "?"):
        assert parse_intent(message).kind == "help", message


def test_parse_copy_defaults_to_everything():
    intent = parse_intent("Bonjour")
    assert intent.kind == "copy" and intent.text == "BONJOUR"
    intent = parse_intent("Répète : BONJOUR")
    assert intent.kind == "copy" and intent.text == "BONJOUR"
    assert parse_intent("répète").kind == "error"


def test_parse_compose():
    intent = parse_intent("Chaîne 2 3 1 puis Z")
    assert intent.kind == "compose"
    assert intent.rules == (1, 2, 0)
    assert intent.letter == "Z"
    intent = parse_intent("applique 1, 1, 2 à M")
    assert intent.kind == "compose" and intent.rules == (0, 0, 1)
    assert parse_intent("Chaîne 1 4 2 puis A").kind == "error"
    assert parse_intent("Chaîne 1 2 puis A").kind == "error"
    assert parse_intent("Chaîne 1 2 3").kind == "error"


def test_copy_generate_returns_sixteen_symbols():
    torch.manual_seed(0)
    model = PULSE(
        vocab_size=tasks.VOCAB_SIZE,
        d_model=16,
        n_heads=4,
        n_ticks=1,
        n_steps=1,
        copy_head=True,
        copy_window=20,
    ).eval()
    symbols, _, _ = encode_text("ABC")
    text, probabilities = copy_generate(model, symbols)
    assert len(text) == TEXT_LEN
    assert len(probabilities) == TEXT_LEN
    assert all(0.0 <= p <= 1.0 for p in probabilities)


def test_compose_generate_returns_a_symbol():
    torch.manual_seed(0)
    model = PULSE(
        vocab_size=tasks.VOCAB_SIZE,
        d_model=16,
        n_heads=4,
        n_ticks=1,
        n_steps=1,
    ).eval()
    symbol, probability = compose_generate(model, (0, 1, 2), "A")
    assert 0 <= symbol < tasks.VOCAB_SIZE
    assert 0.0 <= probability <= 1.0


def test_describe_compose_symbol_covers_the_vocabulary():
    for symbol in range(4, 32):
        reply, warning = describe_compose_symbol(symbol)
        assert reply
        if 4 <= symbol <= 29:
            assert len(reply) == 1
            assert warning is None
        else:
            assert warning is not None
    assert describe_compose_symbol(30)[0] == "espace"
    assert describe_compose_symbol(31)[0] == "symbole 31"


def test_shipped_checkpoints_answer():
    checkpoint_dir = Path(__file__).resolve().parents[1] / "data" / "chat"
    if not (checkpoint_dir / "copy.pt").exists() or not (checkpoint_dir / "compose.pt").exists():
        pytest.skip("chat checkpoints are not built")
    brain = ChatBrain(checkpoint_dir=checkpoint_dir).load()
    copy = brain.chat("Répète BONJOUR")
    assert copy.skill == "copie"
    assert copy.reply.rstrip() == "BONJOUR"
    chain = brain.chat("Chaîne 1 2 3 puis A")
    assert chain.skill == "chaine"
    assert chain.reply
    assert brain.status()["model"]["total_params"] == 106037


def test_brain_is_not_ready_before_load(tmp_path):
    brain = ChatBrain(checkpoint_dir=tmp_path)
    status = brain.status()
    assert status["ready"] is False
    assert status["phase"] == "idle"
    assert status["model"]["total_params"] is None


def test_help_text_only_uses_available_metadata(tmp_path):
    brain = ChatBrain(checkpoint_dir=tmp_path)
    text = brain.help_text()
    assert "P.U.L.S.E." in text
    assert "Répète" in text and "Chaîne" in text
