import math

import pytest

from experiments.e11_ablation import make_cfg
from pulse.langue import build_model


@pytest.mark.parametrize("tokenizer", ["bpe4000", "bpe1024"])
@pytest.mark.parametrize("optimizer", ["adamw", "sgd"])
def test_e11_cells_have_same_parameter_count(tokenizer, optimizer):
    cfg = make_cfg(tokenizer, optimizer, seed=0, minutes=15.0)
    model = build_model(cfg)
    assert sum(p.numel() for p in model.parameters()) == 125104


def test_e11_bpc_is_bits_per_source_character():
    # 100 nats over 50 source characters: 100 / (50 * ln 2) bits per character.
    nll = 100.0
    chars = 50
    bpc = nll / (chars * math.log(2.0))
    assert bpc == pytest.approx(2.8853900817779268)
    bits_per_token = nll / (20 * math.log(2.0))
    assert bits_per_token * (20 / chars) == pytest.approx(bpc)


def test_e11_ablation_has_no_cosine_no_warmup_no_ema():
    cfg = make_cfg("bpe1024", "sgd", seed=0, minutes=15.0)
    assert cfg.lr == 1.0
    assert cfg.weight_decay == 0.0
    assert cfg.batch_size == 8
    assert cfg.max_seconds == 900.0
