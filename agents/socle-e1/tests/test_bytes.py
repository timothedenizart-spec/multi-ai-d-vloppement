"""Tests for byte-level patching (task T1-06)."""

from __future__ import annotations

import pytest
import torch

from pulse.bytes import VOCAB_BYTES, ByteEncoder, EntropyPatcher


def test_patches_cover_every_byte_contiguously():
    patcher = EntropyPatcher(threshold=0.5)
    entropy = torch.rand(37)
    spans = patcher.segment(entropy)
    assert spans[0][0] == 0
    assert spans[-1][1] == 37
    for (s0, e0), (s1, _) in zip(spans, spans[1:]):
        assert e0 == s1
    assert len(spans) <= 37


def test_round_trip_on_100_sequences():
    patcher = EntropyPatcher(threshold=0.4)
    generator = torch.Generator().manual_seed(0)
    for _ in range(100):
        length = int(torch.randint(1, 65, (1,), generator=generator))
        symbols = torch.randint(0, VOCAB_BYTES, (length,), generator=generator)
        entropy = torch.rand(length, generator=generator)
        patches = patcher.encode_bytes(symbols, entropy)
        restored = patcher.decode_bytes(patches)
        assert restored == [int(v) for v in symbols]


def test_high_entropy_gives_one_patch_per_byte():
    patcher = EntropyPatcher(threshold=0.5)
    entropy = torch.ones(9)
    assert len(patcher.segment(entropy)) == 9


def test_low_entropy_gives_one_patch():
    patcher = EntropyPatcher(threshold=0.5)
    assert len(patcher.segment(torch.zeros(9))) == 1


def test_patch_ids_are_non_decreasing_from_zero():
    patcher = EntropyPatcher(threshold=0.5)
    ids = patcher.patch_ids(torch.rand(20))
    assert int(ids[0]) == 0
    assert (ids[1:] - ids[:-1]).min() >= 0
    assert (ids[1:] - ids[:-1]).max() <= 1


def test_segmentation_is_causal():
    patcher = EntropyPatcher(threshold=0.5)
    entropy = torch.rand(32)
    changed = entropy.clone()
    changed[8:] = torch.rand(24)
    a = patcher.starts(entropy)
    b = patcher.starts(changed)
    assert [s for s in a if s <= 8] == [s for s in b if s <= 8]


def test_patch_count_never_exceeds_byte_count():
    patcher = EntropyPatcher(threshold=0.0)
    for length in (1, 2, 5, 64):
        assert len(patcher.segment(torch.zeros(length))) <= length


def test_encoder_shapes_and_mask():
    torch.manual_seed(0)
    encoder = ByteEncoder(d_model=16)
    symbols = torch.randint(0, 256, (2, 12))
    entropy = torch.rand(2, 12)
    out = encoder(symbols, entropy)
    assert out["patches"].shape == (2, out["n_patches"], 16)
    assert out["patch_ids"].shape == (2, 12)
    assert out["mask"].dtype == torch.bool
    # each row keeps a contiguous prefix of real patches, the rest is padding
    assert out["mask"][:, 0].all()
    assert (out["mask"].long().diff(dim=1) <= 0).all()
    assert int(out["mask"].sum(1).max()) == out["n_patches"]
    assert torch.isfinite(out["patches"]).all()


def test_encoder_parameter_budget():
    assert ByteEncoder(d_model=32).num_parameters() < 20_000


def test_encoder_is_deterministic():
    torch.manual_seed(2)
    encoder = ByteEncoder(d_model=8)
    symbols = torch.randint(0, 256, (2, 10))
    entropy = torch.rand(2, 10)
    a = encoder(symbols, entropy)["patches"]
    b = encoder(symbols, entropy)["patches"]
    assert torch.equal(a, b)


def test_encoder_depends_on_content():
    torch.manual_seed(0)
    encoder = ByteEncoder(d_model=8)
    symbols = torch.zeros(1, 6, dtype=torch.long)
    entropy = torch.zeros(1, 6)
    with torch.no_grad():
        a = encoder(symbols, entropy)["patches"]
        symbols[0, 0] = 200
        b = encoder(symbols, entropy)["patches"]
    assert not torch.allclose(a, b)


def test_bad_inputs():
    patcher = EntropyPatcher(threshold=0.5)
    with pytest.raises(ValueError):
        EntropyPatcher(threshold=2.0)
    with pytest.raises(ValueError):
        patcher.batch_patch_ids(torch.rand(5))
    encoder = ByteEncoder(d_model=8)
    with pytest.raises(ValueError):
        encoder(torch.zeros(2, 4, dtype=torch.long), torch.zeros(3, 4))
    with pytest.raises(ValueError):
        encoder(torch.full((1, 3), 300, dtype=torch.long), torch.zeros(1, 3))
