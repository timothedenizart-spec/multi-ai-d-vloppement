import torch

from experiments.e17_train import segment_batch
from pulse.langue import LangueConfig, build_model
from pulse.segment import SegmentPULSE
from pulse.tokenizer import TokenizedCorpus


def test_segment_head_has_one_shared_head_and_four_offsets():
    cfg = LangueConfig(d_model=8, n_heads=2, n_subspaces=2, vocab_size=32,
                       adapter_hidden=0, tie_output=True, seq_len=8, batch_size=2)
    base = build_model(cfg)
    model = SegmentPULSE(base, horizons=4)
    assert model.offsets.shape == (4, 8)
    assert model.num_parameters() == base.num_parameters() + 4 * 8
    out = model(torch.zeros((2, 8), dtype=torch.long))
    assert out["logits4"].shape == (4, 2, 8, 32)
    assert torch.equal(out["logits"], out["logits4"][0])


def test_segment_batch_targets_are_future_tokens():
    values = torch.arange(200, dtype=torch.long)
    data = TokenizedCorpus(
        name="test", train_ids=values, val_ids=values[:32],
        train_lens=torch.ones_like(values), val_lens=torch.ones(32),
        vocab_size=200,
    )
    x, targets, lengths, ctx = segment_batch(data, 2, 8, 1, seed=0, horizons=4)
    assert x.shape == targets[0].shape == (2, 8)
    assert ctx == 2 * 12
    # y_k[t] is x[t+k] inside the same window; the first target is never x[t].
    assert torch.equal(targets[0][:, :-1], x[:, 1:])
    assert torch.equal(targets[3][:, :-4], x[:, 4:])
    assert bool((targets[0][:, 0] != x[:, 0]).all())
    assert all(int(v) == 8 for v in (lengths[0].sum(dim=1)))
