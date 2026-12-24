"""Test bit-exact de la moyenne de poids LAWA (cas simples + modèle jouet)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from lawa import average_state_dicts  # noqa: E402


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.is_floating_point():
        return bool(torch.equal(a.contiguous().view(torch.int32),
                                b.contiguous().view(torch.int32)))
    return bool(torch.equal(a, b))


def test_known_values_k2_k4_k8():
    # valeurs exactement représentables en float32
    a = torch.tensor([1.0, 2.0])
    b = torch.tensor([3.0, 4.0])
    avg = average_state_dicts([{"w": a}, {"w": b}])["w"]
    assert bits_equal(avg, torch.tensor([2.0, 3.0])), avg

    vals = [torch.tensor([1.0, 1.0]), torch.tensor([3.0, 3.0]),
            torch.tensor([5.0, 5.0]), torch.tensor([7.0, 7.0])]
    avg4 = average_state_dicts([{"w": v} for v in vals])["w"]
    assert bits_equal(avg4, torch.tensor([4.0, 4.0])), avg4

    vals8 = [torch.tensor([float(i), float(2 * i)]) for i in range(8)]
    avg8 = average_state_dicts([{"w": v} for v in vals8])["w"]
    assert bits_equal(avg8, torch.tensor([3.5, 7.0])), avg8


def test_identical_random_weights_bit_exact():
    torch.manual_seed(0)
    x = torch.randn(37_440, dtype=torch.float32)
    for k in (2, 4, 8):
        avg = average_state_dicts([{"w": x.clone()} for _ in range(k)])["w"]
        assert bits_equal(avg, x), f"k={k} non bit-exact"


def test_non_float_buffer_and_no_mutation():
    a = {"w": torch.tensor([1.0, 5.0]), "step": torch.tensor([10], dtype=torch.long)}
    b = {"w": torch.tensor([3.0, 9.0]), "step": torch.tensor([20], dtype=torch.long)}
    a0, b0 = a["w"].clone(), b["w"].clone()
    avg = average_state_dicts([a, b])
    assert bits_equal(avg["w"], torch.tensor([2.0, 7.0]))
    assert bits_equal(avg["step"], torch.tensor([10], dtype=torch.long))  # pas moyenné
    assert bits_equal(a["w"], a0) and bits_equal(b["w"], b0)  # entrées intactes


def test_model_logits_bit_exact_when_averaging_identical_checkpoints():
    torch.manual_seed(1)
    # modèle minuscule jouet : on ne lit aucun checkpoint ni corpus réel
    import torch.nn as nn

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(32, 8)
            self.mlp = nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8))
            self.head = nn.Linear(8, 32)
            self.d_model = 8

    base = Tiny()
    bridge = base.mlp
    x = torch.randint(0, 32, (2, 16))
    with torch.no_grad():
        ref = base.head(base.emb(x) + bridge(base.emb(x)))
    sd = bridge.state_dict()
    for k in (2, 4, 8):
        avg = average_state_dicts([sd for _ in range(k)])
        saved = {n: p.clone() for n, p in bridge.named_parameters()}
        bridge.load_state_dict(avg, strict=True)
        with torch.no_grad():
            got = base.head(base.emb(x) + bridge(base.emb(x)))
        assert bits_equal(got, ref), f"logits non bit-exacts k={k}"
        with torch.no_grad():
            for n, p in bridge.named_parameters():
                p.copy_(saved[n])


if __name__ == "__main__":
    tests = [test_known_values_k2_k4_k8, test_identical_random_weights_bit_exact,
             test_non_float_buffer_and_no_mutation,
             test_model_logits_bit_exact_when_averaging_identical_checkpoints]
    for t in tests:
        t()
        print("OK", t.__name__)
    print("TESTS LAWA OK :", len(tests), "/", len(tests))
