"""Vérifications de la couche AXONE : portage du hachage, porte à zéro, gradient, softmax échantillonnée."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import axone_hash as ah  # noqa: E402
from axone_layer import AxoneConfig, sampled_softmax_loss  # noqa: E402
from axone_prescan import scan_main_addresses  # noqa: E402
from common import load_inputs, make_cfg  # noqa: E402
from models import PulseAxone, PulseCtrl, PulseRefV6  # noqa: E402
from pulse.langue import build_model  # noqa: E402


def main() -> int:
    torch.set_num_threads(1)
    # 1) portage exact des fonctions AXONE (valeurs de référence obtenues avec Node 24)
    assert ah.hash_string("bonjour") == 827810485
    got = ah.token_embedding("bonjour")[:4]
    ref = [-0.09621774911303495, -0.12744210190926133, 0.06699415378213452, -0.03512911012655935]
    assert max(abs(a - b) for a, b in zip(got, ref)) < 1e-12, got
    got = ah.encode_signal(ah.tokenize("le chat mange une souris"))[:4]
    ref = [-0.06099759513146784, -0.002380646243815831, -0.04849057461805777, 0.1321632851657801]
    assert max(abs(a - b) for a, b in zip(got, ref)) < 1e-12, got
    assert ah.stem("planification") == "plan" and ah.stem("trous noirs") == "trous noir"
    print("OK portage hachage AXONE (hashString, tokenEmbedding, encodeSignal, stem)")

    _, data = load_inputs()
    cfg = AxoneConfig()
    addrs = scan_main_addresses(0, cfg, data, batches=range(2801, 2804))
    print(f"prescan test: {addrs.size} adresses sur 3 lots")

    torch.manual_seed(0)
    base = build_model(make_cfg(0))
    ctrl = PulseCtrl(base)
    refv6 = PulseRefV6(base, hidden=384, seed=0)
    ax = PulseAxone(base, seed=0, cfg=AxoneConfig(aux_weight=0.1), main_addrs=addrs)
    print("params:", "ctrl", ctrl.param_groups_counts(), "ref_v6", refv6.param_groups_counts(),
          "axone", ax.param_groups_counts())
    assert ctrl.param_groups_counts()["base"] == 605538
    # 2) porte à zéro : le forward complet est identique au socle seul
    x = torch.randint(0, 1024, (2, 32))
    with torch.no_grad():
        ctrl.eval(); refv6.eval(); ax.eval()
        lc = ctrl(x)["logits"]
        la = ax(x, return_internals=True)["logits"]
        dmax = float((lc - la).abs().max())
        print("delta logits init axone vs ctrl:", dmax)
        assert dmax == 0.0
        lr = refv6(x)["logits"]
        print("delta logits init ref_v6 vs ctrl (porte 0.1 non nulle):", float((lc - lr).abs().max()))

    # 3) gradient : la porte et les tables reçoivent du gradient, la porte bouge
    ax.train()
    opt = torch.optim.AdamW(ax.dense_bridge_params(), lr=3e-3, weight_decay=0.01)
    y = torch.randint(0, 1024, (2, 32))
    out = ax(x, return_internals=True)
    lm = torch.nn.functional.cross_entropy(out["logits"].reshape(-1, 1024), y.reshape(-1))
    aux = sampled_softmax_loss(out["aux_logits"], y, generator=torch.Generator().manual_seed(1))
    loss = lm + 0.1 * aux
    opt.zero_grad(set_to_none=True)
    loss.backward()
    g0 = float(ax.bridge.gate.grad.norm())
    gt = float(ax.bridge.main_table.grad.abs().sum())
    ge = float(ax.bridge.expert_table.grad.abs().sum())
    print(f"grads: gate {g0:.6e}, table principale {gt:.6e}, table experts {ge:.6e}, aux {float(aux):.3f}")
    assert g0 > 0 and gt > 0 and ge > 0
    before = ax.bridge.gate.detach().clone()
    opt.step()
    moved = float((ax.bridge.gate.detach() - before).abs().max())
    print("mouvement porte après 1 pas:", moved)
    assert moved > 0
    print("OK test_axone_ref")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
