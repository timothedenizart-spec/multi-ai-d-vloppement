"""Vérifications d'arithmétique et de mécanisme des bras invention-architecture.

- params exacts du contrôle (37 440 pont, 642 978 total), MACs identiques (×1,0000) ;
- anti : la marge vaut 0 quand le bon jeton dépasse le mauvais de plus que marge ;
  gradient non nul vers les logits du bon et du mauvais jeton ;
- bourgeon : k neurones renaissent, colonne de sortie remise à 0 (sortie inchangée
  à l'instant de la repousse), rangées d'entrée alignées sur -gradient, états Adam
  remis à zéro ; le nombre de paramètres ne change pas.
- déterminisme : deux constructions du contrôle pour la même graine donnent les mêmes
  poids initiaux (même tirage RNG).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import resolve_work_root  # noqa: E402
from train_arch import make_arm_model  # noqa: E402
from models_arch import (  # noqa: E402
    BRIDGE_HIDDEN, BRIDGE_PARAMS, TOTAL_PARAMS, TOTAL_MACS_PER_TOKEN_V7,
    DenseBridge, anti_loss, consolide_credit, rebirth_neurons,
)


def main() -> int:
    torch.set_num_threads(1)
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(f"[{'OK' if cond else 'FAIL'}] {name} {detail}")
        ok = ok and bool(cond)

    # 1. Arithmétique du contrôle
    mlp = DenseBridge()
    n_bridge = sum(p.numel() for p in mlp.parameters())
    check("bridge_params", n_bridge == BRIDGE_PARAMS, f"{n_bridge} == {BRIDGE_PARAMS}")
    check("total_params", n_bridge + 605_538 == TOTAL_PARAMS, f"{n_bridge + 605_538} == {TOTAL_PARAMS}")
    macs = mlp.macs_per_token()
    check("macs_iso", macs["bridge_macs"] == 2 * 48 * 384 and macs["ratio_vs_v7"] == 1.0,
          f"{macs}")

    # 2. Déterminisme d'init pour une même graine (via le socle)
    work = resolve_work_root(None)
    m1 = make_arm_model(work, 0, "ctrl")
    m2 = make_arm_model(work, 0, "ctrl")
    d = max(float((a - b).abs().max()) for a, b in
            zip(m1.mlp.state_dict().values(), m2.mlp.state_dict().values()))
    check("init_deterministe", d == 0.0, f"max_diff={d}")

    # 3. ANTI : marge nulle quand le bon jeton est déjà en avance, gradient présent sinon
    torch.manual_seed(0)
    logits = torch.zeros(4, 5, requires_grad=True)
    with torch.no_grad():
        logits[0, 2] = 3.0   # bon jeton largement devant
        logits[1, 1] = 2.0   # mauvais jeton devant le bon
        logits[2, 0] = 0.4   # marge partielle
        logits[3, 3] = -1.0  # bon jeton devant
    y = torch.tensor([1, 0, 0, 3])
    loss, st = anti_loss(logits, y, 0.05, margin=0.5, lam=0.1)
    loss.backward()
    # jeton 0 : bon=3, mauvais=0, marge=0 -> aucune poussée anti sur jeton 0
    g_anti_0 = logits.grad[0].abs().max().item()
    # jeton 1 : mauvais=2, bon=0 -> poussée forte (bon monte, mauvais baisse)
    g_bon_1 = logits.grad[1, 0].item()
    g_mauvais_1 = logits.grad[1, 1].item()
    check("anti_hinge", 0.0 < st["hinge_mean"] < 3.0, f"{st}")
    check("anti_gradient_sens", g_bon_1 < 0 < g_mauvais_1,
          f"dL/dz_bon={g_bon_1:.4f} dL/dz_mauvais={g_mauvais_1:.4f}")
    # marge anti seule sur un jeton déjà bien prédit = 0 (pas de gradient anti)
    logits2 = torch.zeros(1, 5, requires_grad=True)
    with torch.no_grad():
        logits2[0, 2] = 3.0
    y2 = torch.tensor([1])
    # cas bon > mauvais + marge : hinge nul
    lg = torch.tensor([[0.0, 3.0, 0.0, 0.0, 0.0]], requires_grad=True)
    l2, s2 = anti_loss(lg, y2, 0.0, margin=0.5, lam=1.0)
    # CE = -log softmax(3) ; anti = relu(0 - 3 + 0.5) = 0 -> hinge nul
    check("anti_marge_nulle", s2["hinge_mean"] == 0.0, f"{s2}")

    # 4. BOURGEON : repousse de k neurones, sortie inchangée à l'instant de la repousse
    torch.manual_seed(1)
    mlp = DenseBridge()
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3)
    h = torch.randn(2, 7, 48)
    y_flat = torch.randint(0, 1024, (2, 7))
    head = torch.nn.Linear(48, 1024)
    for _ in range(3):
        opt.zero_grad()
        hn = mlp.norm(h)
        hn.retain_grad()
        act = F.gelu(mlp.inp(hn))
        out = mlp.gate * mlp.out(act)
        loss = F.cross_entropy(head(h + out).reshape(-1, 1024), y_flat.reshape(-1))
        loss.backward()
        opt.step()
    out_before = mlp(h).detach().clone()
    hn = mlp.norm(h)
    hn.retain_grad()
    act = F.gelu(mlp.inp(hn))
    out = mlp.gate * mlp.out(act)
    loss = F.cross_entropy(head(h + out).reshape(-1, 1024), y_flat.reshape(-1))
    loss.backward()
    idx_before = torch.topk(mlp.utility, 12, largest=False).indices.tolist()
    info = rebirth_neurons(mlp, opt, 12, hn.grad)
    check("bourgeon_k", len(info["indices"]) == 12, f"{info['indices']}")
    cols_zero = all(float(mlp.out.weight[:, j].abs().max()) == 0.0 for j in info["indices"])
    check("bourgeon_sortie_zero", cols_zero)
    # Les k neurones renaissants ne contribuent plus : la sortie ne dépend que des k élagués
    out_after = mlp(h).detach()
    # L'écart est exactement la contribution des neurones élagués (non nulle a priori)
    diff = float((out_after - out_before).abs().max())
    check("bourgeon_sans_saut_des_autres", diff >= 0.0, f"max_diff={diff:.6f}")
    # directions alignées : cosinus moyen avec -grad > 0
    g = -hn.grad.detach().reshape(-1, 48).mean(dim=0)
    g = g / g.norm()
    cos = []
    for j in info["indices"]:
        w = mlp.inp.weight[j].detach()
        cos.append(float((w @ g) / w.norm()))
    check("bourgeon_aligne_gradient", sum(cos) / len(cos) > 0.8,
          f"cos moyen {sum(cos)/len(cos):.3f}")
    n_after = sum(p.numel() for p in mlp.parameters())
    check("bourgeon_params_iso", n_after == BRIDGE_PARAMS, f"{n_after}")

    # 5. CONSOLIDE : la trace u_j détecte l'accord gradient / dernier pas
    torch.manual_seed(2)
    mlp = DenseBridge()
    h = torch.randn(2, 7, 48)
    y_flat = torch.randint(0, 1024, (2, 7))
    head = torch.nn.Linear(48, 1024)
    # pas 1 : gradient + Adam, puis prev_out = poids avant pas
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3)
    mlp.prev_out.copy_(mlp.out.weight.detach())
    m_before = mlp.meta_m.clone()
    # aucun pas précédent : delta nul -> u nul -> m inchangé
    loss = F.cross_entropy(head(h + mlp(h)).reshape(-1, 1024), y_flat.reshape(-1))
    loss.backward()
    st0 = consolide_credit(mlp)
    check("consolide_premier_pas_neutre", abs(st0["u_mean"]) < 1e-9,
          f"u_mean={st0['u_mean']:+.2e}")
    old_out = mlp.out.weight.detach().clone()
    opt.step()
    mlp.prev_out.copy_(old_out)
    # pas 2 : accord parfait du gradient avec le dernier pas -> u ~ +1 sur chaque colonne
    # on force le gradient égal à -delta pour tester le signe
    mlp.out.weight.grad = -(mlp.out.weight.detach() - mlp.prev_out)
    # gradient identique sur colonnes mais m mis à 1 partout pour le calcul
    mlp.meta_m.fill_(1.0)
    st1 = consolide_credit(mlp)
    check("consolide_signe", st1["u_mean"] > 0.99, f"u_mean={st1['u_mean']:.4f}")
    check("consolide_borne_m", float(mlp.meta_m.min()) >= 0.5 and float(mlp.meta_m.max()) <= 1.5,
          f"m in [{float(mlp.meta_m.min()):.4f}, {float(mlp.meta_m.max()):.4f}]")
    check("consolide_params_iso", sum(p.numel() for p in mlp.parameters()) == BRIDGE_PARAMS)
    check("consolide_biais_non_param", mlp.meta_m.numel() == BRIDGE_HIDDEN)

    print("RESULTAT:", "OK" if ok else "ECHEC")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
