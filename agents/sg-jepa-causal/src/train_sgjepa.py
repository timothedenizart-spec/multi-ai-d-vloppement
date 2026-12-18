"""Entrainement conjoint (phase A) puis socle gele (phase B) de SG-JEPA.

Recette identique a v7 :
- phase A conjointe : 600 pas, lots 3601..4200, lr socle 1,5e-3 / couche 3e-3
- phase B gelee    : 800 pas, lots 2801..3600, socle requires_grad=False, lr couche 3e-3
- AdamW wd 0,01, clip 1,0, lot 8, seq 128, 1 thread.
Perte : CE_LM + 1,0*L_rollout (corpus K=4 gamma=0,9 + paires banc)
        + 0,5*L_comp (composition/inverse/non-commutativite) + 0,18*SIGReg.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    ROOT, MemoryGuard, load_base_model, load_inputs, make_cfg, peak_rss_gib,
    save_json,
)
from pulse.tokenizer import token_batch
from actions import (
    ACTION_ID, COMPOSITION_PAIRS, D_COND, ID_IDENTITE, INVERSE_MAP,
    condition_vector, N_ACTIONS, N_GRAV,
)
from sgjepa_data import (
    DEFAULT_GRAVITY, BankCache, bank_latents, ensure_splits, load_splits,
    word_index_batch,
)
from sgjepa_loss import SIGReg, composition_loss, pair_loss, rollout_loss
from sgjepa_model import PulseSGJEPA


class DenseBridgeMLP(nn.Module):
    """Reference v7 : pont MLP dense 48->384->48 avec porte vectorielle 0,1."""
    def __init__(self, d_model: int = 48, hidden: int = 384):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.inp = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(self, h):
        return self.gate * self.out(F.gelu(self.inp(self.norm(h))))


class DMLPModel(nn.Module):
    """Bras d_mlp384 (v7) : socle + pont MLP dense, CE_LM seule."""
    variant = "d_mlp384"
    word_encoder = None
    action_encoder = None
    predictor = None
    tok = None

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.mlp = DenseBridgeMLP()

    def layer_modules(self):
        return [self.mlp]

    def layer_params(self):
        return list(self.mlp.parameters())

    def base_params(self):
        return list(self.base.parameters())

    def forward(self, x, word_index=None, return_internals=False):
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        h = h + self.mlp(h)
        ctm = self.base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = self.base.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(self.base.branches, self.base.gates)):
            h = h + gate * branch(self.base.ortho.project_out(h, n_locked=k))
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        logits = self.base.head(self.base.norm(h)) + self.base.aux_scale * ctm["logits"].mean(dim=1)
        return {"logits": logits}

    def gates_info(self):
        gate = self.mlp.gate.detach()
        return {"mlp_gate_abs_mean": float(gate.abs().mean()),
                "mlp_gate_norm": float(gate.norm()), "mlp_gate_numel": int(gate.numel())}

    def param_groups_counts(self):
        def count(mod):
            return int(sum(p.numel() for p in mod.parameters())) if mod is not None else 0
        return {"base": count(self.base), "mlp": count(self.mlp),
                "total": int(sum(p.numel() for p in self.parameters()))}

LR_BASE = 1.5e-3
LR_LAYER = 3e-3
JOINT_STEPS = 600
FROZEN_STEPS = 800
JOINT_START_BATCH = 3600
FROZEN_START_BATCH = 2800
LAMBDA_JEPA = 1.0
LAMBDA_COMP = 0.5
LAMBDA_SIG = 0.18
GAMMA = 0.9
K_ROLLOUT = 4
H_HISTORY = 16


def cond_tensor(action_ids: list[int], gravity: list[float], device=None) -> torch.Tensor:
    rows = [condition_vector(a, gravity) for a in action_ids]
    return torch.tensor(rows, dtype=torch.float32, device=device)


def bank_condition_sequence(model, action_ids: list[int], gravity: list[float],
                            n: int) -> torch.Tensor:
    """Encode une sequence de conditions (n copies) -> c (n,256)."""
    single = cond_tensor(action_ids, gravity).unsqueeze(0).expand(n, -1, D_COND)
    return model.action_encoder(single)[:, -1]


def build_rollout_samples(z_words: torch.Tensor, valid: torch.Tensor,
                          n_anchors: int = 4, h: int = H_HISTORY,
                          k: int = K_ROLLOUT):
    """Construit des ancres (H latents, K cibles) depuis z_words (B,W,256)."""
    b, wmax, d = z_words.shape
    hist, targets = [], []
    for i in range(b):
        wi = int(valid[i].sum().item())
        if wi < h + k:
            starts = [0] if wi >= k else []
            lo = 0
        else:
            lo = h - 1
            hi = wi - 1 - k
            if hi < lo:
                continue
            if n_anchors >= hi - lo + 1:
                starts = list(range(lo, hi + 1))
            else:
                step = (hi - lo) / max(n_anchors - 1, 1)
                starts = sorted({int(round(lo + j * step)) for j in range(n_anchors)})
        for s in starts:
            if s + 1 + k > wi:
                continue
            hh = torch.zeros(h, d, dtype=z_words.dtype, device=z_words.device)
            for j in range(h):
                pos = s - h + 1 + j
                if 0 <= pos < wmax:
                    hh[j] = z_words[i, pos]
            tt = torch.stack([z_words[i, s + 1 + kk] for kk in range(k)], dim=0)
            hist.append(hh)
            targets.append(tt)
    if not hist:
        return None, None
    return torch.stack(hist, dim=0), torch.stack(targets, dim=0)


def compute_sgjepa_losses(
    model: PulseSGJEPA,
    out: dict,
    bank_cache: BankCache,
    bank_ids: list[int],
    sigreg: SIGReg,
    *,
    gamma: float = GAMMA,
    k_rollout: int = K_ROLLOUT,
    h_history: int = H_HISTORY,
    n_anchors: int = 4,
    gen_seed: int = 0,
    use_sig: bool = True,
    use_comp: bool = True,
    sig_weight: float = LAMBDA_SIG,
    comp_weight: float = LAMBDA_COMP,
    jepa_weight: float = LAMBDA_JEPA,
):
    """Calcule L_rollout (corpus+banc), L_comp, SIGReg et la perte totale (sans CE)."""
    z_words = out["z_words"]
    valid = out["word_valid"]
    device = z_words.device

    # --- rollout corpus (identite, K=4, gamma=0,9, recursif) ---
    hist, targets = build_rollout_samples(z_words, valid, n_anchors=n_anchors,
                                          h=h_history, k=k_rollout)
    l_roll_corpus = z_words.new_zeros(())
    if hist is not None:
        n = hist.shape[0]
        cond = cond_tensor([ID_IDENTITE], DEFAULT_GRAVITY, device=device).expand(n, -1)
        c_seq = model.action_encoder(cond.unsqueeze(1).expand(n, h_history, D_COND))
        c_hist = c_seq[:, :, :]
        c_future = model.action_encoder(cond.unsqueeze(1).expand(n, k_rollout, D_COND))
        preds = model.predictor.rollout(hist, c_hist, c_future, k_rollout)
        l_roll_corpus = rollout_loss(preds, targets, gamma)

    # --- paires banc (mot/phrase -> cible) ---
    s_src, s_tgt = bank_latents(model.base, bank_cache, bank_ids, grad=True)
    z_src = model.word_encoder(s_src)
    z_tgt = model.word_encoder(s_tgt)
    cond = bank_cache.make_cond_tensor(bank_ids)
    c_bank = model.action_encoder(cond)
    pred_bank = model.predictor.step_single(z_src, c_bank)
    l_roll_bank = pair_loss(pred_bank, z_tgt)

    # --- L_comp : composition, inverse, non-commutativite ---
    l_comp = z_src.new_zeros(())
    comp_parts = {"comp": 0.0, "inv": 0.0, "noncomm_hinge": 0.0, "noncomm_diff": 0.0}
    if use_comp:
        n = z_src.shape[0]
        grav = DEFAULT_GRAVITY
        acc = z_src.new_zeros(())
        n_calls = 0
        for a1, a2 in COMPOSITION_PAIRS:
            c1 = bank_condition_sequence(model, [a1], grav, n)
            c2 = bank_condition_sequence(model, [a2], grav, n)
            seq = torch.tensor([condition_vector(a1, grav), condition_vector(a2, grav)],
                               dtype=torch.float32, device=device).unsqueeze(0).expand(n, -1, -1)
            c_comp = model.action_encoder(seq)[:, -1]
            lc, parts = composition_loss(model.predictor.step_single, z_src,
                                         c1, c2, c_comp)
            acc = acc + lc
            n_calls += 1
            for k, v in parts.items():
                comp_parts[k] += v
        # inverse : negation est une involution exacte, genre/nombre passent par l'id 13.
        for a_t in (ACTION_ID["negation"], ACTION_ID["genre"], ACTION_ID["nombre"]):
            a_inv = INVERSE_MAP[a_t]
            c_t = bank_condition_sequence(model, [a_t], grav, n)
            if a_inv == a_t:
                c_inv = c_t
            else:
                c_inv = bank_condition_sequence(model, [a_t, a_inv], grav, n)
            f_t = model.predictor.step_single(z_src, c_t)
            f_back = model.predictor.step_single(f_t, c_inv)
            cur_inv = ((f_back - z_src) ** 2).mean()
            acc = acc + cur_inv
            comp_parts["inv"] += float(cur_inv.detach())
            n_calls += 1
        # non-commutativite : negation et temps_futur
        a1, a2 = ACTION_ID["negation"], ACTION_ID["temps_present_futur"]
        seq12 = torch.tensor([condition_vector(a1, grav), condition_vector(a2, grav)],
                             dtype=torch.float32, device=device).unsqueeze(0).expand(n, -1, -1)
        seq21 = torch.tensor([condition_vector(a2, grav), condition_vector(a1, grav)],
                             dtype=torch.float32, device=device).unsqueeze(0).expand(n, -1, -1)
        c12 = model.action_encoder(seq12)[:, -1]
        c21 = model.action_encoder(seq21)[:, -1]
        p12 = model.predictor.step_single(z_src, c12)
        p21 = model.predictor.step_single(z_src, c21)
        diff = ((p12 - p21) ** 2).mean()
        hinge = F.relu(0.1 - diff)
        comp_parts["noncomm_hinge"] = float(hinge.detach())
        comp_parts["noncomm_diff"] = float(diff.detach())
        acc = acc + hinge
        l_comp = acc / n_calls
        for k in ("comp", "inv"):
            comp_parts[k] = comp_parts[k] / max(n_calls, 1)

    # --- SIGReg sur tous les latents du lot ---
    l_sig = z_words.new_zeros(())
    if use_sig:
        z_all = torch.cat([z_words[valid], z_src, z_tgt], dim=0)
        g = torch.Generator(device="cpu").manual_seed(int(gen_seed) % (2**63 - 1))
        l_sig = sigreg(z_all, generator=g)

    l_roll = l_roll_corpus + l_roll_bank
    total = jepa_weight * l_roll + comp_weight * l_comp + sig_weight * l_sig
    scalars = {
        "loss_jepa": float(total.detach()),
        "rollout_corpus": float(l_roll_corpus.detach()),
        "rollout_bank": float(l_roll_bank.detach()),
        "L_comp": float(l_comp.detach()),
        "sigreg": float(l_sig.detach()),
        **{f"comp_{k}": v for k, v in comp_parts.items()},
    }
    return total, scalars


def make_optimizer(model: PulseSGJEPA, phase: str):
    for p in model.base.parameters():
        p.requires_grad = (phase == "joint")
    for p in model.layer_params():
        p.requires_grad = True
    pg = []
    if phase == "joint":
        pg.append({"params": model.base_params(), "lr": LR_BASE})
    if model.layer_params():
        pg.append({"params": model.layer_params(), "lr": LR_LAYER})
    return torch.optim.AdamW(pg, weight_decay=0.01)


def sample_bank_ids(splits: dict, bank_cache: BankCache, n: int, gen_seed: int):
    train = set(splits["train_ids"])
    pool = [i for i in bank_cache.pair_ids if i in train]
    if not pool:
        return []
    g = torch.Generator(device="cpu").manual_seed(int(gen_seed) % (2**63 - 1))
    idx = torch.randint(0, len(pool), (min(n, len(pool)),), generator=g)
    return [pool[int(j)] for j in idx.tolist()]


def train_step(model: PulseSGJEPA, opt, tok, data, bank_cache: BankCache, splits: dict,
               sigreg: SIGReg, seed: int, batch_step: int, phase: str,
               *, step_index: int = 1, bank_batch: int = 16, n_anchors: int = 4,
               use_sig: bool = True, use_comp: bool = True,
               only_ce: bool = False) -> dict:
    """Un pas reel : lot BPE du corpus + paires du banc. Retourne les scalaires."""
    x, y, yl = token_batch(data, 8, 128, batch_step, seed=seed)
    word_index, n_words = word_index_batch(x, tok)
    bank_ids = sample_bank_ids(splits, bank_cache, bank_batch,
                               seed * 1_000_003 + batch_step * 17 + 5)
    opt.zero_grad(set_to_none=True)
    out = model(x, word_index=word_index, return_internals=True)
    ce = F.cross_entropy(out["logits"].reshape(-1, out["logits"].shape[-1]),
                         y.reshape(-1))
    if only_ce or model.variant in ("ctrl", "d_mlp384"):
        loss = ce
        scalars = {"CE_LM": float(ce.detach())}
    else:
        lj, scalars = compute_sgjepa_losses(
            model, out, bank_cache, bank_ids, sigreg,
            gen_seed=seed * 100_003 + batch_step * 31 + 7,
            n_anchors=n_anchors, use_sig=use_sig, use_comp=use_comp)
        loss = ce + lj
        scalars = {"CE_LM": float(ce.detach()), **scalars}
    loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
    opt.step()
    scalars.update({"loss": float(loss.detach()), "grad_norm": gnorm,
                    "bank_rows": len(bank_ids)})
    return scalars


def state_hash(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def run_training(args, model: PulseSGJEPA, tok, data, bank_cache, splits, sigreg,
                 phases, guard, log_fh, resume_state=None):
    """Boucle phases A/B avec reprise exacte. Retourne metriques."""
    metrics = {"stages": {}, "val_curve": {}, "events": []}
    start_phase = 0
    done_in_phase = 0
    if resume_state is not None:
        start_phase = int(resume_state["phase_idx"])
        done_in_phase = int(resume_state["phase_step"])
        if resume_state.get("stages"):
            metrics["stages"] = resume_state["stages"]
        if resume_state.get("events"):
            metrics["events"] = resume_state["events"]
    ckpt_path = Path(args.ckpt) if args.ckpt else (ROOT / "work" / "checkpoints" /
                                                   f"{args.arm}_s{args.seed}.pt")
    for pi in range(start_phase, len(phases)):
        phase, start_batch, n_steps, _ = phases[pi]
        if pi == start_phase:
            phase_step = done_in_phase
        else:
            phase_step = 0
        opt = make_optimizer(model, phase)
        if pi == start_phase and resume_state is not None and resume_state.get("opt") is not None:
            try:
                opt.load_state_dict(resume_state["opt"])
            except Exception:
                pass
        model.train()
        t0 = time.time()
        for step in range(phase_step + 1, n_steps + 1):
            scalars = train_step(
                model, opt, tok, data, bank_cache, splits, sigreg, args.seed,
                start_batch + step, phase, step_index=step,
                bank_batch=args.bank_batch, n_anchors=args.anchors,
                use_sig=not args.no_sig, use_comp=not args.no_comp,
            )
            if step <= 2 or step % args.log_every == 0 or step == n_steps:
                row = {"phase": phase, "step": step, "batch": start_batch + step,
                       "elapsed_s": time.time() - t0, "rss_gib": guard.peak,
                       **scalars}
                metrics["events"].append(row)
                if log_fh is not None:
                    log_fh.write(json.dumps(row) + "\n")
                    log_fh.flush()
                print(f"[{args.arm} s{args.seed} {phase}] {step}/{n_steps} "
                      f"loss {scalars['loss']:.4f} ce {scalars.get('CE_LM', float('nan')):.4f} "
                      f"roll {scalars.get('rollout_corpus', 0):.4f} "
                      f"comp {scalars.get('L_comp', 0):.4f} "
                      f"sig {scalars.get('sigreg', 0):.4f} "
                      f"g {scalars['grad_norm']:.3f} {time.time()-t0:.1f}s", flush=True)
            if args.ckpt_every > 0 and (step % args.ckpt_every == 0 or step == n_steps):
                save_checkpoint(ckpt_path, model, opt, args, pi, step, metrics)
        metrics["stages"][phase] = {
            "steps": n_steps, "start_batch": start_batch,
            "train_seconds": time.time() - t0,
            "gates": model.gates_info(),
        }
        save_checkpoint(ckpt_path, model, opt, args, pi, n_steps, metrics)
    return metrics


def save_checkpoint(path: Path, model, opt, args, phase_idx: int, phase_step: int,
                    metrics=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "variant": model.variant,
        "phase_idx": int(phase_idx),
        "phase_step": int(phase_step),
        "opt": opt.state_dict() if opt is not None else None,
        "seed": int(args.seed),
        "arm": args.arm,
        "args": vars(args),
        "stages": (metrics or {}).get("stages", {}),
        "events": (metrics or {}).get("events", []),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="sgjepa_gru")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--joint-steps", type=int, default=JOINT_STEPS)
    ap.add_argument("--frozen-steps", type=int, default=FROZEN_STEPS)
    ap.add_argument("--phase", choices=["both", "joint", "frozen"], default="both")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--out", default=str(ROOT / "mesures" / "mini_run.json"))
    ap.add_argument("--log", default=str(ROOT / "work" / "logs" / "mini_run.jsonl"))
    ap.add_argument("--bank-batch", type=int, default=16)
    ap.add_argument("--anchors", type=int, default=4)
    ap.add_argument("--no-sig", action="store_true")
    ap.add_argument("--no-comp", action="store_true")
    ap.add_argument("--accel", action="store_true",
                    help="activer l'accelerateur bit-exact (desactive par defaut)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    tok, data = load_inputs()
    splits = ensure_splits() if not (ROOT / "assets" / "splits_gravite.json").exists() else load_splits()
    bank_cache = BankCache(tok)
    base, _ = load_base_model(args.seed)
    if args.arm == "d_mlp384":
        model = DMLPModel(base)
    else:
        model = PulseSGJEPA(base, seed=args.seed, variant=args.arm, tok=tok)
    if args.accel:
        import accelerateur as acc
        acc.activer_modele(model.base)
    sigreg = SIGReg(256, 256, 17)
    phases = []
    if args.phase in ("both", "joint") and args.joint_steps > 0:
        phases.append(("joint", JOINT_START_BATCH, args.joint_steps, True))
    if args.phase in ("both", "frozen") and args.frozen_steps > 0 and args.arm != "ctrl":
        phases.append(("frozen", FROZEN_START_BATCH, args.frozen_steps, False))
    resume_state = None
    if args.resume:
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(resume_state["model"], strict=True)
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with MemoryGuard(f"sgjepa_{args.arm}_s{args.seed}") as guard:
        with log_path.open("a" if args.resume else "w", encoding="utf-8") as fh:
            metrics = run_training(args, model, tok, data, bank_cache, splits, sigreg,
                                   phases, guard, fh, resume_state=resume_state)
        peak = guard.stop()
    result = {
        "arm": args.arm, "seed": args.seed, "phase": args.phase,
        "joint_steps": args.joint_steps, "frozen_steps": args.frozen_steps,
        "params": model.param_groups_counts(),
        "gates": model.gates_info(),
        "stages": metrics["stages"],
        "events": metrics["events"],
        "total_seconds": time.time() - t0,
        "peak_rss_gib": max(peak, peak_rss_gib()),
        "state_hash": state_hash(model),
        "threads": args.threads,
        "loss": "CE_LM + 1,0*L_rollout + 0,5*L_comp + 0,18*SIGReg",
    }
    save_json(Path(args.out), result)
    print(f"[{args.arm} s{args.seed}] DONE {result['total_seconds']:.1f}s "
          f"peak {result['peak_rss_gib']:.3f} GiB hash {result['state_hash']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
