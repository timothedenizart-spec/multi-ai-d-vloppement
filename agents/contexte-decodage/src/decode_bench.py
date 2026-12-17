"""Banc de décodage : glouton 1 jeton/passe vs spéculatif MTP (brouillon + vérification).

Mesure les jetons/s (temps de boucle uniquement), le pic RSS, le taux d'acceptation et
vérifie que la sortie spéculative est identique jeton à jeton à la sortie gloutonne du
même modèle. Prompts : 6 extraits fixes de test_large_v3 (32 jetons d'entrée, 48 jetons
générés, longueur totale <= 80 < 128, donc aucune troncature de contexte).

Deux variantes spéculatives sont mesurées :
- `spec` (principale, deux passes par tour) : passe socle sur le contexte pour obtenir
  l'état caché + d1 = argmax socle, 3 brouillons de la tête MTP, puis passe de
  vérification sur contexte + 4 brouillons (1 passe de vérification + 1 passe contexte
  par tour, max 5 jetons émis par tour) ;
- `spec_rollforward` (variante EAGLE testée) : la passe de vérification fournit l'état
  caché au dernier jeton traité, la tête avance avec le jeton émis et propose 3
  brouillons ; une seule passe socle par tour, mais brouillons de tête seulement.
"""
from __future__ import annotations

import argparse
import csv
import time

import torch

from common import ROOT, load_inputs, make_cfg, peak_rss_gib, rss_gib, save_json
from pulse.langue import build_model
from ctx_model import PulseMTP, PulseRef

N_PROMPTS = 8
PROMPT_LEN = 32
GEN_TOKENS = 48
MTP_ARMS = ("mtp", "mtp_detach")


def fixed_prompts(tok) -> list[list[int]]:
    rows = list(csv.DictReader((ROOT / "assets" / "test_large_v3.csv").open(encoding="utf-8")))
    prompts = []
    for row in rows:
        ids = tok.encode(row["text"])
        if len(ids) >= PROMPT_LEN + 8:
            prompts.append(ids[:PROMPT_LEN])
        if len(prompts) >= N_PROMPTS:
            break
    if len(prompts) < N_PROMPTS:
        raise RuntimeError("not enough prompts")
    return prompts


def build_model_for(arm: str, seed: int):
    payload = torch.load(ROOT / "work" / "full" / f"{arm}_s{seed}.pt",
                         map_location="cpu", weights_only=False)
    state = payload["state"] if "state" in payload else payload["model"]
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    if arm == "ctrl":
        model = base
    elif arm == "ref":
        model = PulseRef(base, seed=seed, hidden=384)
    elif arm in MTP_ARMS:
        model = PulseMTP(base, depth=payload.get("depth") or 3, hidden=96)
    else:
        raise ValueError(arm)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@torch.no_grad()
def greedy_generate(model, prompt: list[int], gen_tokens: int):
    ctx = list(prompt)
    out = []
    t0 = time.perf_counter()
    c0 = time.process_time()
    for _ in range(gen_tokens):
        x = torch.tensor([ctx], dtype=torch.long)
        logits = model(x)["logits"][0, -1]
        nxt = int(logits.argmax())
        ctx.append(nxt)
        out.append(nxt)
    return out, time.perf_counter() - t0, time.process_time() - c0


@torch.no_grad()
def spec_generate_2pass(model: PulseMTP, prompt: list[int], gen_tokens: int):
    """Deux passes socle par tour : contexte (d1 + h) puis vérification (L+4)."""
    ctx = list(prompt)
    out: list[int] = []
    n_ver = n_drafted = n_accepted = n_full = 0
    t0 = time.perf_counter()
    c0 = time.process_time()
    while len(out) < gen_tokens:
        x = torch.tensor([ctx], dtype=torch.long)
        base_out = model.base(x, return_aux=True)
        logits_last = base_out["logits"][0, -1]
        h_last = base_out["hidden"][0, -1:]
        aux_last = base_out["aux_logits"][0, -1:]
        d1 = logits_last.argmax().reshape(1)
        drafts = model.draft(h_last, d1, aux_last)  # [d1] + depth brouillons tête
        draft_ids = [int(t.item()) for t in drafts]
        full = torch.tensor([ctx + draft_ids], dtype=torch.long)
        ver = model.base(full)["logits"][0]
        base_pos = len(ctx) - 1
        k = len(draft_ids)
        main_preds = [int(ver[base_pos + i].argmax()) for i in range(k)]
        bonus = int(ver[base_pos + k].argmax())
        emitted = []
        acc = 0
        for i, d in enumerate(draft_ids):
            if main_preds[i] == d:
                emitted.append(d)
                acc += 1
            else:
                emitted.append(main_preds[i])
                break
        else:
            emitted.append(bonus)
            n_full += 1
        out.extend(emitted)
        ctx.extend(emitted)
        n_ver += 1
        n_drafted += k
        n_accepted += acc
    elapsed = time.perf_counter() - t0
    cpu = time.process_time() - c0
    out = out[:gen_tokens]
    stats = {
        "verification_rounds": n_ver,
        "draft_tokens_offered": n_drafted,
        "draft_tokens_accepted": n_accepted,
        "accept_rate_per_draft": n_accepted / max(n_drafted, 1),
        "mean_tokens_per_round": gen_tokens / max(n_ver, 1),
        "full_accept_rounds": n_full,
    }
    return out, elapsed, cpu, stats


@torch.no_grad()
def _roll_drafts(model: PulseMTP, h_start: torch.Tensor, prev_tok: torch.Tensor,
                 aux_prior: torch.Tensor):
    z = h_start
    tok = prev_tok
    drafts = []
    for j in range(model.head.depth):
        z, logits = model.head.forward_step(z, tok, model.base, j, aux_prior=aux_prior)
        tok = logits.argmax(dim=-1)
        drafts.append(tok)
    return drafts


@torch.no_grad()
def spec_generate_rollforward(model: PulseMTP, prompt: list[int], gen_tokens: int):
    """Une passe socle par tour : l'état caché de la vérification sert au tour suivant."""
    ctx = list(prompt)
    out: list[int] = []
    n_ver = n_drafted = n_accepted = n_full = 0
    t0 = time.perf_counter()
    c0 = time.process_time()
    x = torch.tensor([ctx], dtype=torch.long)
    init = model.base(x, return_aux=True)
    h_seed = init["hidden"][0, -1:]
    aux_seed = init["aux_logits"][0, -1:]
    d1 = init["logits"][0, -1].argmax().reshape(1)
    drafts = model.draft(h_seed, d1, aux_seed)
    while len(out) < gen_tokens:
        draft_ids = [int(t.item()) for t in drafts]
        full = torch.tensor([ctx + draft_ids], dtype=torch.long)
        ver = model.base(full, return_aux=True)
        logits = ver["logits"][0]
        base_pos = len(ctx) - 1
        k = len(draft_ids)
        main_preds = [int(logits[base_pos + i].argmax()) for i in range(k)]
        bonus = int(logits[base_pos + k].argmax())
        emitted = []
        acc = 0
        mismatch = False
        for i, d in enumerate(draft_ids):
            if main_preds[i] == d:
                emitted.append(d)
                acc += 1
            else:
                emitted.append(main_preds[i])
                mismatch = True
                break
        if not mismatch:
            emitted.append(bonus)
            n_full += 1
        out.extend(emitted)
        n_ver += 1
        n_drafted += k
        n_accepted += acc
        processed = base_pos + acc
        h_proc = ver["hidden"][0, processed:processed + 1]
        aux_proc = ver["aux_logits"][0, processed:processed + 1]
        last_tok = emitted[-1]
        ctx.extend(emitted)
        if len(out) >= gen_tokens:
            break
        drafts = _roll_drafts(model, h_proc, torch.tensor([last_tok], dtype=torch.long), aux_proc)
    elapsed = time.perf_counter() - t0
    cpu = time.process_time() - c0
    out = out[:gen_tokens]
    stats = {
        "verification_rounds": n_ver,
        "draft_tokens_offered": n_drafted,
        "draft_tokens_accepted": n_accepted,
        "accept_rate_per_draft": n_accepted / max(n_drafted, 1),
        "mean_tokens_per_round": gen_tokens / max(n_ver, 1),
        "full_accept_rounds": n_full,
    }
    return out, elapsed, cpu, stats


def bench_seed(seed: int, arms: list[str]) -> dict:
    torch.set_num_threads(1)
    tok, _ = load_inputs()
    prompts = fixed_prompts(tok)
    result = {"seed": seed, "n_prompts": len(prompts), "prompt_len": PROMPT_LEN,
              "gen_tokens": GEN_TOKENS, "total_tokens": len(prompts) * GEN_TOKENS,
              "threads": 1, "arms": {}}
    for arm in arms:
        model = build_model_for(arm, seed)
        rss0 = rss_gib()
        outs = []
        tot_w = tot_c = 0.0
        tot_tokens = 0
        for p in prompts:
            out, dw, dc = greedy_generate(model, p, GEN_TOKENS)
            outs.append(out)
            tot_w += dw
            tot_c += dc
            tot_tokens += len(out)
        entry = {
            "greedy_tokens_per_s": tot_tokens / max(tot_w, 1e-9),
            "greedy_cpu_tokens_per_s": tot_tokens / max(tot_c, 1e-9),
            "greedy_seconds": tot_w,
            "rss_gib_before": rss0,
            "rss_gib_after_greedy": rss_gib(),
        }
        if arm in MTP_ARMS:
            for variant, fn in (("spec", spec_generate_2pass),
                                ("spec_rollforward", spec_generate_rollforward)):
                tot_sw = tot_sc = 0.0
                stats_all = []
                exact = True
                for p, gold in zip(prompts, outs):
                    sout, dw, dc, st = fn(model, p, GEN_TOKENS)
                    tot_sw += dw
                    tot_sc += dc
                    stats_all.append(st)
                    if sout != gold:
                        exact = False
                n_drafted = sum(s["draft_tokens_offered"] for s in stats_all)
                n_acc = sum(s["draft_tokens_accepted"] for s in stats_all)
                n_rounds = sum(s["verification_rounds"] for s in stats_all)
                entry.update({
                    f"{variant}_tokens_per_s": tot_tokens / max(tot_sw, 1e-9),
                    f"{variant}_cpu_tokens_per_s": tot_tokens / max(tot_sc, 1e-9),
                    f"{variant}_seconds": tot_sw,
                    f"{variant}_speedup_vs_own_greedy": tot_w / max(tot_sw, 1e-9),
                    f"{variant}_cpu_speedup_vs_own_greedy": tot_c / max(tot_sc, 1e-9),
                    f"{variant}_exact_equal_greedy": exact,
                    f"{variant}_verification_rounds": n_rounds,
                    f"{variant}_draft_tokens_offered": n_drafted,
                    f"{variant}_draft_tokens_accepted": n_acc,
                    f"{variant}_accept_rate_per_draft": n_acc / max(n_drafted, 1),
                    f"{variant}_mean_tokens_per_round": tot_tokens / max(n_rounds, 1),
                })
            entry["rss_gib_after_spec"] = rss_gib()
        entry["peak_rss_gib"] = max(peak_rss_gib(), rss_gib())
        result["arms"][arm] = entry
        del model
        print(f"[decode s{seed}] {arm}: {entry}", flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--arms", default="ctrl,ref,mtp")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for seed in seeds:
        out_path = ROOT / "mesures" / f"decode_s{seed}.json"
        if args.skip_existing and out_path.exists():
            print(f"[decode] skip seed {seed}", flush=True)
            continue
        res = bench_seed(seed, arms)
        save_json(out_path, res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
