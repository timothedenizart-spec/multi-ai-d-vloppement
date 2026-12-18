"""Re-evaluation independante des checkpoints + test de fuite intra-mot.

1. Reproduit le bpc publie (large / externe / val_sub256) pour ctrl, d_mlp384, sgjepa_gru s0
   (et causal pour sgjepa s0-s2).
2. Compare l'evaluation publiee (agregation par mot entiere = moyenne des h_pre de TOUS les
   tokens du mot, y compris ceux apres la position lue) a une variante CAUSALE (moyenne des
   h_pre du mot jusqu'a la position lue seulement) : la difference mesure la fuite intra-mot.
3. Evalue le socle seul (injection contournee) du checkpoint sgjepa_gru.
4. Verifie porte init 0 (logits identiques au socle) et compteurs de parametres.

Usage : python src/verif_eval.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
WORKTREE = AGENT.parents[1]
WS = WORKTREE.parent
RUNS_AGENT = WORKTREE / "agents" / "sg-jepa-runs"
SRC = RUNS_AGENT / "src"
sys.path.insert(0, str(SRC))
os.environ.setdefault("SGJEPA_WORKSPACE", str(WS))

from common import (  # noqa: E402
    MemoryGuard, evaluate_phrases_batched, evaluate_val_batched, load_base_model,
    load_clean_rows, load_inputs, save_json,
)
from sgjepa_data import word_index_batch  # noqa: E402
from sgjepa_model import PulseSGJEPA  # noqa: E402
from train_sgjepa import DMLPModel  # noqa: E402

CK = RUNS_AGENT / "work" / "checkpoints"
if not CK.exists():
    CK = WS / "sg-jepa-runs" / "agents" / "sg-jepa-runs" / "work" / "checkpoints"


def causal_pool(h: torch.Tensor, wi: torch.Tensor) -> torch.Tensor:
    """Moyenne causale par mot : a la position t, moyenne des h des tokens du meme mot <= t."""
    b, L, d = h.shape
    out = torch.zeros_like(h)
    for bi in range(b):
        # accumule par id de mot
        sums = {}
        cnts = {}
        for t in range(L):
            w = int(wi[bi, t].item())
            if w < 0:
                continue
            vec = h[bi, t]
            if w in sums:
                sums[w] = sums[w] + vec
                cnts[w] += 1
            else:
                sums[w] = vec
                cnts[w] = 1
            out[bi, t] = sums[w] / cnts[w]
    return out


def make_logits_fn(model, tok, mode):
    """Retourne une fonction x -> logits selon le mode d'evaluation."""
    base = model.base

    @torch.no_grad()
    def fn(x):
        wi, nw = word_index_batch(x, tok)
        if mode == "standard_model":
            if isinstance(model, DMLPModel):
                return model(x)["logits"]
            return model(x, word_index=wi)["logits"]
        if mode == "base_only":
            return base(x)["logits"]
        # variantes PulseSGJEPA sgjepa_gru
        h_pre = base.emb(x)
        h_pre = h_pre + base.memory(h_pre)
        if mode == "causal":
            s = causal_pool(h_pre, wi)
            z = model.word_encoder(s)
            r = model.injector(z)
            mask = (wi >= 0).to(h_pre.dtype).unsqueeze(-1)
            h = h_pre + r * mask
        elif mode == "no_inject":
            h = h_pre
        else:
            raise ValueError(mode)
        ctm = base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = base.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(base.branches, base.gates)):
            h = h + gate * branch(base.ortho.project_out(h, n_locked=k))
        if base.adapter is not None:
            h = h + base.adapter(h)
        return base.head(base.norm(h)) + base.aux_scale * ctm["logits"].mean(dim=1)

    return fn


def eval_bpc(fn, tok, data, with_val_sub=False):
    out = {}
    for kind, key in (("large", "large"), ("ext", "ext")):
        rows = load_clean_rows(kind)
        r = evaluate_phrases_batched(None, tok, rows, batch_size=16,
                                     word_index_fn=lambda x, fn=fn: fn)
        # evaluate_phrases_batched attend un modele PyTorch ; on passe par un adaptateur
        out[key] = r
    return out


@torch.no_grad()
def eval_bpc_fn(fn, tok, data, with_val_sub=False, with_val_full=False):
    """Version directe de l'evaluation bpc (meme protocole que common.py)."""
    res = {}
    for kind, key in (("large", "large"), ("ext", "ext")):
        rows = load_clean_rows(kind)
        items = []
        for row in rows:
            ids, lens = tok.encode_with_lengths(row["text"])
            items.append((ids[:-1], ids[1:], lens[1:]))
        items.sort(key=lambda z: len(z[0]))
        total_nll = total_chars = total_tokens = 0
        for i in range(0, len(items), 16):
            chunk = items[i:i + 16]
            ml = max(len(x) for x, _, _ in chunk)
            xs, ys, yls = [], [], []
            for x, y, yl in chunk:
                pad = ml - len(x)
                xs.append(x + [0] * pad)
                ys.append(y + [0] * pad)
                yls.append(yl + [0] * pad)
            xt = torch.tensor(xs, dtype=torch.long)
            yt = torch.tensor(ys, dtype=torch.long)
            ylt = torch.tensor(yls, dtype=torch.long)
            logits = fn(xt)
            logp = F.log_softmax(logits, dim=-1)
            nll = -logp.gather(-1, yt.unsqueeze(-1)).squeeze(-1)
            real = ylt > 0
            total_nll += float((nll * real).sum())
            total_tokens += int(real.sum())
            total_chars += int(ylt.sum())
        res[key] = {"bpc": total_nll / (total_chars * 0.6931471805599453),
                    "tokens": total_tokens, "chars": total_chars, "phrases": len(rows)}
    if with_val_sub:
        ids, lens = data.val_ids, data.val_lens
        n_windows = ids.numel() // 129
        count = min(256, n_windows)
        starts = [int(i * n_windows / count) * 129 for i in range(count)]
        xs = torch.stack([ids[s:s + 128] for s in starts])
        ys = torch.stack([ids[s + 1:s + 129] for s in starts])
        yls = torch.stack([lens[s + 1:s + 129] for s in starts])
        total_nll = total_chars = total_tokens = 0
        for i in range(0, count, 8):
            logits = fn(xs[i:i + 8])
            y = ys[i:i + 8]
            yl = yls[i:i + 8]
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                  reduction="sum")
            total_nll += float(nll)
            total_tokens += int(y.numel())
            total_chars += int(yl.sum())
        res["val_sub256"] = {"bpc": total_nll / (total_chars * 0.6931471805599453),
                             "tokens": total_tokens}
    if with_val_full:
        ids, lens = data.val_ids, data.val_lens
        n_windows = ids.numel() // 129
        starts = list(range(n_windows))
        # trop long ici : on ne fait que val_sub par defaut
    return res


def load_model(arm, seed, tok):
    base, _ = load_base_model(seed)
    if arm == "d_mlp384":
        m = DMLPModel(base)
    else:
        m = PulseSGJEPA(base, seed=seed, variant=arm, tok=tok)
    payload = torch.load(CK / f"{arm}_s{seed}.pt", map_location="cpu", weights_only=False)
    m.load_state_dict(payload["model"], strict=True)
    m.eval()
    return m, payload


@torch.no_grad()
def leak_position_stats(tok, data):
    """Part des positions dont la cible y[t]=x[t+1] appartient au meme mot que x[t]."""
    stats = {}
    for kind in ("large", "ext"):
        rows = load_clean_rows(kind)
        tot = same = multi = 0
        for row in rows:
            ids, _ = tok.encode_with_lengths(row["text"])
            if len(ids) < 2:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long)
            wi, _ = word_index_batch(x, tok)
            a = wi[0, :-1]
            b = wi[0, 1:]
            mask = (a >= 0) & (b >= 0)
            tot += int(mask.sum())
            same += int(((a == b) & mask).sum())
        stats[kind] = {"positions_predites": tot,
                       "cible_dans_meme_mot": same,
                       "fraction_fuite_intra_mot": same / max(tot, 1)}
    # fenetres val_sub256
    ids, _ = data.val_ids, data.val_lens
    n_windows = ids.numel() // 129
    starts = [int(i * n_windows / 256) * 129 for i in range(256)]
    tot = same = 0
    for s in starts:
        x = ids[s:s + 128].unsqueeze(0)
        wi, _ = word_index_batch(x, tok)
        a = wi[0, :-1]
        b = wi[0, 1:]
        mask = (a >= 0) & (b >= 0)
        tot += int(mask.sum())
        same += int(((a == b) & mask).sum())
    stats["val_sub256"] = {"positions_predites": tot,
                           "cible_dans_meme_mot": same,
                           "fraction_fuite_intra_mot": same / max(tot, 1)}
    return stats


def main() -> int:
    torch.set_num_threads(1)
    tok, data = load_inputs()
    out = {"commands": "python src/verif_eval.py", "bpc_eval": {}, "leak_positions": {},
           "init_gate0": {}, "params": {}}
    with MemoryGuard("verif_eval") as guard:
        # ---- init porte 0 et compteurs (depuis base_s0 non entrainee) ----
        base0, _ = load_base_model(0)
        base0.eval()
        fresh = PulseSGJEPA(base0, seed=0, variant="sgjepa_gru", tok=tok)
        fresh.eval()
        torch.manual_seed(0)
        xb = torch.randint(0, 1024, (2, 64))
        wi, _ = word_index_batch(xb, tok)
        dmax = float((fresh(xb, word_index=wi)["logits"] - base0(xb)["logits"]).abs().max())
        out["init_gate0"] = {
            "max_abs_diff_logits_init_vs_base": dmax,
            "gate_norm_at_init": float(fresh.injector.gate.norm()),
            "params": fresh.param_groups_counts(),
        }

        # ---- sgjepa s0 : reproduction publiee, causal, sans injection ----
        m, payload = load_model("sgjepa_gru", 0, tok)
        pub = json.loads((RUNS_AGENT / "mesures" / "runs" / "eval_sgjepa_gru_s0.json").read_text(encoding="utf-8"))
        std = eval_bpc_fn(make_logits_fn(m, tok, "standard_model"), tok, data, with_val_sub=True)
        std["published"] = {
            "large": pub["bpc"]["test_bpc_large"], "ext": pub["bpc"]["test_bpc_ext"],
            "val_sub256": pub["bpc"]["val_bpc_sub256"],
        }
        out["bpc_eval"]["sgjepa_gru_s0_standard"] = std
        out["bpc_eval"]["sgjepa_gru_s0_causal"] = eval_bpc_fn(
            make_logits_fn(m, tok, "causal"), tok, data, with_val_sub=True)
        out["bpc_eval"]["sgjepa_gru_s0_base_only"] = eval_bpc_fn(
            make_logits_fn(m, tok, "base_only"), tok, data, with_val_sub=True)

        # ---- s1, s2 : causal vs publie (large/ext) ----
        for s in (1, 2):
            ms, _ = load_model("sgjepa_gru", s, tok)
            pubs = json.loads((RUNS_AGENT / "mesures" / "runs" / f"eval_sgjepa_gru_s{s}.json").read_text(encoding="utf-8"))
            st = eval_bpc_fn(make_logits_fn(ms, tok, "standard_model"), tok, data)
            st["published"] = {"large": pubs["bpc"]["test_bpc_large"], "ext": pubs["bpc"]["test_bpc_ext"]}
            out["bpc_eval"][f"sgjepa_gru_s{s}_standard"] = st
            out["bpc_eval"][f"sgjepa_gru_s{s}_causal"] = eval_bpc_fn(
                make_logits_fn(ms, tok, "causal"), tok, data)

        # ---- ctrl et d_mlp s0 : reproduction du publie ----
        for arm in ("ctrl", "d_mlp384"):
            ma, _ = load_model(arm, 0, tok)
            puba = json.loads((RUNS_AGENT / "mesures" / "runs" / f"eval_{arm}_s0.json").read_text(encoding="utf-8"))
            st = eval_bpc_fn(make_logits_fn(ma, tok, "standard_model"), tok, data)
            st["published"] = {"large": puba["bpc"]["test_bpc_large"], "ext": puba["bpc"]["test_bpc_ext"]}
            out["bpc_eval"][f"{arm}_s0_standard"] = st

        out["leak_positions"] = leak_position_stats(tok, data)
        out["peak_rss_gib"] = guard.peak

    save_json(AGENT / "mesures" / "verif_eval.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
