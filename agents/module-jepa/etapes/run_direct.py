"""Execution normale directe de la brique JEPA (un seul processus, sans moteur).

Produit les memes sorties que l'execution par etapes, pour la comparaison d'invariance,
et mesure le temps total et le pic RSS du processus.
"""

import time

_T0 = time.perf_counter()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", default=None)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "runs", "direct"))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--eval-batches", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F

    import brick
    from pulse import metrics
    from pulse_essaim import ckpt

    prepared = a.prepared or brick.default_prepared()
    cfg = dict(brick.CONFIG)
    if a.steps is not None:
        cfg["steps"] = int(a.steps)
    if a.eval_batches is not None:
        cfg["eval_batches"] = int(a.eval_batches)
    os.makedirs(a.out_dir, exist_ok=True)
    brick.setup_threads(a.threads)

    data = brick.build_data(prepared, cfg)
    eval_batches = data["eval_batches"]
    train_batches = data["train_batches"]
    cpt = float(data["chars_per_token_val"])
    t_compute0 = time.perf_counter()

    # 1. modele identique (graine identique)
    lm, jepa, opt = brick.build_models(cfg)

    # 2. blanchiment initial (methode normale du module)
    lam_min, lam_max = brick.whiten_hiddens_direct(lm, jepa, data["whiten_idx"])
    whitening = np.concatenate([
        jepa.lat_mu.detach().numpy().reshape(-1),
        jepa.W.detach().numpy().reshape(-1),
    ])
    ckpt.save_npy(os.path.join(a.out_dir, "whitening.npy"), whitening)

    # 3. encodage cible (boucle normale sur les lots fixes)
    targets = brick.direct_encode_targets(lm, jepa, eval_batches)
    ckpt.save_npy(os.path.join(a.out_dir, "targets.npy"), targets)

    # 4. prediction latente (boucle normale) + perte latente
    zh_t, zp_t = brick.direct_predict_tensors(lm, jepa, eval_batches)
    zt_t = torch.from_numpy(np.ascontiguousarray(targets)).float()
    loss = brick.latent_loss_from_tensors(zh_t, zt_t, zp_t, jepa, cfg)
    ckpt.save_npy(os.path.join(a.out_dir, "z_hats.npy"), zh_t.numpy().astype("<f4"))
    ckpt.save_npy(os.path.join(a.out_dir, "z_pool.npy"), zp_t.numpy().astype("<f4"))
    ckpt.save_json(os.path.join(a.out_dir, "latent_loss.json"), loss)

    # 5. cooperation avec le reseau : pas d'entrainement aux_sh (chemin normal jepa(h=h))
    steps_metrics = []
    whiten_lam = []
    for step in range(int(cfg["steps"])):
        m = brick.train_step(lm, jepa, opt, train_batches[step], step, cfg, target_fn=None)
        steps_metrics.append(m)
        if (step + 1) % int(cfg["whiten_every"]) == 0:
            whiten_lam.append(brick.whiten_hiddens_direct(lm, jepa, data["whiten_idx"]))

    # 6. evaluation finale (metrics.eval_loss normale + meme accumulation float64)
    lm.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for b in eval_batches:
            x = torch.as_tensor(b[:, :-1], dtype=torch.long)
            y = torch.as_tensor(b[:, 1:], dtype=torch.long)
            logits = lm(x)
            l = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            tot += l.item() * y.numel()
            n += y.numel()
    eval_list = [eval_batches[u] for u in range(eval_batches.shape[0])]
    loss_normal = metrics.eval_loss(lm, eval_list)
    mean_nats = tot / n
    ev = {
        "loss_nats_per_token": float(mean_nats),
        "nats_sum": float(tot),
        "n_tokens": int(n),
        "bpc": float(metrics.bpc_from_nats(mean_nats, cpt)),
        "step": int(cfg["steps"]),
    }
    ckpt.save_json(os.path.join(a.out_dir, "eval.json"), ev)
    brick.save_state(os.path.join(a.out_dir, "final_state.pt"), lm, jepa, opt, int(cfg["steps"]))

    wall_compute = time.perf_counter() - t_compute0
    wall_total = time.perf_counter() - _T0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    from pulse_essaim.measure import vmhwm_bytes

    res = {
        "mode": "direct",
        "config": cfg,
        "prepared": os.path.abspath(prepared),
        "wall_s": round(wall_total, 4),
        "compute_s": round(wall_compute, 4),
        "peak_rss_bytes": int(rss),
        "vmhwm_bytes": int(vmhwm_bytes()),
        "lam_min_initial": lam_min,
        "lam_max_initial": lam_max,
        "lam_apres_pas": whiten_lam,
        "latent_loss": loss,
        "eval": ev,
        "eval_loss_normal": float(loss_normal),
        "eval_identique_a_la_boucle": bool(loss_normal == mean_nats),
        "steps": steps_metrics,
    }
    brick.write_json(os.path.join(a.out_dir, "direct.json"), res)
    print(json.dumps({k: res[k] for k in ("wall_s", "compute_s", "peak_rss_bytes", "eval_identique_a_la_boucle")},
                     ensure_ascii=False))
    print("direct ->", a.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
