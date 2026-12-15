"""Tests de la version etapes + paquets de la brique neurones tagues + routeur."""
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pulse_etapes.common import (  # noqa: E402
    FULL_CFG, HALO, build_initial_state, load_model_from_state,
    packet_descriptors, packet_predict, packet_tag_mean,
)
from pulse_etapes.direct import run_direct_full  # noqa: E402
from pulse.model import PulseNet  # noqa: E402
from pulse.tasks import N_OUT, build_tasks  # noqa: E402
from pulse import router as router_mod  # noqa: E402
from pulse_etapes.run_checks import (  # noqa: E402
    check_garde_disque, check_invariance_multi_paquets, check_reduction_ordonnee,
)


@pytest.fixture(scope="module")
def tasks():
    return build_tasks(0)


def test_reduction_ordonnee_exacte(tmp_path):
    r = check_reduction_ordonnee(tmp_path)
    assert r["ok"], r


def test_garde_disque_refuse_avant_calcul(tmp_path):
    r = check_garde_disque(tmp_path)
    assert r["ok"], r


def test_invariance_multi_paquets(tmp_path):
    torch.set_num_threads(1)
    r = check_invariance_multi_paquets(tmp_path)
    assert r["ok"], r


def test_paquet_unique_par_defaut_pour_petites_taches(tmp_path, tasks):
    torch.set_num_threads(1)
    task = tasks[0]
    net = PulseNet(n_out=N_OUT, h=64, seed=0)
    mask = net.active_mask(task.idx, HALO)
    mean, summ = packet_tag_mean(net, task, mask, tmp_path / "tag")
    assert mean.shape == (64,)
    assert summ["packets"] == 1
    assert summ["max_packet_units"] == 64
    pred, acc, ps = packet_predict(net, task, mask, "test", FULL_CFG.comm,
                                   tmp_path / "pred")
    assert ps["packets"] == 1 and ps["max_packet_units"] == 256
    assert pred.shape == (256,) and 0.0 <= acc <= 1.0


def test_miroir_direct_egal_run_arm():
    import pulse.tasks as T
    from pulse.harness import ArmCfg, run_arm
    torch.set_num_threads(1)
    T._PROTOS = None
    r = run_arm(ArmCfg("full"), build_tasks(0), seed=0, verbose=False)
    T._PROTOS = None
    d = run_direct_full(0)
    assert {int(k): list(v) for k, v in r["tags"].items()} == d["tags"]
    assert r["learning"] == d["learning"]
    assert r["retention"] == d["retention"]
    assert r["routing"] == d["routing"]
    assert r["router_acc"] == d["router_acc"]
