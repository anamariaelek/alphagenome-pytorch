"""Optimizer param groups for head_lr_mult / junction_head_lr_mult (scripts/finetune_splice.py)."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch.nn as nn

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "finetune_splice.py"


@pytest.fixture(scope="module")
def build_param_groups():
    spec = importlib.util.spec_from_file_location("finetune_splice_under_test", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.build_param_groups


class _Model(nn.Module):
    def __init__(self, junction: bool = True):
        super().__init__()
        self.trunk = nn.Linear(4, 4)
        self.splice_sites_usage_head = nn.Linear(4, 2)
        if junction:
            self.splice_sites_junction_head = nn.Linear(4, 3)


def _ids(group):
    return {id(p) for p in group["params"]}


def test_all_ones_is_passthrough(build_param_groups):
    m = _Model()
    params = list(m.parameters())
    groups, desc = build_param_groups(m, params, 1e-3)
    assert groups is params and desc is None


def test_shared_multiplier_keeps_two_group_layout(build_param_groups):
    m = _Model()
    groups, _ = build_param_groups(m, list(m.parameters()), 1e-3, head_lr_mult=10)
    assert len(groups) == 2
    assert _ids(groups[0]) == {id(p) for p in m.trunk.parameters()}
    heads = {id(p) for p in m.splice_sites_usage_head.parameters()} | {
        id(p) for p in m.splice_sites_junction_head.parameters()}
    assert _ids(groups[1]) == heads
    assert groups[1]["lr"] == pytest.approx(1e-2)


def test_separate_junction_multiplier(build_param_groups):
    m = _Model()
    groups, desc = build_param_groups(
        m, list(m.parameters()), 1e-3, head_lr_mult=10, junction_head_lr_mult=1)
    assert [g["lr"] for g in groups] == pytest.approx([1e-3, 1e-2, 1e-3])
    assert _ids(groups[1]) == {id(p) for p in m.splice_sites_usage_head.parameters()}
    assert _ids(groups[2]) == {id(p) for p in m.splice_sites_junction_head.parameters()}
    assert "junction heads" in desc


def test_no_junction_head_drops_empty_group(build_param_groups):
    m = _Model(junction=False)
    groups, _ = build_param_groups(
        m, list(m.parameters()), 1e-3, head_lr_mult=10, junction_head_lr_mult=1)
    assert len(groups) == 2
