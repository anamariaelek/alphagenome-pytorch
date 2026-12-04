"""Stranded usage heads started from pretrained usage tracks (StrandMergedSpliceUsageHead)."""
import pandas as pd
import pytest
import torch

from alphagenome_pytorch.extensions.finetuning.heads import (
    StrandMergedSpliceUsageHead,
    create_splice_usage_finetuning_head,
    init_usage_head_from_pretrained,
    usage_track_rows,
)
from alphagenome_pytorch.heads import SpliceSitesUsageHead

C = 16  # embedding channels


def _metadata(tmp_path, names=("usage_A", "usage_B", "usage_C")):
    """Metadata CSV in the AlphaGenome layout: first column = row in the head; + rows, then - rows."""
    rows = [(i, n, "+", "OutputType.SPLICE_SITE_USAGE") for i, n in enumerate(names)]
    rows += [(len(names) + i, n, "-", "OutputType.SPLICE_SITE_USAGE") for i, n in enumerate(names)]
    rows += [(0, "junction_A", "+", "OutputType.SPLICE_JUNCTIONS")]
    df = pd.DataFrame(rows, columns=["", "name", "strand", "output_type"])
    path = tmp_path / "meta.csv"
    df.to_csv(path, index=False)
    return str(path)


def _head(stranded=True, n=2, orgs=3, in_channels=C):
    if stranded:
        return StrandMergedSpliceUsageHead(n, num_organisms=orgs, in_channels=in_channels)
    return create_splice_usage_finetuning_head(n, num_organisms=orgs)


def test_factory_switch():
    assert type(create_splice_usage_finetuning_head(3, 2)) is SpliceSitesUsageHead
    h = create_splice_usage_finetuning_head(3, 2, stranded=True)
    assert isinstance(h, StrandMergedSpliceUsageHead)
    assert h.conv.weight.shape[1] == 6


def test_usage_track_rows(tmp_path):
    meta = _metadata(tmp_path)
    labels = {"Brain_14": 0, "Testis_14": 1, "Liver_14": 2}
    rows = usage_track_rows(labels, {"brain": "usage_B", "Testis": "usage_C"}, meta)
    assert rows == {0: (1, 4), 1: (2, 5)}  # Liver has no track
    with pytest.raises(ValueError):
        usage_track_rows(labels, {"Brain": "usage_missing"}, meta)


def test_merge_and_output_shapes():
    torch.manual_seed(0)
    h = _head(n=2)
    emb = torch.randn(2, C, 7)
    org = torch.tensor([0, 2])
    out = h(emb, org, channels_last=True)
    assert out["logits"].shape == (2, 7, 2) and out["predictions"].shape == (2, 7, 2)
    assert out["track_mask"].shape == (2, 1, 2) and out["track_mask"].all()
    raw = h.conv(emb, org).float()
    up, um = torch.sigmoid(raw[:, :2]), torch.sigmoid(raw[:, 2:])
    expected = (1 - (1 - up) * (1 - um)).transpose(1, 2)
    torch.testing.assert_close(out["predictions"], expected, atol=1e-5, rtol=1e-4)
    ncl = h(emb, org, channels_last=False)
    assert ncl["logits"].shape == (2, 2, 7)


def test_extreme_logits_finite():
    h = _head(n=1, orgs=1)
    with torch.no_grad():
        h.conv.weight.zero_()
        h.conv.bias.copy_(torch.tensor([[-60.0, -60.0]]))
    out = h(torch.zeros(1, C, 3), torch.tensor([0]))
    assert torch.isfinite(out["logits"]).all()
    with torch.no_grad():
        h.conv.bias.copy_(torch.tensor([[60.0, 60.0]]))
    out = h(torch.zeros(1, C, 3), torch.tensor([0]))
    assert torch.isfinite(out["logits"]).all()
    assert (out["predictions"] > 0.999).all()


def test_init_copies_pretrained_rows_and_matches_strand(tmp_path):
    torch.manual_seed(1)
    n_tracks = 3
    pre = SpliceSitesUsageHead(in_channels=C, num_output_tracks=2 * n_tracks, num_organisms=2)
    state = {k: v.clone() for k, v in pre.state_dict().items()}
    rows = usage_track_rows({"Brain_14": 0, "Heart_14": 1}, {"Brain": "usage_B", "Heart": "usage_A"},
                            _metadata(tmp_path))
    h = _head(n=2, orgs=3)
    done = init_usage_head_from_pretrained(h, state, rows, organism_init={0: 0, 1: 1, 2: 0})
    assert done == [0, 1]
    for org, src in [(0, 0), (1, 1), (2, 0)]:
        for cond, (p, m) in rows.items():
            assert torch.equal(h.conv.weight[org, cond], state["conv.weight"][src, p])
            assert torch.equal(h.conv.weight[org, 2 + cond], state["conv.weight"][src, m])
            assert torch.equal(h.conv.bias[org, 2 + cond], state["conv.bias"][src, m])

    # With the opposite strand's output ~0 (as the pretrained head predicts at sites),
    # the merged usage is the strand-matched pretrained usage.
    with torch.no_grad():
        pre.conv.bias[:, n_tracks:] -= 30.0  # all - outputs ~0
        state = {k: v.clone() for k, v in pre.state_dict().items()}
    init_usage_head_from_pretrained(h, state, rows, organism_init={0: 0, 1: 1, 2: 0})
    emb = torch.randn(1, C, 5)
    org = torch.tensor([0])
    target = pre(emb, org, channels_last=True)["predictions"][..., [p for p, _ in rows.values()]]
    torch.testing.assert_close(h(emb, org)["predictions"], target, atol=1e-5, rtol=1e-4)


def test_gradients_flow():
    h = _head(n=2)
    out = h(torch.randn(1, C, 4), torch.tensor([1]))
    out["logits"].sum().backward()
    assert h.conv.weight.grad is not None and torch.isfinite(h.conv.weight.grad).all()
    assert h.conv.weight.grad[1].abs().sum() > 0 and h.conv.weight.grad[0].abs().sum() == 0
