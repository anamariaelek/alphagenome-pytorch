"""Unit tests for distillation from the frozen pretrained model (splice_distill.py)."""

from __future__ import annotations

import math

import pytest
import torch

from alphagenome_pytorch.extensions.finetuning.splice_distill import (
    SpliceDistiller,
    bernoulli_kl_from_logits,
    classification_distill_loss,
    gather_positions,
    junction_distill_loss,
    select_distill_positions,
    usage_distill_loss,
)


# ─── pure losses ─────────────────────────────────────────────────────────────


def test_bernoulli_kl_zero_at_match_and_matches_formula():
    t = torch.tensor([-3.0, 0.0, 2.0])
    assert torch.allclose(bernoulli_kl_from_logits(t, t), torch.zeros(3), atol=1e-6)
    s = torch.tensor([0.5, -1.0, 2.0])
    p, q = torch.sigmoid(t), torch.sigmoid(s)
    expected = p * torch.log(p / q) + (1 - p) * torch.log((1 - p) / (1 - q))
    assert torch.allclose(bernoulli_kl_from_logits(t, s), expected, atol=1e-5)


def test_classification_distill_zero_at_match_and_site_normalised():
    torch.manual_seed(0)
    B, S = 2, 50
    teacher = torch.zeros(B, S, 5)
    teacher[..., 4] = 10.0           # confident background everywhere ...
    teacher[0, 7] = torch.tensor([10.0, 0, 0, 0, 0])   # ... except two donor sites
    teacher[1, 20] = torch.tensor([10.0, 0, 0, 0, 0])
    loss, info = classification_distill_loss(teacher.clone(), teacher)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    assert info["n_teacher_sites"] == 2

    student = torch.zeros(B, S, 5)   # uniform student
    loss, _ = classification_distill_loss(student, teacher)
    log_t = torch.log_softmax(teacher, -1)
    kl_sum = (log_t.exp() * (log_t - math.log(0.2))).sum()
    assert loss.item() == pytest.approx(kl_sum.item() / 2, rel=1e-4)

    # Masked-out positions (incl. one site) are ignored.
    mask = torch.ones(B, S, dtype=torch.bool)
    mask[1] = False
    loss_m, info_m = classification_distill_loss(student, teacher, loss_mask=mask)
    assert info_m["n_teacher_sites"] == 1
    kl_sum0 = (log_t[0].exp() * (log_t[0] - math.log(0.2))).sum()
    assert loss_m.item() == pytest.approx(kl_sum0.item(), rel=1e-4)


def test_select_positions_union_without_duplicates():
    B, S = 1, 20
    probs = torch.zeros(B, S, 5)
    probs[..., 4] = 1.0
    for pos, p in ((3, 0.9), (11, 0.5), (15, 0.05)):   # 15 is below threshold
        probs[0, pos, 0], probs[0, pos, 4] = p, 1 - p
    usage_positions = torch.tensor([[3, 8, -1, -1]])    # 3 duplicates a teacher site
    loss_mask = torch.ones(B, S, dtype=torch.bool)
    loss_mask[0, 11] = False                            # 11 is outside the mask

    pos, valid = select_distill_positions(
        probs, usage_positions, loss_mask, max_sites=4, site_threshold=0.1
    )
    assert pos.shape == valid.shape == (1, 8)
    assert sorted(pos[valid].tolist()) == [3, 8]
    assert (pos >= 0).all()


def test_usage_distill_loss_respects_masks():
    t = torch.randn(1, 3, 4)
    s = t.clone()
    s[0, 2] += 5.0                                       # only an invalid site differs
    valid = torch.tensor([[True, True, False]])
    loss, info = usage_distill_loss(s, t, valid)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    assert info["n_usage_distill_sites"] == 2
    s[0, 0, 3] += 5.0                                    # differs on a masked track
    track_mask = torch.tensor([[[True, True, True, False]]])
    loss, _ = usage_distill_loss(s, t, valid, track_mask)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_junction_distill_loss_zero_at_match_and_masked():
    torch.manual_seed(0)
    t = torch.rand(2, 5, 6, 3) * 3
    mask = torch.rand(2, 5, 6, 3) > 0.3
    loss, parts = junction_distill_loss(t.clone(), t, mask)
    assert loss.item() == pytest.approx(0.0, abs=1e-5)
    s = t.clone()
    s[~mask] = 100.0                                  # masked entries do not matter
    loss, _ = junction_distill_loss(s, t, mask)
    assert loss.item() == pytest.approx(0.0, abs=1e-5)
    s = t * 2.0                                       # same split, wrong totals
    loss, parts = junction_distill_loss(s, t, mask)
    assert parts["distill_junction_ratio_loss"] == pytest.approx(0.0, abs=1e-5)
    assert parts["distill_junction_total_loss"] > 0
    s = t.clone()
    s[:, 0] = s[:, 0] * 5.0                           # different split over donors
    _, parts = junction_distill_loss(s, t, mask)
    assert parts["distill_junction_ratio_loss"] > 0


def test_gather_positions():
    emb = torch.arange(2 * 3 * 5, dtype=torch.float32).reshape(2, 3, 5)
    pos = torch.tensor([[4, 0], [1, 1]])
    out = gather_positions(emb, pos)
    assert out.shape == (2, 3, 2)
    assert torch.equal(out[0, :, 0], emb[0, :, 4])
    assert torch.equal(out[1, :, 1], emb[1, :, 1])


# ─── distiller with stub teacher / student ───────────────────────────────────


class _StubModel(torch.nn.Module):
    """Stands in for AlphaGenome: learnable 1 bp embeddings + splice heads."""

    def __init__(self, seq_len, num_organisms, n_usage_tracks=None, jx_tracks=None):
        super().__init__()
        from alphagenome_pytorch.heads import SpliceSitesJunctionHead, SpliceSitesUsageHead
        from alphagenome_pytorch.extensions.finetuning.heads import (
            create_splice_classification_finetuning_head,
        )
        self.num_organisms = num_organisms
        self.emb = torch.nn.Parameter(torch.randn(1, 1536, seq_len))
        self.splice_sites_classification_head = create_splice_classification_finetuning_head(
            num_organisms=num_organisms
        )
        if n_usage_tracks:
            self.splice_sites_usage_head = SpliceSitesUsageHead(
                num_output_tracks=n_usage_tracks, num_organisms=num_organisms,
            )
        if jx_tracks:   # e.g. (10, 4): organism 0 has 10 tissues, organism 1 has 4
            self.splice_sites_junction_head = SpliceSitesJunctionHead(
                num_tissues=max(jx_tracks), num_organisms=num_organisms,
                num_tracks_per_organism=list(jx_tracks),
            )
            with torch.no_grad():
                for p in self.splice_sites_junction_head.rope_params.values():
                    p.normal_(0.0, 0.5)

    def forward(self, seq, org_idx, **kwargs):
        return {"embeddings_1bp": self.emb.expand(seq.shape[0], -1, -1)}


def _batch(seq_len, org):
    from alphagenome_pytorch.extensions.finetuning.splice_datasets import collate_splice
    item = {
        "sequence": torch.zeros(seq_len, 4), "organism_index": torch.tensor(org),
        "classification_labels": torch.full((seq_len,), 4, dtype=torch.long),
        "loss_mask": torch.ones(seq_len, dtype=torch.bool),
        "window_start": torch.tensor(0), "chrom_idx": torch.tensor(0),
    }
    return collate_splice([item, item])


def test_distiller_rejects_unmapped_organism():
    teacher = _StubModel(16, num_organisms=2, n_usage_tracks=4)
    with pytest.raises(ValueError, match="pretrained organisms"):
        SpliceDistiller(teacher, {3: 3}, torch.device("cpu"))


def test_distiller_zero_for_identical_student_and_frozen_teacher():
    torch.manual_seed(0)
    seq_len = 64
    teacher = _StubModel(seq_len, num_organisms=2, n_usage_tracks=6)
    student = _StubModel(seq_len, num_organisms=4)
    # Student organism 3 is initialised from pretrained organism 0, as in fine-tuning.
    with torch.no_grad():
        student.emb.copy_(teacher.emb)
        student.splice_sites_classification_head.conv.weight[3] = (
            teacher.splice_sites_classification_head.conv.weight[0])
        student.splice_sites_classification_head.conv.bias[3] = (
            teacher.splice_sites_classification_head.conv.bias[0])
    d = SpliceDistiller(teacher, {3: 0}, torch.device("cpu"), max_sites=8)
    batch = _batch(seq_len, 3)
    org = batch["organism_index"]
    targets = d.teacher_targets(batch["sequence"], org, batch)
    assert targets["valid"].any()
    emb = student(batch["sequence"], org)["embeddings_1bp"]
    cls_logits = student.splice_sites_classification_head(emb, org)["logits"]
    loss, parts = d.loss(targets, emb, cls_logits)
    assert loss.item() == pytest.approx(0.0, abs=1e-5)
    assert set(parts) >= {"distill_cls_loss", "distill_usage_loss", "distill_loss"}


def test_training_with_distillation_reduces_it_and_keeps_teacher_frozen():
    from alphagenome_pytorch.extensions.finetuning.splice_training import (
        train_epoch_splice,
        validate_splice,
    )

    torch.manual_seed(0)
    seq_len = 64
    teacher = _StubModel(seq_len, num_organisms=2, n_usage_tracks=6)
    teacher_state = {k: v.clone() for k, v in teacher.state_dict().items()}
    student = _StubModel(seq_len, num_organisms=4)   # differs from the teacher
    d = SpliceDistiller(teacher, {3: 0}, torch.device("cpu"), max_sites=8)
    loader = [_batch(seq_len, 3)] * 4
    device = torch.device("cpu")
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-2)

    before = validate_splice(student, None, loader, device, cls_weight=0.0, distiller=d)
    assert before.distill_loss > 0
    assert before.distill_cls_loss > 0 and before.distill_usage_loss > 0
    assert before.loss == pytest.approx(before.distill_loss, rel=1e-5)
    assert "val_distill_usage_loss" in before.species_metrics[3]

    for epoch in range(1, 4):
        m = train_epoch_splice(student, None, loader, optimizer, None, device,
                               cls_weight=0.0, log_every=0, epoch=epoch, distiller=d)
        assert m.distill_loss > 0
    after = validate_splice(student, None, loader, device, cls_weight=0.0, distiller=d)
    assert after.distill_cls_loss < before.distill_cls_loss
    assert after.distill_usage_loss < before.distill_usage_loss

    for k, v in teacher.state_dict().items():
        assert torch.equal(v, teacher_state[k]), k
    assert all(p.grad is None for p in teacher.parameters())

    off = validate_splice(student, None, loader, device, cls_weight=0.0)
    assert off.distill_loss == 0.0


def test_junction_tissue_subsets_valid_and_validation_reproducible():
    teacher = _StubModel(16, num_organisms=2, n_usage_tracks=4, jx_tracks=(10, 4))
    d = SpliceDistiller(teacher, {3: 1}, torch.device("cpu"),
                        junction_weight=1.0, junction_tissues=6)
    assert d.junction_tissues == 4                    # capped at organism 1's 4 tissues
    d.train()
    t = d._sample_tissues(1)
    assert t.tolist() == sorted(t.tolist()) and t.max() < 4
    d = SpliceDistiller(teacher, {3: 0}, torch.device("cpu"),
                        junction_weight=1.0, junction_tissues=3)
    d.eval()
    first = [d._sample_tissues(0).tolist() for _ in range(3)]
    d.train()
    d._sample_tissues(0)
    d.eval()
    assert [d._sample_tissues(0).tolist() for _ in range(3)] == first


def test_junction_distillation_zero_at_match_then_trains_with_frozen_teacher():
    from alphagenome_pytorch.extensions.finetuning.splice_training import (
        train_epoch_splice,
        validate_splice,
    )

    torch.manual_seed(0)
    seq_len = 64
    teacher = _StubModel(seq_len, num_organisms=2, n_usage_tracks=6, jx_tracks=(10, 4))
    teacher_state = {k: v.clone() for k, v in teacher.state_dict().items()}
    d = SpliceDistiller(teacher, {3: 0}, torch.device("cpu"), cls_weight=0.0,
                        usage_weight=0.0, junction_weight=1.0,
                        junction_sites=8, junction_tissues=3)
    loader = [_batch(seq_len, 3)] * 4
    device = torch.device("cpu")

    twin = _StubModel(seq_len, num_organisms=4)
    with torch.no_grad():
        twin.emb.copy_(teacher.emb)
    same = validate_splice(twin, None, loader, device, cls_weight=0.0, distiller=d)
    assert same.distill_junction_loss == pytest.approx(0.0, abs=1e-5)

    student = _StubModel(seq_len, num_organisms=4)
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-2)
    before = validate_splice(student, None, loader, device, cls_weight=0.0, distiller=d)
    assert before.distill_junction_loss > 0
    assert before.loss == pytest.approx(before.distill_junction_loss, rel=1e-5)
    assert "val_distill_junction_loss" in before.species_metrics[3]
    for epoch in range(1, 6):
        train_epoch_splice(student, None, loader, optimizer, None, device,
                           cls_weight=0.0, log_every=0, epoch=epoch, distiller=d)
    after = validate_splice(student, None, loader, device, cls_weight=0.0, distiller=d)
    assert after.distill_junction_loss < before.distill_junction_loss

    for k, v in teacher.state_dict().items():
        assert torch.equal(v, teacher_state[k]), k
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is None for p in d.jx_sub.parameters())
