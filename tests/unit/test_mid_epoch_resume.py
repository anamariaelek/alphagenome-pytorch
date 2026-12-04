"""Mid-epoch resume (checkpoint_every_steps) and truncated epochs (max_steps_per_epoch).

An epoch interrupted after an optimizer step and resumed from the saved model/optimizer
state -- with the sampler skipping the batches already done -- must end with the same
weights as the uninterrupted epoch.
"""

from __future__ import annotations

import copy

import torch
from torch.utils.data import DataLoader

from alphagenome_pytorch.extensions.finetuning.splice_datasets import (
    SpeciesGroupedSampler,
    collate_splice,
)
from alphagenome_pytorch.extensions.finetuning.splice_training import train_epoch_splice

SEQ_LEN = 32


class _Windows(torch.utils.data.Dataset):
    """Single-species toy dataset: distinct sequences and labels per window."""

    organism_index = 0

    def __init__(self, n: int):
        g = torch.Generator().manual_seed(1)
        self.seqs = torch.nn.functional.one_hot(
            torch.randint(0, 4, (n, SEQ_LEN), generator=g), 4).float()
        self.labels = torch.randint(0, 5, (n, SEQ_LEN), generator=g)

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        return {
            "sequence": self.seqs[i], "organism_index": torch.tensor(0),
            "classification_labels": self.labels[i],
            "loss_mask": torch.ones(SEQ_LEN, dtype=torch.bool),
            "window_start": torch.tensor(0), "chrom_idx": torch.tensor(0),
        }


class _StubModel(torch.nn.Module):
    """Sequence-dependent 1 bp embeddings + the real splice classification head."""

    def __init__(self):
        super().__init__()
        from alphagenome_pytorch.extensions.finetuning.heads import (
            create_splice_classification_finetuning_head,
        )
        self.proj = torch.nn.Linear(4, 1536)
        self.splice_sites_classification_head = create_splice_classification_finetuning_head(
            num_organisms=1)

    def forward(self, seq, org_idx, **kwargs):
        return {"embeddings_1bp": self.proj(seq).transpose(1, 2)}


def _loader(ds, epoch):
    sampler = SpeciesGroupedSampler(ds, batch_size=2, shuffle=True, seed=7)
    sampler.set_epoch(epoch)
    return sampler, DataLoader(ds, batch_sampler=sampler, collate_fn=collate_splice)


def _train(model, opt, loader, **kw):
    return train_epoch_splice(model, None, loader, opt, None, torch.device("cpu"),
                              accumulation_steps=2, log_every=0, epoch=1, **kw)


def test_sampler_skip_is_one_shot_and_deterministic():
    ds = _Windows(20)
    sampler, _ = _loader(ds, epoch=3)
    full = list(sampler)
    sampler.skip_next_batches(4)
    assert list(sampler) == full[4:]
    assert list(sampler) == full          # skip applies to one iteration only


def test_resume_mid_epoch_matches_uninterrupted_epoch():
    ds = _Windows(20)                     # 10 batches -> 5 optimizer steps
    torch.manual_seed(0)
    init = _StubModel()

    # Uninterrupted epoch
    ref = copy.deepcopy(init)
    ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-2)
    _train(ref, ref_opt, _loader(ds, 1)[1])

    # Interrupted after optimizer step 2 (4 batches); record the callback calls
    calls = []
    a = copy.deepcopy(init)
    a_opt = torch.optim.AdamW(a.parameters(), lr=1e-2)
    _train(a, a_opt, _loader(ds, 1)[1], max_steps=2,
           on_optimizer_step=lambda s, b: calls.append((s, b)))
    assert calls == [(1, 2), (2, 4)]
    state = copy.deepcopy({"model": a.state_dict(), "opt": a_opt.state_dict()})

    # Resume in a "new process": fresh objects loaded from the saved state
    b = copy.deepcopy(init)
    b.load_state_dict(state["model"])
    b_opt = torch.optim.AdamW(b.parameters(), lr=1e-2)
    b_opt.load_state_dict(state["opt"])
    sampler, loader = _loader(ds, 1)
    sampler.skip_next_batches(4)
    calls.clear()
    _train(b, b_opt, loader, start_batch=4, on_optimizer_step=lambda s, n: calls.append((s, n)))
    assert calls == [(3, 6), (4, 8), (5, 10)]

    for (k, v_ref), v_b in zip(ref.state_dict().items(), b.state_dict().values()):
        assert torch.allclose(v_ref, v_b, atol=1e-6), k
    # and the interruption really changed something partway
    assert not torch.allclose(a.proj.weight, ref.proj.weight)


def test_max_steps_truncates_epoch():
    ds = _Windows(20)
    torch.manual_seed(0)
    m = _StubModel()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    calls = []
    _train(m, opt, _loader(ds, 1)[1], max_steps=3, on_optimizer_step=lambda s, b: calls.append(s))
    assert calls == [1, 2, 3]
