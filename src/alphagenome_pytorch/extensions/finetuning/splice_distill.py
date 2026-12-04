"""Distillation from the frozen pretrained AlphaGenome during splice fine-tuning.

Fine-tuning on a new dataset (e.g. Brawand et al.) moves the trunk away from
what the pretrained model learned, and the model can lose ("forget") the
pretrained splicing predictions. To limit this, the pretrained model is kept
as a frozen *teacher*. Its predictions on the same training windows become
extra soft targets for the fine-tuned *student* (learning without forgetting /
self-distillation):

1. **Classification**: KL(teacher || student) of the 5-class splice-site
   softmax (Donor+/Acceptor+/Donor-/Acceptor-/Background) at every position
   in the window's ``loss_mask``. The student's classification head is the
   one being fine-tuned (initialised from the pretrained head).
2. **Pretrained usage tracks**: the pretrained 734-track
   ``splice_sites_usage_head`` (GTEx-style tissues x strands) is kept
   *frozen* and applied to both the teacher's and the student's 1 bp
   embeddings. The student is penalised by the Bernoulli KL between the two
   sigmoid outputs, so its trunk has to keep supporting the pretrained usage
   predictions while the new per-species usage heads learn the new data.
   The pretrained head is not trained and is not saved in checkpoints.
3. **Pretrained junction tracks** (optional, ``junction_weight``): the
   pretrained junction head (367 human tissues x 2 strands) is likewise kept
   frozen and applied to both embeddings. It runs at the teacher's predicted
   sites, chosen as the pretrained model chooses them (top-k per site class
   above a threshold), on a random subset of tissues per batch: all 367
   tissues would need tens of GB for the (batch x sites x tissues x 768)
   intermediates. The loss (:func:`junction_distill_loss`) is the pretrained
   junction loss rewritten to be 0 at a perfect match.

Usage distillation is computed only at a set of splice-site positions per
window, not at all 131 kb positions:

* the dataset's annotated usage sites (``batch["usage_positions"]``), and
* the teacher's top-``max_sites`` predicted sites (P(not background) above
  ``site_threshold``, inside the ``loss_mask``), which covers sites that the
  pretrained model uses but that the new dataset does not observe.

The teacher runs under ``torch.no_grad`` *before* the student's forward
pass. Only small tensors are kept from it (classification logits, positions,
usage logits at those positions), so the extra GPU memory is small. The cost
is one extra forward pass per batch (no backward), roughly +25-35% time per
step with gradient checkpointing.

Every student organism index is mapped to a pretrained organism index
(``organism_embedding_init``; e.g. all Brawand primates -> 0 = human). That
index is used for the teacher's trunk and for the frozen pretrained heads.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

BACKGROUND_CLASS = 4


# =============================================================================
# Losses (pure functions, unit-tested)
# =============================================================================

def bernoulli_kl_from_logits(teacher_logits: Tensor, student_logits: Tensor) -> Tensor:
    """Element-wise KL(Bern(sigmoid(t)) || Bern(sigmoid(s))), in float32.

    Zero where the student matches the teacher. Equals the soft-target BCE minus
    the teacher's entropy, so its scale does not depend on how uncertain the
    teacher is.
    """
    t = teacher_logits.float()
    s = student_logits.float()
    p_t = torch.sigmoid(t)
    return (
        p_t * (F.logsigmoid(t) - F.logsigmoid(s))
        + (1.0 - p_t) * (F.logsigmoid(-t) - F.logsigmoid(-s))
    )


def classification_distill_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    loss_mask: Tensor | None = None,
    site_threshold: float = 0.1,
) -> tuple[Tensor, dict[str, float]]:
    """KL(teacher || student) of the 5-class splice softmax.

    Args:
        student_logits: ``(B, S, 5)``.
        teacher_logits: ``(B, S, 5)`` (no grad).
        loss_mask: optional ``(B, S)`` bool; positions outside are ignored.
        site_threshold: a position counts as a teacher site when
            P(not background) > threshold (only used for normalisation).

    Returns:
        ``(loss, info)``. The loss is the KL *summed* over all positions in the
        mask and divided by the number of teacher sites (at least 1). A mean
        over all ~131k positions would be dominated by confident background,
        where KL is ~0, and the term would vanish. This normalisation puts the
        loss on a per-splice-site scale, similar to the classification CE.
    """
    log_s = F.log_softmax(student_logits.float(), dim=-1)
    log_t = F.log_softmax(teacher_logits.float(), dim=-1)
    kl = (log_t.exp() * (log_t - log_s)).sum(dim=-1)  # (B, S)
    is_site = (1.0 - log_t[..., BACKGROUND_CLASS].exp()) > site_threshold
    if loss_mask is not None:
        m = loss_mask.bool()
        kl = kl * m
        is_site = is_site & m
    n_sites = is_site.sum()
    loss = kl.sum() / n_sites.clamp_min(1).float()
    return loss, {"n_teacher_sites": int(n_sites.item())}


def select_distill_positions(
    teacher_probs: Tensor,
    usage_positions: Tensor | None = None,
    loss_mask: Tensor | None = None,
    max_sites: int = 512,
    site_threshold: float = 0.1,
) -> tuple[Tensor, Tensor]:
    """Positions at which the pretrained usage head is distilled.

    Union of the teacher's top-``max_sites`` predicted splice sites
    (P(not background) > ``site_threshold``, inside ``loss_mask``) and the
    dataset's annotated ``usage_positions`` (``-1`` = padding). Annotated sites
    already among the teacher's sites are dropped, so no site counts twice.

    Args:
        teacher_probs: ``(B, S, 5)`` softmax probabilities of the teacher.
        usage_positions: optional ``(B, K)`` window-relative positions.
        loss_mask: optional ``(B, S)`` bool.

    Returns:
        ``(positions, valid)``: ``(B, K')`` int64 positions (padding clamped to
        0) and a ``(B, K')`` bool mask of the real entries.
    """
    p_site = 1.0 - teacher_probs[..., BACKGROUND_CLASS].float()  # (B, S)
    if loss_mask is not None:
        p_site = p_site.masked_fill(~loss_mask.bool(), 0.0)
    k = min(max_sites, p_site.shape[1])
    top_p, top_pos = p_site.topk(k, dim=1)
    top_valid = top_p > site_threshold

    if usage_positions is None:
        return top_pos, top_valid

    ann_pos = usage_positions.long()
    ann_valid = ann_pos >= 0
    # Drop annotated sites that are already valid teacher sites: (B, Ka, Kt).
    dup = ((ann_pos[:, :, None] == top_pos[:, None, :]) & top_valid[:, None, :]).any(dim=2)
    ann_valid = ann_valid & ~dup
    positions = torch.cat([top_pos, ann_pos.clamp_min(0)], dim=1)
    valid = torch.cat([top_valid, ann_valid], dim=1)
    return positions, valid


def gather_positions(emb_ncl: Tensor, positions: Tensor) -> Tensor:
    """Gather ``(B, C, S)`` embeddings at ``(B, K)`` positions -> ``(B, C, K)``."""
    idx = positions[:, None, :].expand(-1, emb_ncl.shape[1], -1)
    return emb_ncl.gather(2, idx)


def usage_distill_loss(
    student_usage_logits: Tensor,
    teacher_usage_logits: Tensor,
    valid: Tensor,
    track_mask: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Mean Bernoulli KL over valid (position, track) pairs.

    Args:
        student_usage_logits / teacher_usage_logits: ``(B, K, T)``.
        valid: ``(B, K)`` bool.
        track_mask: optional ``(B, 1, T)`` bool (organism-specific tracks).
    """
    m = valid[:, :, None]
    if track_mask is not None:
        m = m & track_mask.bool()
    else:
        m = m.expand_as(student_usage_logits)
    kl = bernoulli_kl_from_logits(teacher_usage_logits, student_usage_logits)
    n = m.sum()
    loss = (kl * m).sum() / n.clamp_min(1).float()
    return loss, {"n_usage_distill_sites": int(valid.sum().item())}


def _masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    m = mask.float()
    return (x * m).sum() / m.sum().clamp_min(1.0)


def _ratio_kl(teacher: Tensor, student: Tensor, mask: Tensor, axis: int, eps: float = 1e-7) -> Tensor:
    """KL between teacher and student partner distributions along *axis*.

    Same normalisation as the pretrained junction loss's ratio cross-entropy
    (``losses.cross_entropy_loss``: *eps* added to the counts, masked entries
    excluded), minus the teacher's entropy, so it is 0 when student == teacher.
    Averaged over the slices along *axis* that have any unmasked entry.
    """
    t = teacher.float() + eps
    s = student.float() + eps
    slice_mask = mask.any(dim=axis, keepdim=True)
    full_mask = torch.where(slice_mask, mask, torch.ones_like(mask))
    p_t = t / torch.where(full_mask, t, 0.0).sum(dim=axis, keepdim=True)
    p_s = s / torch.where(full_mask, s, 0.0).sum(dim=axis, keepdim=True)
    kl = torch.where(full_mask, p_t * (torch.log(p_t) - torch.log(p_s)), 0.0).sum(dim=axis)
    return _masked_mean(kl, slice_mask.squeeze(axis))


def _poisson_deviance(teacher: Tensor, student: Tensor, mask: Tensor, eps: float = 1e-7) -> Tensor:
    """Masked mean Poisson deviance s - t + t*log(t/s) (0 when s == t)."""
    t = teacher.float()
    s = student.float() + eps
    dev = s - t + t * (torch.log(t + eps) - torch.log(s))
    return _masked_mean(dev, mask)


def junction_distill_loss(
    student_counts: Tensor,
    teacher_counts: Tensor,
    mask: Tensor,
) -> tuple[Tensor, dict[str, float]]:
    """Distillation version of the pretrained junction loss.

    The pretrained loss (``losses.splice_junction_loss``) is a cross-entropy on
    how a site's reads split over its partner sites (per donor and per acceptor),
    plus 0.2 x a Poisson loss on the total reads per donor and per acceptor. Here
    both parts are rewritten so they are 0 when the student matches the teacher:
    KL for the split, Poisson deviance for the totals. The totals are not
    soft-clipped: the pretrained loss compresses *observed* totals above 10, and
    applying that to the teacher's predictions would push the student below them.

    Args:
        student_counts / teacher_counts: ``(B, D, A, T)`` predicted counts.
        mask: ``(B, D, A, T)`` bool (``splice_junction_mask``).
    """
    mask = mask.bool()
    mf = mask.float()
    t = teacher_counts.float() * mf
    s = student_counts.float() * mf
    donor_ratio = _ratio_kl(t, s, mask, axis=-3)
    acceptor_ratio = _ratio_kl(t, s, mask, axis=-2)
    accept_total = _poisson_deviance(t.sum(dim=-2), s.sum(dim=-2), mask.any(dim=-2))
    donor_total = _poisson_deviance(t.sum(dim=-3), s.sum(dim=-3), mask.any(dim=-3))
    loss = donor_ratio + acceptor_ratio + 0.2 * (accept_total + donor_total)
    return loss, {
        "distill_junction_ratio_loss": float((donor_ratio + acceptor_ratio).detach()),
        "distill_junction_total_loss": float((accept_total + donor_total).detach()),
    }


# =============================================================================
# Teacher wrapper
# =============================================================================

class SpliceDistiller:
    """Frozen pretrained AlphaGenome teacher plus the distillation losses.

    Typical use in a training step::

        targets = distiller.teacher_targets(seq, org_idx, batch)   # no grad
        emb_1bp = model(seq, org_idx, embeddings_only=True, ...)["embeddings_1bp"]
        cls_logits = model.splice_sites_classification_head(emb_1bp, org_idx)["logits"]
        d_loss, d_parts = distiller.loss(targets, emb_1bp, cls_logits)
        total_loss = total_loss + d_loss   # weights are applied inside

    Call :meth:`train` before a training epoch and :meth:`eval` before
    validation: the junction term's random tissue subsets come from separate
    generators, and the validation one restarts at every :meth:`eval`, so every
    validation pass scores the same subsets and stays comparable across epochs.

    Build it with :meth:`from_pretrained`. The constructor takes an already
    loaded teacher (any module with AlphaGenome's ``forward(...,
    embeddings_only=True)``, ``splice_sites_classification_head``,
    ``splice_sites_usage_head``, ``splice_sites_junction_head`` (only for the
    junction term) and ``num_organisms``), which is used in tests.

    Args:
        teacher: the pretrained model; it is frozen and put in eval mode here.
        organism_map: student organism index -> pretrained organism index.
        device: device of the student/teacher.
        cls_weight: weight of the classification distillation term (0 = off).
        usage_weight: weight of the pretrained-usage distillation term (0 = off).
        junction_weight: weight of the pretrained-junction distillation term (0 = off).
        max_sites: teacher-predicted sites per window used for usage distillation.
        site_threshold: probability threshold for a teacher site (usage: P(not
            background); junctions: per-class probability, as the pretrained model).
        junction_sites: sites per list (donor+/acceptor+/donor-/acceptor-) for the
            junction term; the pretrained model uses 512.
        junction_tissues: pretrained junction tissues scored per batch (random
            subset of the organism's tissues; 367 for human).
        seed: seed of the tissue-subset generators.
    """

    def __init__(
        self,
        teacher: nn.Module,
        organism_map: dict[int, int],
        device: torch.device,
        cls_weight: float = 1.0,
        usage_weight: float = 1.0,
        junction_weight: float = 0.0,
        max_sites: int = 512,
        site_threshold: float = 0.1,
        junction_sites: int = 256,
        junction_tissues: int = 32,
        seed: int = 0,
    ) -> None:
        n_pretrained = int(teacher.num_organisms)
        bad = {k: v for k, v in organism_map.items() if not 0 <= v < n_pretrained}
        if bad:
            raise ValueError(
                f"Distillation organism map {bad} points outside the teacher's "
                f"{n_pretrained} pretrained organisms; set organism_embedding_init "
                f"so every species maps to a pretrained organism (0=human, 1=mouse)."
            )
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        self.teacher = teacher
        self.device = torch.device(device)
        self.cls_head = teacher.splice_sites_classification_head
        self.usage_head = teacher.splice_sites_usage_head  # frozen, shared with student
        lut = torch.zeros(max(organism_map) + 1, dtype=torch.long)
        for k, v in organism_map.items():
            lut[k] = v
        self.org_lut = lut.to(device)
        self.organism_map = dict(organism_map)
        self.cls_weight = float(cls_weight)
        self.usage_weight = float(usage_weight)
        self.junction_weight = float(junction_weight)
        self.max_sites = int(max_sites)
        self.site_threshold = float(site_threshold)
        self.junction_sites = int(junction_sites)

        self.jx_full = None
        self.jx_sub = None
        self.junction_tissues = 0
        if self.junction_weight > 0:
            self._init_junction_head(int(junction_tissues))
        self._seed = int(seed)
        self._train_rng = torch.Generator().manual_seed(self._seed)
        self._val_rng = torch.Generator().manual_seed(self._seed + 1)
        self._rng = self._train_rng

    def _init_junction_head(self, n_tissues: int) -> None:
        """Frozen copy of the pretrained junction head with *n_tissues* tissue slots.

        The projection (``conv``) is shared with the pretrained head; the per-tissue
        RoPE parameters of the sampled tissues are copied in for every batch.
        """
        from alphagenome_pytorch.heads import SpliceSitesJunctionHead

        full = getattr(self.teacher, "splice_sites_junction_head", None)
        if full is None:
            raise ValueError("junction distillation needs the teacher's splice_sites_junction_head")
        n_valid = min(int(full.tissue_mask[o].sum()) for o in set(self.organism_map.values()))
        n = max(1, min(n_tissues, n_valid))
        rope_dtype = full.rope_params["pos_donor"].dtype
        sub = SpliceSitesJunctionHead(
            in_channels=full._in_channels,
            hidden_dim=full._hidden_dim,
            num_tissues=n,
            num_organisms=full._num_organisms,
        )
        del sub.conv
        sub = sub.to(device=full.rope_params["pos_donor"].device, dtype=rope_dtype)
        sub.conv = full.conv
        sub.eval()
        for p in sub.parameters():
            p.requires_grad_(False)
        self.jx_full = full
        self.jx_sub = sub
        self.junction_tissues = n

    def train(self) -> None:
        """Use the training tissue-subset generator (continues across epochs)."""
        self._rng = self._train_rng

    def eval(self) -> None:
        """Restart the validation tissue-subset generator and use it."""
        self._val_rng.manual_seed(self._seed + 1)
        self._rng = self._val_rng

    def _sample_tissues(self, org: int) -> Tensor:
        valid = self.jx_full.tissue_mask[org].nonzero().squeeze(1).cpu()
        pick = torch.randperm(len(valid), generator=self._rng)[: self.junction_tissues]
        return valid[pick].sort().values.to(self.jx_full.tissue_mask.device)

    @torch.no_grad()
    def _load_tissues(self, tissues: Tensor) -> None:
        for name, p in self.jx_sub.rope_params.items():
            p.copy_(self.jx_full.rope_params[name][:, :, tissues, :])

    def _junction_counts(self, emb: Tensor, org: Tensor, positions: Tensor) -> dict[str, Tensor]:
        # float32 outside autocast, as the fine-tuning junction loss: the
        # donor x acceptor products overflow or lose precision in half precision.
        with torch.autocast(emb.device.type, enabled=False):
            return self.jx_sub(emb, org, splice_site_positions=positions)

    @classmethod
    def from_pretrained(
        cls,
        teacher_weights: str,
        organism_map: dict[int, int],
        device: torch.device,
        dtype_policy: Any = None,
        **kwargs: Any,
    ) -> "SpliceDistiller":
        """Load the pretrained AlphaGenome (with its splice heads) as teacher."""
        from alphagenome_pytorch import AlphaGenome

        teacher = AlphaGenome.from_pretrained(
            teacher_weights, dtype_policy=dtype_policy, device=device,
        )
        # Only the trunk and the splice heads are needed.
        teacher.heads = nn.ModuleDict()
        teacher.contact_maps_head = None
        if not float(kwargs.get("junction_weight", 0.0)) > 0:
            teacher.splice_sites_junction_head = None
        return cls(teacher, organism_map, device, **kwargs)

    def describe(self) -> str:
        s = (
            f"distillation from frozen pretrained model: cls_weight={self.cls_weight}, "
            f"usage_weight={self.usage_weight} (734-track pretrained usage head, "
            f"<= {self.max_sites} teacher sites/window + annotated sites), "
            f"junction_weight={self.junction_weight}"
        )
        if self.junction_weight > 0:
            s += (f" (pretrained junction head, {self.junction_sites} sites/list, "
                  f"{self.junction_tissues} random tissues/batch)")
        return s + f", site threshold {self.site_threshold}, organism map {self.organism_map}"

    @torch.no_grad()
    def teacher_targets(self, seq: Tensor, org_idx: Tensor, batch: dict[str, Any]) -> dict[str, Tensor]:
        """Teacher predictions for one batch (call inside the same autocast as the student)."""
        device = seq.device
        t_org = self.org_lut[org_idx]
        out = self.teacher(
            seq, t_org, resolutions=(1,), channels_last=False, embeddings_only=True,
        )
        t_emb = out["embeddings_1bp"]  # (B, C, S)
        cls_logits = self.cls_head(t_emb, t_org, channels_last=True)["logits"]  # (B, S, 5)
        probs = torch.softmax(cls_logits.float(), dim=-1)

        loss_mask = batch.get("loss_mask")
        if loss_mask is not None:
            loss_mask = loss_mask.to(device).bool()

        targets: dict[str, Tensor] = {"org": t_org, "cls_logits": cls_logits}
        if loss_mask is not None:
            targets["loss_mask"] = loss_mask

        if self.usage_weight > 0:
            usage_pos = batch.get("usage_positions")
            if usage_pos is not None:
                usage_pos = usage_pos.to(device)
            positions, valid = select_distill_positions(
                probs,
                usage_positions=usage_pos,
                loss_mask=loss_mask,
                max_sites=self.max_sites,
                site_threshold=self.site_threshold,
            )
            u = self.usage_head(gather_positions(t_emb, positions), t_org, channels_last=True)
            targets["positions"] = positions
            targets["valid"] = valid
            targets["usage_logits"] = u["logits"]
            targets["track_mask"] = u["track_mask"]

        if self.junction_weight > 0:
            from alphagenome_pytorch.utils.splicing import generate_splice_site_positions

            jx_probs = probs if loss_mask is None else probs * loss_mask[..., None]
            k = min(self.junction_sites, jx_probs.shape[1])
            jx_pos = generate_splice_site_positions(
                jx_probs, None, None, k=k, pad_to_length=k, threshold=self.site_threshold,
            )
            # Batches are single-species (SpeciesGroupedSampler).
            tissues = self._sample_tissues(int(t_org[0]))
            self._load_tissues(tissues)
            jo = self._junction_counts(t_emb, t_org, jx_pos)
            targets["jx_positions"] = jx_pos
            targets["jx_tissues"] = tissues
            targets["jx_counts"] = jo["pred_counts"].float()
            targets["jx_mask"] = jo["splice_junction_mask"]
        del t_emb, out
        return targets

    def loss(
        self,
        targets: dict[str, Tensor],
        student_emb_1bp: Tensor,
        student_cls_logits: Tensor,
    ) -> tuple[Tensor, dict[str, float]]:
        """Weighted distillation loss and its parts (unweighted, for logging)."""
        device = student_cls_logits.device
        total = torch.zeros((), device=device)
        parts: dict[str, float] = {}

        if self.cls_weight > 0:
            l_cls, info = classification_distill_loss(
                student_cls_logits, targets["cls_logits"],
                loss_mask=targets.get("loss_mask"), site_threshold=self.site_threshold,
            )
            total = total + self.cls_weight * l_cls
            parts["distill_cls_loss"] = float(l_cls.detach())
            parts.update(info)

        if self.usage_weight > 0 and "positions" in targets:
            s_u = self.usage_head(
                gather_positions(student_emb_1bp, targets["positions"]),
                targets["org"], channels_last=True,
            )["logits"]
            l_u, info = usage_distill_loss(
                s_u, targets["usage_logits"], targets["valid"], targets.get("track_mask"),
            )
            total = total + self.usage_weight * l_u
            parts["distill_usage_loss"] = float(l_u.detach())
            parts.update(info)

        if self.junction_weight > 0 and "jx_counts" in targets:
            self._load_tissues(targets["jx_tissues"])
            s_j = self._junction_counts(student_emb_1bp, targets["org"], targets["jx_positions"])
            l_j, info = junction_distill_loss(
                s_j["pred_counts"], targets["jx_counts"], targets["jx_mask"],
            )
            total = total + self.junction_weight * l_j
            parts["distill_junction_loss"] = float(l_j.detach())
            parts.update(info)

        parts["distill_loss"] = float(total.detach())
        return total, parts
