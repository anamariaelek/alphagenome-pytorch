"""Training loop for splice-site fine-tuning of AlphaGenome.

Provides :func:`train_epoch_splice` and :func:`validate_splice` which jointly
optimise two heads:

1. **Classification** – the pretrained
   ``model.splice_sites_classification_head`` (5-class softmax at 1 bp).
2. **Usage** – a new :class:`~alphagenome_pytorch.heads.SpliceSitesUsageHead`
   with ``n_conditions`` outputs specific to your dataset (sigmoid, BCE loss).
3. **Junctions** (optional) – a :class:`~alphagenome_pytorch.heads.SpliceSitesJunctionHead`
   with ``n_conditions`` tissues, trained on junction read counts with the
   pretrained AlphaGenome junction loss
   (:func:`~alphagenome_pytorch.losses.splice_junction_loss`).

All heads receive the same NCL 1 bp trunk embeddings.  The model trunk is
called with ``embeddings_only=True, channels_last=False`` to skip all other
heads and avoid the full decoder overhead when only 1 bp embeddings are needed.

Example
-------
::

    from alphagenome_pytorch import AlphaGenome
    from alphagenome_pytorch.extensions.finetuning.heads import (
        create_splice_usage_finetuning_head,
    )
    from alphagenome_pytorch.extensions.finetuning.splice_training import (
        train_epoch_splice, validate_splice,
    )

    model = AlphaGenome.from_pretrained('model.pth')
    usage_head = create_splice_usage_finetuning_head(n_conditions=62)

    params = list(model.splice_sites_classification_head.parameters()) + \\
             list(usage_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-4)

    for epoch in range(10):
        train_loss = train_epoch_splice(
            model, usage_head, train_loader, optimizer, scheduler, device,
        )
        val_metrics = validate_splice(model, usage_head, val_loader, device)
"""

from __future__ import annotations

import math
import resource
import time

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor
from torch.amp import autocast

from alphagenome_pytorch.extensions.finetuning.splice_datasets import densify_junction_targets
from alphagenome_pytorch.extensions.finetuning.splice_losses import (
    splice_classification_loss,
    splice_usage_loss,
)
from alphagenome_pytorch.losses import splice_junction_loss

if TYPE_CHECKING:
    from torch.optim import Optimizer
    from torch.optim.lr_scheduler import LambdaLR
    from torch.utils.data import DataLoader

    from alphagenome_pytorch.extensions.finetuning.logging import TrainingLogger


@dataclass
class SpliceTrainMetrics:
    """Aggregated training/validation metrics for one epoch."""

    loss: float = 0.0
    cls_loss: float = 0.0
    usage_loss: float = 0.0
    usage_bce_loss: float | None = None
    usage_delta_loss: float | None = None
    usage_trajectory_loss: float | None = None
    usage_trajectory_corr: float | None = None  # mean per-tissue temporal Pearson
    usage_trajectory_rmse: float | None = None  # literal true-vs-pred RMSE (level + magnitude)
    usage_tissue_contrast_loss: float | None = None
    junction_loss: float = 0.0
    # Distillation from the frozen pretrained model (see splice_distill.py);
    # distill_loss is weighted (as added to loss), the parts are unweighted.
    distill_loss: float = 0.0
    distill_cls_loss: float = 0.0
    distill_usage_loss: float = 0.0
    distill_junction_loss: float = 0.0
    species_metrics: dict[int, dict[str, float]] = field(default_factory=dict)
    n_batches: int = 0
    n_usage_valid_pairs: int = 0  # total (position, condition) pairs with observed usage
    n_usage_marker_sites: int = 0  # total tissue_contrast-eligible (site,tissue) slots
    elapsed_s: float = 0.0   # wall-clock seconds for this epoch
    latency_ms: float = 0.0  # average batch latency in milliseconds


def _amp_dtype(amp_device: str) -> torch.dtype:
    """Autocast dtype: bfloat16 wherever the GPU supports it.

    ``autocast("cuda")`` without a dtype means float16, whose max is 65504. With no
    GradScaler, that both overflows trunk activations once fine-tuning lets weights
    drift (inf logits -> NaN loss, typically only after an epoch or two) and
    underflows small gradients to zero. bfloat16 has float32's range and is what the
    JAX reference (and DtypePolicy.mixed_precision) computes in.
    """
    if amp_device == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


def _junction_loss(
    junction_head: "nn.Module | dict[int, nn.Module] | None",
    emb_1bp: Tensor,
    org_idx: Tensor,
    batch: dict[str, Any],
    device: torch.device,
) -> Tensor:
    """Junction-count loss for one single-species batch (0 when not applicable)."""
    if isinstance(junction_head, dict):
        junction_head = junction_head.get(int(org_idx[0].item()))
    if junction_head is None or "junction_index" not in batch:
        return torch.tensor(0.0, device=device)
    positions = batch["splice_site_positions"].to(device)
    # Under half-precision autocast the donor x acceptor products and the per-site
    # sums can overflow (float16) or lose precision (bfloat16); the pretrained JAX
    # head accumulates in float32 too.
    with autocast(device.type if hasattr(device, "type") else str(device).split(":")[0],
                  enabled=False):
        out = junction_head(emb_1bp, org_idx, splice_site_positions=positions)
        pred = out["pred_counts"].float()
        target = densify_junction_targets(
            batch["junction_index"].to(device),
            batch["junction_counts"].to(device),
            num_sites=pred.shape[1],
            num_tracks=pred.shape[-1],
        )
        losses = splice_junction_loss(y_true=target, y_pred=pred, mask=out["splice_junction_mask"])
    if not torch.isfinite(losses["loss"]):
        _report_nonfinite_junction(emb_1bp, pred, target, out["splice_junction_mask"], losses)
    return losses["loss"]


_N_NONFINITE_JUNCTION_REPORTS = 0


def _report_nonfinite_junction(emb_1bp, pred, target, mask, losses) -> None:
    """Print, for the first few non-finite junction losses, where they come from."""
    global _N_NONFINITE_JUNCTION_REPORTS
    if _N_NONFINITE_JUNCTION_REPORTS >= 5:
        return
    _N_NONFINITE_JUNCTION_REPORTS += 1

    def _stats(x: Tensor) -> str:
        x = x.detach().float()
        finite = torch.isfinite(x)
        top = x[finite].abs().max().item() if finite.any() else float("nan")
        return f"{x.dtype if x.dtype != torch.float32 else 'fp32'} finite={finite.all().item()} max|x|={top:.3g}"

    parts = ", ".join(f"{k}={v.item():.4g}" for k, v in losses.items())
    print(
        f"  WARNING: non-finite junction loss ({_N_NONFINITE_JUNCTION_REPORTS}/5 shown): "
        f"emb_1bp[{emb_1bp.dtype}] {_stats(emb_1bp)}; pred {_stats(pred)}; "
        f"target {_stats(target)}; mask sites={int(mask.any(dim=-1).sum())}; {parts}"
    )


def train_epoch_splice(
    model: nn.Module,
    usage_head: "nn.Module | dict[int, nn.Module] | None",
    train_loader: "DataLoader",
    optimizer: "Optimizer",
    scheduler: "LambdaLR | None",
    device: torch.device,
    cls_weight: float = 1.0,
    usage_weight: float = 1.0,
    class_weights: Tensor | None = None,
    use_amp: bool = True,
    accumulation_steps: int = 1,
    log_every: int = 50,
    epoch: int = 0,
    logger: "TrainingLogger | None" = None,
    max_grad_norm: float = 1.0,
    usage_delta_from_mean: bool = False,
    usage_loss_weights: dict | None = None,
    tissue_cond_groups: "list | dict | None" = None,
    usage_traj_warmup_epochs: int = 0,
    junction_head: "nn.Module | dict[int, nn.Module] | None" = None,
    junction_weight: float = 0.0,
    max_consecutive_nonfinite: int = 200,
    tissue_contrast_min_conditions: int = 2,
    distiller: Any = None,
    start_batch: int = 0,
    max_steps: int = 0,
    on_optimizer_step: "Callable[[int, int], None] | None" = None,
) -> SpliceTrainMetrics:
    """Train the splice classification and usage heads for one epoch.

    Mid-epoch resume / truncated epochs:

    * ``start_batch``: number of batches of this epoch already trained on (a
      multiple of ``accumulation_steps``). The loader must already skip them
      (``SpeciesGroupedSampler.skip_next_batches``); this only offsets the batch
      and optimizer-step counters so accumulation windows and logging line up.
    * ``max_steps``: stop the epoch after this many optimizer steps (0 = full epoch).
    * ``on_optimizer_step(step, batches_done)``: called after every optimizer step,
      e.g. to write a mid-epoch checkpoint. ``batches_done`` counts from the start of
      the epoch (including ``start_batch``).

    ``distiller`` (a :class:`~alphagenome_pytorch.extensions.finetuning.\
splice_distill.SpliceDistiller`, optional) adds a distillation loss towards the
    frozen pretrained model's predictions on the same windows, to limit forgetting.

    Batches with a non-finite loss are dropped (counted in the log line as
    ``nonfinite_dropped``); ``max_consecutive_nonfinite`` of them in a row (0 to
    disable) raises, since that means the model itself is producing inf/NaN.

    ``tissue_cond_groups`` groups condition indices by tissue (each ordered by
    timepoint) so the trajectory/delta usage-loss terms measure *within-tissue*
    developmental dynamics. Pass a ``list[list[int]]`` for single-species training
    or a ``dict[organism_index, list[list[int]]]`` for multi-species.

    ``usage_traj_warmup_epochs`` linearly ramps the delta_mse/trajectory_pearson loss
    weights from 0 to their configured values over the first N epochs (0 = off), so
    the level (BCE) is learned before the trajectory terms are applied at full strength.

    The model trunk is run with ``embeddings_only=True`` to extract 1 bp NCL
    embeddings, which are then passed to both heads.

    Args:
        model: AlphaGenome trunk + splice heads.  The classification head
            is accessed via ``model.splice_sites_classification_head``.
        usage_head: Per-dataset usage head (or ``None`` to skip usage loss).
            May also be a ``dict[organism_index, nn.Module]`` for multi-species
            training where each species has its own usage head with a different
            number of conditions.  In that case
            :class:`~alphagenome_pytorch.extensions.finetuning.splice_datasets\
.SpeciesGroupedSampler` must be used so every batch is single-species.
        train_loader: DataLoader yielding dicts from :class:`~alphagenome_pytorch\
.extensions.finetuning.splice_datasets.SpliceSiteDataset` via
            :func:`~alphagenome_pytorch.extensions.finetuning.splice_datasets\
.collate_splice`.
        optimizer: Optimizer covering classification head params + usage head
            params (and any adapter/LoRA params on the trunk).
        scheduler: Optional LR scheduler; stepped once per optimizer step.
        device: Device to run on.
        cls_weight: Scalar weight for the classification loss (default: 1.0).
        usage_weight: Scalar weight for the usage loss (default: 1.0).
        class_weights: Optional 1-D Tensor of length 5 for
            :func:`~alphagenome_pytorch.extensions.finetuning.splice_losses\
.splice_classification_loss` class reweighting;
            see :func:`~alphagenome_pytorch.extensions.finetuning.splice_losses\
.compute_splice_class_weights`.
        use_amp: Use ``torch.amp.autocast`` for mixed-precision training
            (default: ``True``, only active on CUDA).
        accumulation_steps: Gradient accumulation steps (default: 1).
        log_every: Print training stats every N optimizer steps.
        epoch: Current epoch number (used for logging only).
        junction_head: Optional junction head, or ``dict[organism_index,
            nn.Module]`` like *usage_head*.  Used when batches carry junction
            targets (``SpliceSiteDataset(junction_index=...)``).
        junction_weight: Weight of the junction loss (default 0: off).

    Returns:
        :class:`SpliceTrainMetrics` with averaged losses and accuracies.
    """
    model.train()
    if distiller is not None:
        distiller.train()
    if isinstance(usage_head, dict):
        for h in usage_head.values():
            h.train()
            h.to(device)
    elif usage_head is not None:
        usage_head.train()
        usage_head.to(device)

    import gc
    
    metrics = SpliceTrainMetrics()
    # Track optional usage loss components only when they are enabled.
    usage_bce_sum = 0.0
    usage_delta_sum = 0.0
    usage_traj_sum = 0.0
    usage_tcorr_sum = 0.0
    usage_trmse_sum = 0.0
    usage_tcontrast_sum = 0.0
    n_usage_bce_batches = 0
    n_usage_delta_batches = 0
    n_usage_traj_batches = 0
    n_usage_tcorr_batches = 0
    n_usage_trmse_batches = 0
    n_usage_tcontrast_batches = 0
    step = start_batch // max(accumulation_steps, 1)
    amp_device = device.type if hasattr(device, "type") else str(device).split(":")[0]
    amp_enabled = use_amp and amp_device == "cuda"
    amp_dtype = _amp_dtype(amp_device)
    n_nonfinite = 0            # batches dropped this epoch for a non-finite loss
    consecutive_nonfinite = 0  # abort once this reaches max_consecutive_nonfinite

    optimizer.zero_grad()

    # Trajectory warm-up: for the first N (1-indexed) epochs the delta_mse/
    # trajectory_pearson weights are linearly ramped from 0 (epoch 1) up to their
    # configured values, reaching full strength at epoch N+1 — so BCE establishes
    # the level fit before the trajectory terms reach full gradient pressure,
    # instead of jumping in at once.
    # usage_traj_warmup_epochs <= 0 means no warm-up (full strength from epoch 1).
    _TRAJ_KEYS = ("delta_mse", "trajectory_pearson")
    _traj_scale = 1.0
    if usage_loss_weights and usage_traj_warmup_epochs and usage_traj_warmup_epochs > 0:
        _traj_scale = min(1.0, max(0.0, (epoch - 1) / usage_traj_warmup_epochs))
        epoch_usage_weights = {k: (v * _traj_scale if k in _TRAJ_KEYS else v)
                               for k, v in usage_loss_weights.items()}
    else:
        epoch_usage_weights = usage_loss_weights

    def _groups_for(org: int):
        if isinstance(tissue_cond_groups, dict):
            return tissue_cond_groups.get(org)
        return tissue_cond_groups

    epoch_start = time.perf_counter()
    step_start  = time.perf_counter()

    recent_batch_times = []  # Track recent batch times for rolling average
    for batch_idx, batch in enumerate(train_loader, start=start_batch):
        if max_steps > 0 and step >= max_steps:
            break
        batch_start = time.perf_counter()
        seq = batch["sequence"].to(device)
        org_idx = batch["organism_index"].to(device)
        cls_labels = batch["classification_labels"].to(device)

        # Resolve per-batch usage head (dict keyed by organism_index)
        if isinstance(usage_head, dict):
            batch_org = int(batch["organism_index"][0].item())
            active_usage_head = usage_head.get(batch_org)
        else:
            active_usage_head = usage_head


        # Single-GPU mode
        with nullcontext():
            with autocast(amp_device, dtype=amp_dtype, enabled=amp_enabled):
                # Frozen-teacher targets first (no grad), so only their small
                # outputs are alive during the student's forward/backward.
                distill_targets = (
                    distiller.teacher_targets(seq, org_idx, batch) if distiller is not None else None
                )
                # Run trunk (encoder + transformer + decoder) to get 1 bp embeddings
                outputs = model.forward(
                    seq, org_idx,
                    resolutions=(1,),
                    channels_last=False,
                    embeddings_only=True,
                )
                emb_1bp = outputs["embeddings_1bp"]  # (B, TRUNK_DIM, S) NCL

                # ── Classification loss ─────────────────────────────────────────
                cls_out = model.splice_sites_classification_head(
                    emb_1bp, org_idx, channels_last=True
                )
                # Apply loss mask if present in batch
                loss_mask = batch.get("loss_mask")
                if loss_mask is not None:
                    loss_mask = loss_mask.to(device)
                cls_loss_val, cls_acc = splice_classification_loss(
                    cls_out["logits"], cls_labels, class_weights=class_weights, loss_mask=loss_mask
                )
                total_loss = cls_weight * cls_loss_val

                # ── Usage loss (optional) ────────────────────────────────────────
                usage_loss_val = torch.tensor(0.0, device=device)
                usage_corr = {}
                if active_usage_head is not None and "usage_positions" in batch:
                    usage_pos = batch["usage_positions"].to(device)
                    usage_vals = batch["usage_values"].to(device)
                    usage_mask = batch["usage_mask"].to(device)
                    usage_cov = batch.get("usage_coverage")
                    if usage_cov is not None:
                        usage_cov = usage_cov.to(device)

                    usage_out = active_usage_head(emb_1bp, org_idx, channels_last=True)
                    logits = usage_out["logits"]
                    usage_loss_val, usage_corr = splice_usage_loss(
                        logits,
                        usage_pos,
                        usage_vals,
                        usage_mask,
                        delta_from_mean=usage_delta_from_mean,
                        usage_loss_weights=epoch_usage_weights,
                        tissue_cond_groups=_groups_for(int(org_idx[0].item())),
                        usage_coverage=usage_cov,
                        tissue_contrast_min_conditions=tissue_contrast_min_conditions,
                    )

                total_loss = total_loss + usage_weight * usage_loss_val

                # ── Junction loss (optional) ─────────────────────────────────────
                junction_loss_val = torch.tensor(0.0, device=device)
                if junction_weight > 0:
                    junction_loss_val = _junction_loss(junction_head, emb_1bp, org_idx, batch, device)
                    total_loss = total_loss + junction_weight * junction_loss_val

                # ── Distillation towards the frozen pretrained model (optional) ──
                distill_loss_val = torch.tensor(0.0, device=device)
                distill_parts: dict[str, float] = {}
                if distill_targets is not None:
                    distill_loss_val, distill_parts = distiller.loss(
                        distill_targets, emb_1bp, cls_out["logits"]
                    )
                    total_loss = total_loss + distill_loss_val
                    del distill_targets
            # A non-finite batch is dropped (no backward), but the loop still falls
            # through to the accumulation-boundary check below: a bare `continue`
            # here used to skip the optimizer step whenever the dropped batch was
            # the last of its accumulation window, silently merging two windows.
            batch_ok = bool(torch.isfinite(total_loss))
            if not batch_ok:
                n_nonfinite += 1
                consecutive_nonfinite += 1
                if n_nonfinite <= 5:
                    print(
                        f"  WARNING: non-finite loss at epoch {epoch} batch {batch_idx+1} "
                        f"(organism {int(org_idx[0].item())}): cls={cls_loss_val.item():.4g} "
                        f"usage={float(usage_loss_val):.4g} junction={float(junction_loss_val):.4g} "
                        f"distill={distill_loss_val.item():.4g} "
                        f"— batch dropped ({n_nonfinite} this epoch; further ones are only counted)"
                    )
                if max_consecutive_nonfinite > 0 and consecutive_nonfinite >= max_consecutive_nonfinite:
                    raise RuntimeError(
                        f"{consecutive_nonfinite} consecutive non-finite training losses at epoch "
                        f"{epoch} batch {batch_idx+1}: the model is producing inf/NaN, not just "
                        f"hitting an odd batch. Aborting instead of burning walltime; resume from "
                        f"the last epoch checkpoint with a lower lr."
                    )
            else:
                consecutive_nonfinite = 0

            # Only accumulate breakdown stats for batches that actually
            # contributed to the update — otherwise a single skipped batch
            # with a non-finite component (e.g. bce_loss) would poison the
            # running sum with NaN for the rest of the epoch, even though
            # the optimizer correctly skipped it above.
            if not batch_ok:
                usage_corr = {}
            if "bce_loss" in usage_corr and math.isfinite(usage_corr["bce_loss"]):
                usage_bce_sum += usage_corr["bce_loss"]
                n_usage_bce_batches += 1
            if "delta_loss" in usage_corr and math.isfinite(usage_corr["delta_loss"]):
                usage_delta_sum += usage_corr["delta_loss"]
                n_usage_delta_batches += 1
            if "trajectory_loss" in usage_corr and math.isfinite(usage_corr["trajectory_loss"]):
                usage_traj_sum += usage_corr["trajectory_loss"]
                n_usage_traj_batches += 1
            _tc = usage_corr.get("trajectory_corr")
            if _tc is not None and math.isfinite(_tc):
                usage_tcorr_sum += _tc
                n_usage_tcorr_batches += 1
            _trmse = usage_corr.get("trajectory_rmse")
            if _trmse is not None and math.isfinite(_trmse):
                usage_trmse_sum += _trmse
                n_usage_trmse_batches += 1
            if "tissue_contrast_loss" in usage_corr and math.isfinite(usage_corr["tissue_contrast_loss"]):
                usage_tcontrast_sum += usage_corr["tissue_contrast_loss"]
                n_usage_tcontrast_batches += 1

            # Scale for accumulation
            if batch_ok:
                (total_loss / accumulation_steps).backward()

        if (batch_idx + 1) % accumulation_steps == 0:
            # Gradient clipping to prevent exploding gradients
            if max_grad_norm > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_grad_norm,
                )
                # Skip optimizer step if gradients contain NaN/Inf
                if not torch.isfinite(grad_norm):
                    print(
                        f"  WARNING: Non-finite grad norm ({grad_norm:.4f}) at "
                        f"epoch {epoch} batch {batch_idx+1} — skipping step"
                    )
                    optimizer.zero_grad()
                    step += 1
                    continue

            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad()
            step += 1
            
            # Force garbage collection after optimizer step (every accumulation_steps batches)
            # This helps release memory from gradient accumulation
            gc.collect()

            # Accumulate metrics (from the window's last batch, if it was finite)
            if batch_ok:
                metrics.loss += total_loss.item()
                metrics.cls_loss += cls_loss_val.item()
                metrics.usage_loss += usage_loss_val.item()
                metrics.junction_loss += junction_loss_val.item()
                metrics.distill_loss += distill_loss_val.item()
                metrics.distill_cls_loss += distill_parts.get("distill_cls_loss", 0.0)
                metrics.distill_usage_loss += distill_parts.get("distill_usage_loss", 0.0)
                metrics.distill_junction_loss += distill_parts.get("distill_junction_loss", 0.0)
                # No correlation tracking
                metrics.n_usage_valid_pairs += usage_corr.get("n_valid", 0)
                metrics.n_usage_marker_sites += usage_corr.get("n_marker_sites", 0)
                metrics.n_batches += 1

            if log_every > 0 and step % log_every == 0:
                _nb = max(metrics.n_batches, 1)
                avg = metrics.loss / _nb
                avg_cls = metrics.cls_loss / _nb
                avg_usg = metrics.usage_loss / _nb
                avg_jx = metrics.junction_loss / _nb
                junction_str = f"  junction={avg_jx:.4f}" if junction_weight > 0 else ""
                if distiller is not None:
                    junction_str += (
                        f"  distill={metrics.distill_loss / _nb:.4f}"
                        f" (cls={metrics.distill_cls_loss / _nb:.4f}"
                        f" usage={metrics.distill_usage_loss / _nb:.4f}"
                        + (f" junction={metrics.distill_junction_loss / _nb:.4f}"
                           if distiller.junction_weight > 0 else "")
                        + ")"
                    )
                # Compute rolling average of recent batch times (in seconds)
                avg_batch_time = sum(recent_batch_times) / len(recent_batch_times) if recent_batch_times else 0.0
                elapsed = time.perf_counter() - step_start
                sps = log_every / elapsed  # optimizer steps per second
                usage_bce = usage_corr.get("bce_loss")
                usage_delta = usage_corr.get("delta_loss")
                usage_traj = usage_corr.get("trajectory_loss")
                usage_tcorr = usage_corr.get("trajectory_corr")
                usage_trmse = usage_corr.get("trajectory_rmse")
                usage_tcontrast = usage_corr.get("tissue_contrast_loss")
                usage_bce_str = f" usage_bce={usage_bce:.4f}" if usage_bce is not None else ""
                usage_delta_str = f" usage_mse_delta={usage_delta:.4f}" if usage_delta is not None else ""
                usage_traj_str = f" usage_traj={usage_traj:.4f}" if usage_traj is not None else ""
                _traj_configured = bool(usage_loss_weights) and any(
                    float(usage_loss_weights.get(k, 0.0)) != 0.0 for k in _TRAJ_KEYS)
                if _traj_configured and _traj_scale < 1.0:
                    usage_traj_str += f" [traj warmup: scale={_traj_scale:.2f}]"
                usage_tcorr_str = f" traj_r={usage_tcorr:.3f}" if usage_tcorr is not None else ""
                usage_trmse_str = f" traj_rmse={usage_trmse:.4f}" if usage_trmse is not None else ""
                usage_tcontrast_str = f" tissue_contrast={usage_tcontrast:.4f}" if usage_tcontrast is not None else ""
                # Peak RSS so far (never decreases) -- cheap way to see host-memory
                # growth trends directly in the training log, e.g. to tell a genuine
                # per-step leak apart from a one-time startup/warmup cost.
                rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
                print(
                    f"  Epoch {epoch} step {step:5d} | "
                    f"loss={avg:.4f}  cls={avg_cls:.4f}  usage={avg_usg:.4f}" + junction_str +
                    usage_bce_str + usage_delta_str + usage_traj_str + usage_tcorr_str + usage_trmse_str +
                    usage_tcontrast_str +
                    f"  {sps:.2f} steps/s  batch_time={avg_batch_time:.2f}s  rss_peak={rss_gb:.2f}GB"
                    + (f"  nonfinite_dropped={n_nonfinite}" if n_nonfinite else "")
                )
                # Add to logger
                log_metrics = {
                    "epoch": epoch,
                    "train_loss": avg,
                    "train_cls_loss": avg_cls,
                    "train_usage_loss": avg_usg,
                    "steps_per_sec": sps,
                    "avg_batch_time_s": avg_batch_time,
                }
                if junction_weight > 0:
                    log_metrics["train_junction_loss"] = avg_jx
                if distiller is not None:
                    log_metrics["train_distill_loss"] = metrics.distill_loss / _nb
                    log_metrics["train_distill_cls_loss"] = metrics.distill_cls_loss / _nb
                    log_metrics["train_distill_usage_loss"] = metrics.distill_usage_loss / _nb
                    log_metrics["train_distill_junction_loss"] = metrics.distill_junction_loss / _nb
                if usage_bce is not None:
                    log_metrics["train_usage_bce_loss"] = usage_bce
                if usage_delta is not None:
                    log_metrics["train_usage_mse_delta_loss"] = usage_delta
                if usage_traj is not None:
                    log_metrics["train_usage_trajectory_loss"] = usage_traj
                if usage_tcorr is not None:
                    log_metrics["train_usage_trajectory_corr"] = usage_tcorr
                    log_metrics["train_usage_traj_weight_scale"] = _traj_scale
                if usage_trmse is not None:
                    log_metrics["train_usage_trajectory_rmse"] = usage_trmse
                if usage_tcontrast is not None:
                    log_metrics["train_usage_tissue_contrast_loss"] = usage_tcontrast
                    log_metrics["train_usage_n_marker_sites"] = usage_corr.get("n_marker_sites", 0)
                if logger is not None:
                    logger.log_step(log_metrics)
                step_start = time.perf_counter()

            if on_optimizer_step is not None:
                on_optimizer_step(step, batch_idx + 1)
        # Track recent batch times for rolling average (logging only)
        batch_end = time.perf_counter()
        batch_time = batch_end - batch_start
        recent_batch_times.append(batch_time)  # seconds for logging
        # Keep only recent batch times (rolling window of 100 batches)
        if len(recent_batch_times) > 100:
            recent_batch_times.pop(0)
        
        # Periodic memory cleanup to prevent RAM accumulation
        if (batch_idx + 1) % 50 == 0:
            gc.collect()  # Force Python garbage collection to free RAM
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        
        # Explicitly delete batch reference to help garbage collection
        del batch

    # Average
    if metrics.n_batches > 0:
        metrics.loss /= metrics.n_batches
        metrics.cls_loss /= metrics.n_batches
        metrics.usage_loss /= metrics.n_batches
        metrics.junction_loss /= metrics.n_batches
        metrics.distill_loss /= metrics.n_batches
        metrics.distill_cls_loss /= metrics.n_batches
        metrics.distill_usage_loss /= metrics.n_batches
        metrics.distill_junction_loss /= metrics.n_batches
    metrics.elapsed_s = time.perf_counter() - epoch_start

    if n_usage_bce_batches > 0:
        metrics.usage_bce_loss = usage_bce_sum / n_usage_bce_batches
    if n_usage_delta_batches > 0:
        metrics.usage_delta_loss = usage_delta_sum / n_usage_delta_batches
    if n_usage_traj_batches > 0:
        metrics.usage_trajectory_loss = usage_traj_sum / n_usage_traj_batches
    if n_usage_tcorr_batches > 0:
        metrics.usage_trajectory_corr = usage_tcorr_sum / n_usage_tcorr_batches
    if n_usage_trmse_batches > 0:
        metrics.usage_trajectory_rmse = usage_trmse_sum / n_usage_trmse_batches
    if n_usage_tcontrast_batches > 0:
        metrics.usage_tissue_contrast_loss = usage_tcontrast_sum / n_usage_tcontrast_batches

    # Warn when usage head is present but received zero gradient signal.
    # This typically means there are no matching (position, condition) pairs
    # between the annotation and usage parquet — usually caused by a coordinate
    # mismatch (e.g. usage parquet generated with the wrong position correction).
    has_usage_head = (
        (isinstance(usage_head, dict) and any(v is not None for v in usage_head.values()))
        or (usage_head is not None and not isinstance(usage_head, dict))
    )
    if has_usage_head and metrics.n_usage_valid_pairs == 0 and metrics.n_batches > 0:
        print(
            f"\n{'='*70}\n"
            f" WARNING: Usage head received NO gradient!\n"
            f"{'='*70}\n"
            f"  No valid (position, condition) pairs were found in {metrics.n_batches} batches.\n"
            f"  The usage head will NOT train — predictions will remain at ~0.5.\n\n"
            f"  Most likely cause: COORDINATE MISMATCH\n"
            f"  → If your usage parquet is from Spliser (1-based), use --usage-coord-base 1\n"
            f"  → If already converted to 0-based, use --usage-coord-base 0\n\n"
            f"  Check your --usage-coord-base setting and re-run training.\n"
            f"{'='*70}\n"
        )


    return metrics


@torch.no_grad()
def validate_splice(
    model: nn.Module,
    usage_head: "nn.Module | dict[int, nn.Module] | None",
    val_loader: "DataLoader",
    device: torch.device,
    cls_weight: float = 1.0,
    usage_weight: float = 1.0,
    class_weights: Tensor | None = None,
    use_amp: bool = True,
    usage_delta_from_mean: bool = False,
    usage_loss_weights: dict | None = None,
    tissue_cond_groups: "list | dict | None" = None,
    junction_head: "nn.Module | dict[int, nn.Module] | None" = None,
    junction_weight: float = 0.0,
    tissue_contrast_min_conditions: int = 2,
    distiller: Any = None,
) -> SpliceTrainMetrics:
    """Evaluate the splice heads on the validation set.

    With ``distiller`` the distillation loss is part of ``loss`` (the training
    objective) and is also reported separately (``distill_*``), so the
    forgetting of the pretrained predictions on held-out windows can be followed.

    Args:
        model: AlphaGenome model (same as :func:`train_epoch_splice`).
        usage_head: Per-dataset usage head, or ``None``.  May be a
            ``dict[organism_index, nn.Module]`` for multi-species training;
            see :func:`train_epoch_splice`.
        val_loader: DataLoader from a validation
            :class:`~alphagenome_pytorch.extensions.finetuning.splice_datasets\
.SpliceSiteDataset`.
        device: Device to run on.
        cls_weight: Classification loss weight (default: 1.0).
        usage_weight: Usage loss weight (default: 1.0).
        class_weights: Optional class weights for classification loss.
        use_amp: Use ``torch.amp.autocast`` (default: ``True``).
        junction_head: Optional junction head(s); see :func:`train_epoch_splice`.
        junction_weight: Junction loss weight (default 0: off).

    Returns:
        :class:`SpliceTrainMetrics` averaged over the validation set.
    """
    import gc
    
    model.eval()
    if distiller is not None:
        distiller.eval()
    if isinstance(usage_head, dict):
        for h in usage_head.values():
            h.eval()
    elif usage_head is not None:
        usage_head.eval()

    metrics = SpliceTrainMetrics()
    species_sums: dict[int, dict[str, float]] = {}
    usage_bce_sum = 0.0
    usage_delta_sum = 0.0
    usage_traj_sum = 0.0
    usage_tcorr_sum = 0.0
    usage_trmse_sum = 0.0
    usage_tcontrast_sum = 0.0
    n_usage_bce_batches = 0
    n_usage_delta_batches = 0
    n_usage_traj_batches = 0
    n_usage_tcorr_batches = 0
    n_usage_trmse_batches = 0
    n_usage_tcontrast_batches = 0
    amp_device = device.type if hasattr(device, "type") else str(device).split(":")[0]
    amp_enabled = use_amp and amp_device == "cuda"
    amp_dtype = _amp_dtype(amp_device)

    val_start = time.perf_counter()

    for batch_idx, batch in enumerate(val_loader):
        batch_start = time.perf_counter()
        seq = batch["sequence"].to(device)
        org_idx = batch["organism_index"].to(device)
        cls_labels = batch["classification_labels"].to(device)

        # Resolve per-batch usage head
        batch_org = int(batch["organism_index"][0].item())
        if isinstance(usage_head, dict):
            active_usage_head = usage_head.get(batch_org)
        else:
            active_usage_head = usage_head

        with autocast(amp_device, dtype=amp_dtype, enabled=amp_enabled):
            distill_targets = (
                distiller.teacher_targets(seq, org_idx, batch) if distiller is not None else None
            )
            outputs = model.forward(
                seq, org_idx,
                resolutions=(1,),
                channels_last=False,
                embeddings_only=True,
            )
            emb_1bp = outputs["embeddings_1bp"]

            cls_out = model.splice_sites_classification_head(
                emb_1bp, org_idx, channels_last=True
            )
            # Apply loss mask if present in batch
            loss_mask = batch.get("loss_mask")
            if loss_mask is not None:
                loss_mask = loss_mask.to(device)
            cls_loss_val, cls_acc = splice_classification_loss(
                cls_out["logits"], cls_labels, class_weights=class_weights, loss_mask=loss_mask
            )
            total_loss = cls_weight * cls_loss_val

            usage_loss_val = torch.tensor(0.0, device=device)
            usage_corr = {}
            if active_usage_head is not None and "usage_positions" in batch:
                usage_pos = batch["usage_positions"].to(device)
                usage_vals = batch["usage_values"].to(device)
                usage_mask = batch["usage_mask"].to(device)
                usage_cov = batch.get("usage_coverage")
                if usage_cov is not None:
                    usage_cov = usage_cov.to(device)

                usage_out = active_usage_head(emb_1bp, org_idx, channels_last=True)
                logits = usage_out["logits"]
                _groups = (tissue_cond_groups.get(batch_org)
                           if isinstance(tissue_cond_groups, dict) else tissue_cond_groups)
                usage_loss_val, usage_corr = splice_usage_loss(
                    logits,
                    usage_pos,
                    usage_vals,
                    usage_mask,
                    delta_from_mean=usage_delta_from_mean,
                    usage_loss_weights=usage_loss_weights,
                    tissue_cond_groups=_groups,
                    usage_coverage=usage_cov,
                    tissue_contrast_min_conditions=tissue_contrast_min_conditions,
                )

                if "bce_loss" in usage_corr:
                    usage_bce_sum += usage_corr["bce_loss"]
                    n_usage_bce_batches += 1
                if "delta_loss" in usage_corr:
                    usage_delta_sum += usage_corr["delta_loss"]
                    n_usage_delta_batches += 1
                if "trajectory_loss" in usage_corr:
                    usage_traj_sum += usage_corr["trajectory_loss"]
                    n_usage_traj_batches += 1
                _tc = usage_corr.get("trajectory_corr")
                if _tc is not None and math.isfinite(_tc):
                    usage_tcorr_sum += _tc
                    n_usage_tcorr_batches += 1
                _trmse = usage_corr.get("trajectory_rmse")
                if _trmse is not None and math.isfinite(_trmse):
                    usage_trmse_sum += _trmse
                    n_usage_trmse_batches += 1
                if "tissue_contrast_loss" in usage_corr and math.isfinite(usage_corr["tissue_contrast_loss"]):
                    usage_tcontrast_sum += usage_corr["tissue_contrast_loss"]
                    n_usage_tcontrast_batches += 1

            total_loss = total_loss + usage_weight * usage_loss_val

            junction_loss_val = torch.tensor(0.0, device=device)
            if junction_weight > 0:
                junction_loss_val = _junction_loss(junction_head, emb_1bp, org_idx, batch, device)
                total_loss = total_loss + junction_weight * junction_loss_val

            distill_loss_val = torch.tensor(0.0, device=device)
            distill_parts: dict[str, float] = {}
            if distill_targets is not None:
                distill_loss_val, distill_parts = distiller.loss(
                    distill_targets, emb_1bp, cls_out["logits"]
                )
                total_loss = total_loss + distill_loss_val
                del distill_targets

        if not torch.isfinite(total_loss):
            print(
                f"  WARNING: Non-finite validation loss at batch {batch_idx+1} "
                f"(organism {batch_org}) — excluding from val metrics"
            )
            del batch
            continue

        metrics.loss += total_loss.item()
        metrics.cls_loss += cls_loss_val.item()
        metrics.usage_loss += usage_loss_val.item()
        metrics.junction_loss += junction_loss_val.item()
        metrics.distill_loss += distill_loss_val.item()
        metrics.distill_cls_loss += distill_parts.get("distill_cls_loss", 0.0)
        metrics.distill_usage_loss += distill_parts.get("distill_usage_loss", 0.0)
        metrics.distill_junction_loss += distill_parts.get("distill_junction_loss", 0.0)
        # No correlation tracking
        metrics.n_usage_valid_pairs += usage_corr.get("n_valid", 0)
        metrics.n_usage_marker_sites += usage_corr.get("n_marker_sites", 0)
        metrics.n_batches += 1

        if batch_org not in species_sums:
            species_sums[batch_org] = {
                "loss": 0.0,
                "cls_loss": 0.0,
                "usage_loss": 0.0,
                "junction_loss": 0.0,
                "distill_cls_loss": 0.0,
                "distill_usage_loss": 0.0,
                "distill_junction_loss": 0.0,
                "traj_corr": 0.0,
                "n_traj_corr": 0.0,
                "traj_rmse": 0.0,
                "n_traj_rmse": 0.0,
                "tissue_contrast_loss": 0.0,
                "n_tissue_contrast_loss": 0.0,
                "n_batches": 0.0,
            }
        species_sums[batch_org]["loss"] += total_loss.item()
        species_sums[batch_org]["cls_loss"] += cls_loss_val.item()
        species_sums[batch_org]["usage_loss"] += usage_loss_val.item()
        species_sums[batch_org]["junction_loss"] += junction_loss_val.item()
        species_sums[batch_org]["distill_cls_loss"] += distill_parts.get("distill_cls_loss", 0.0)
        species_sums[batch_org]["distill_usage_loss"] += distill_parts.get("distill_usage_loss", 0.0)
        species_sums[batch_org]["distill_junction_loss"] += distill_parts.get("distill_junction_loss", 0.0)
        _tc = usage_corr.get("trajectory_corr")
        if _tc is not None and math.isfinite(_tc):
            species_sums[batch_org]["traj_corr"] += _tc
            species_sums[batch_org]["n_traj_corr"] += 1.0
        _trmse = usage_corr.get("trajectory_rmse")
        if _trmse is not None and math.isfinite(_trmse):
            species_sums[batch_org]["traj_rmse"] += _trmse
            species_sums[batch_org]["n_traj_rmse"] += 1.0
        _ttc = usage_corr.get("tissue_contrast_loss")
        if _ttc is not None and math.isfinite(_ttc):
            species_sums[batch_org]["tissue_contrast_loss"] += _ttc
            species_sums[batch_org]["n_tissue_contrast_loss"] += 1.0
        species_sums[batch_org]["n_batches"] += 1.0
        
        # Periodic memory cleanup in validation (RAM + GPU)
        if (batch_idx + 1) % 50 == 0:
            gc.collect()  # Force Python garbage collection
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        
        # Explicitly delete batch reference
        del batch

    if metrics.n_batches > 0:
        metrics.loss /= metrics.n_batches
        metrics.cls_loss /= metrics.n_batches
        metrics.usage_loss /= metrics.n_batches
        metrics.junction_loss /= metrics.n_batches
        metrics.distill_loss /= metrics.n_batches
        metrics.distill_cls_loss /= metrics.n_batches
        metrics.distill_usage_loss /= metrics.n_batches
        metrics.distill_junction_loss /= metrics.n_batches
    metrics.elapsed_s = time.perf_counter() - val_start

    if n_usage_bce_batches > 0:
        metrics.usage_bce_loss = usage_bce_sum / n_usage_bce_batches
    if n_usage_delta_batches > 0:
        metrics.usage_delta_loss = usage_delta_sum / n_usage_delta_batches
    if n_usage_traj_batches > 0:
        metrics.usage_trajectory_loss = usage_traj_sum / n_usage_traj_batches
    if n_usage_tcorr_batches > 0:
        metrics.usage_trajectory_corr = usage_tcorr_sum / n_usage_tcorr_batches
    if n_usage_trmse_batches > 0:
        metrics.usage_trajectory_rmse = usage_trmse_sum / n_usage_trmse_batches
    if n_usage_tcontrast_batches > 0:
        metrics.usage_tissue_contrast_loss = usage_tcontrast_sum / n_usage_tcontrast_batches

    for org_idx, sums in species_sums.items():
        n_batches = sums["n_batches"]
        if n_batches > 0:
            sm = {
                "val_loss": sums["loss"] / n_batches,
                "val_cls_loss": sums["cls_loss"] / n_batches,
                "val_usage_loss": sums["usage_loss"] / n_batches,
            }
            if junction_weight > 0:
                sm["val_junction_loss"] = sums["junction_loss"] / n_batches
            if distiller is not None:
                sm["val_distill_cls_loss"] = sums["distill_cls_loss"] / n_batches
                sm["val_distill_usage_loss"] = sums["distill_usage_loss"] / n_batches
                if distiller.junction_weight > 0:
                    sm["val_distill_junction_loss"] = sums["distill_junction_loss"] / n_batches
            if sums["n_traj_corr"] > 0:
                sm["val_usage_trajectory_corr"] = sums["traj_corr"] / sums["n_traj_corr"]
            if sums["n_traj_rmse"] > 0:
                sm["val_usage_trajectory_rmse"] = sums["traj_rmse"] / sums["n_traj_rmse"]
            if sums["n_tissue_contrast_loss"] > 0:
                sm["val_usage_tissue_contrast_loss"] = sums["tissue_contrast_loss"] / sums["n_tissue_contrast_loss"]
            metrics.species_metrics[org_idx] = sm

    # No correlation logging

    return metrics
