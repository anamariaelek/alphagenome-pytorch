"""Fine-tuning heads for AlphaGenome.

Provides factory functions to create fine-tuning heads:
- :func:`create_finetuning_head` for BigWig-based GenomeTracks heads.
- :func:`create_splice_classification_finetuning_head` for splice-site
  classification (5-class softmax).
- :func:`create_splice_usage_finetuning_head` for per-condition splice-site
  usage prediction (sigmoid, n_conditions outputs); with ``stranded=True`` a
  :class:`StrandMergedSpliceUsageHead`, which can start from pretrained usage
  tracks (:func:`usage_track_rows`, :func:`init_usage_head_from_pretrained`).
- :func:`create_splice_junction_finetuning_head` for per-condition splice
  junction read counts (donor × acceptor pairs).
"""
from __future__ import annotations

import torch
from typing import Literal

from alphagenome_pytorch.heads import (
    GenomeTracksHead,
    SpliceSitesClassificationHead,
    SpliceSitesJunctionHead,
    SpliceSitesUsageHead,
    TRUNK_DIM,
)


# All supported assay types and their squashing behavior
# Only RNA-seq uses squashing (power law expansion)
ASSAY_TYPES = {
    'rna_seq': {'apply_squashing': True, 'default_resolutions': (1, 128)},
    'atac': {'apply_squashing': False, 'default_resolutions': (1, 128)},
    'dnase': {'apply_squashing': False, 'default_resolutions': (1, 128)},
    'procap': {'apply_squashing': False, 'default_resolutions': (1, 128)},
    'cage': {'apply_squashing': False, 'default_resolutions': (1, 128)},
    'chip_tf': {'apply_squashing': False, 'default_resolutions': (128,)},
    'chip_histone': {'apply_squashing': False, 'default_resolutions': (128,)},
}


def create_finetuning_head(
    assay_type: Literal['rna_seq', 'atac', 'dnase', 'procap', 'cage', 'chip_tf', 'chip_histone'],
    n_tracks: int,
    resolutions: list[int] | tuple[int, ...] | None = None,
    num_organisms: int = 1,
    track_means: torch.Tensor | None = None,
    init_scheme: Literal['truncated_normal', 'uniform'] = 'truncated_normal',
    encoder_only: bool = False,
) -> GenomeTracksHead:
    """Create a GenomeTracksHead configured for fine-tuning.

    Args:
        assay_type: Type of assay. Controls whether squashing is applied.
            'rna_seq' applies power law expansion.
            All other types do not apply squashing.
        n_tracks: Number of output tracks (e.g., number of cell types).
        resolutions: Output resolutions. Valid values are 1 and/or 128.
            If None, uses default resolutions for the assay type:
            - (1, 128) for atac, dnase, procap, cage, rna_seq
            - (128,) for chip_tf, chip_histone
        num_organisms: Number of organisms. Default: 1 for fine-tuning.
        track_means: Optional track means tensor for scaling.
            Shape: (num_organisms, n_tracks). Defaults to ones.
        init_scheme: Weight initialization scheme for head parameters.
            'truncated_normal' (default): Match JAX - truncated normal for
                weights (std=1/sqrt(fan_in)), zeros for biases.
            'uniform': Legacy PyTorch-style uniform initialization for both
                weights and biases.
        encoder_only: If True, create a head that accepts raw CNN encoder output
            (B, S//128, 1536) instead of full transformer embeddings. Automatically
            restricts resolutions to (128,). Use with ``model.forward(encoder_only=True)``
            for short-sequence fine-tuning (e.g. MPRA assays).

    Returns:
        Configured GenomeTracksHead instance.

    Example:
        >>> head = create_finetuning_head('atac', n_tracks=10)
        >>> head = create_finetuning_head('rna_seq', n_tracks=5, resolutions=(1, 128))
        >>> head = create_finetuning_head('chip_tf', n_tracks=100, resolutions=(128,))
        >>> # Encoder-only head for short sequences
        >>> head = create_finetuning_head('atac', n_tracks=10, encoder_only=True)

    Raises:
        ValueError: If an invalid assay type or resolution is provided.
    """
    if assay_type not in ASSAY_TYPES:
        valid_types = ', '.join(sorted(ASSAY_TYPES.keys()))
        raise ValueError(f"Invalid assay type '{assay_type}'. Must be one of: {valid_types}")

    assay_config = ASSAY_TYPES[assay_type]

    if encoder_only:
        # Encoder output is at 128bp resolution only; the decoder is not run.
        if resolutions is None:
            resolutions = (128,)
        for res in resolutions:
            if res != 128:
                raise ValueError(
                    f"encoder_only heads only support resolution 128 "
                    f"(got {res}). The CNN encoder produces features at 128bp; "
                    f"the decoder is not run in encoder-only mode."
                )
        return GenomeTracksHead(
            in_channels=1536,  # raw encoder output dim (ENCODER_EMBEDDING_DIM)
            num_tracks=n_tracks,
            resolutions=list(resolutions),
            num_organisms=num_organisms,
            apply_squashing=assay_config['apply_squashing'],
            track_means=track_means,
            init_scheme=init_scheme,
        )

    # Use default resolutions for assay type if not specified
    if resolutions is None:
        resolutions = assay_config['default_resolutions']

    valid_resolutions = {1, 128}
    for res in resolutions:
        if res not in valid_resolutions:
            raise ValueError(f"Invalid resolution {res}. Must be one of {valid_resolutions}")

    apply_squashing = assay_config['apply_squashing']

    return GenomeTracksHead(
        in_channels=None,
        num_tracks=n_tracks,
        resolutions=list(resolutions),
        num_organisms=num_organisms,
        apply_squashing=apply_squashing,
        track_means=track_means,
        init_scheme=init_scheme,
    )


def create_splice_classification_finetuning_head(
    num_organisms: int = 1,
) -> SpliceSitesClassificationHead:
    """Create a :class:`~alphagenome_pytorch.heads.SpliceSitesClassificationHead`
    for fine-tuning.

    Produces a 5-class softmax output at 1 bp resolution:
    ``Donor+`` (0), ``Acceptor+`` (1), ``Donor-`` (2), ``Acceptor-`` (3),
    ``Background`` (4).

    Typically used by re-using weights from a pretrained
    ``model.splice_sites_classification_head``.  This factory is provided as
    a convenience when training from scratch or changing ``num_organisms``.

    Args:
        num_organisms: Number of organisms (default: 1 for fine-tuning).

    Returns:
        Configured :class:`~alphagenome_pytorch.heads.SpliceSitesClassificationHead`.

    Example:
        >>> head = create_splice_classification_finetuning_head(num_organisms=1)
    """
    return SpliceSitesClassificationHead(
        in_channels=TRUNK_DIM,
        num_organisms=num_organisms,
    )


class StrandMergedSpliceUsageHead(SpliceSitesUsageHead):
    """Unstranded per-condition usage from a + and a - strand output per condition.

    The pretrained usage head is stranded: each track has a + and a - output, and
    at a site only the output of the site's strand is non-zero (the other one
    predicts ~0.002). Unstranded data (e.g. Brawand, one usage per site and
    tissue) needs one value per condition, and no single linear output can copy a
    pretrained track on both strands (the mean of the two rows' logits predicts
    ~0.07 where the track predicts ~0.6). This head therefore keeps both strand
    outputs (``conv`` has ``2 * n_conditions`` channels: all + outputs, then all -
    outputs) and merges them as the probability that either is used::

        p = 1 - (1 - sigmoid(l+)) * (1 - sigmoid(l-))

    which is the pretrained strand-matched usage when the opposite-strand output
    is ~0. It returns the same keys as :class:`SpliceSitesUsageHead` with
    ``n_conditions`` channels; ``logits`` is logit(p), so losses on logits work
    unchanged. Initialise it from pretrained tracks with
    :func:`init_usage_head_from_pretrained`.
    """

    def __init__(self, n_conditions: int, num_organisms: int = 1, in_channels: int = TRUNK_DIM):
        super().__init__(
            in_channels=in_channels,
            num_output_tracks=2 * n_conditions,
            num_organisms=num_organisms,
        )
        self.n_conditions = n_conditions
        self.num_output_tracks = n_conditions
        self.register_buffer(
            "track_mask", torch.ones(num_organisms, n_conditions, dtype=torch.bool), persistent=False,
        )

    def forward(self, embeddings_1bp, organism_index, channels_last=True):
        n = self.n_conditions
        raw = self.conv(embeddings_1bp, organism_index).float()  # (B, 2n, S)
        # log(1 - p) = log(1 - u+) + log(1 - u-), computed in float32 for stability
        log_q = torch.nn.functional.logsigmoid(-raw[:, :n]) + torch.nn.functional.logsigmoid(-raw[:, n:])
        log_q = log_q.clamp(max=-1e-7)  # p > 0, so logit(p) stays finite
        logits_ncl = torch.log(-torch.expm1(log_q)) - log_q  # logit(p) = log p - log(1 - p)
        if channels_last:
            logits = logits_ncl.transpose(1, 2)
            mask = self.track_mask[organism_index][:, None, :]
        else:
            logits = logits_ncl
            mask = self.track_mask[organism_index][:, :, None]
        return {
            "logits": logits,
            "predictions": torch.sigmoid(logits),
            "track_mask": mask,
        }


def init_usage_head_from_pretrained(
    head: StrandMergedSpliceUsageHead,
    pretrained_state: dict[str, torch.Tensor],
    track_rows: dict[int, tuple[int, int]],
    organism_init: dict[int, int] | None = None,
) -> list[int]:
    """Copy pretrained usage-track rows into a :class:`StrandMergedSpliceUsageHead`.

    Args:
        head: the head to initialise (in place).
        pretrained_state: the pretrained ``splice_sites_usage_head.`` weights with
            that prefix removed (``conv.weight`` (organisms, 734, C), ``conv.bias``).
        track_rows: condition index → (+ row, - row) in the pretrained head.
            Conditions without an entry keep their random initialisation.
        organism_init: new organism → pretrained organism (default: identity, or
            pretrained organism 0 beyond the pretrained organisms).

    Returns:
        The condition indices that were initialised.
    """
    w, b = pretrained_state["conv.weight"], pretrained_state["conv.bias"]
    n = head.n_conditions
    with torch.no_grad():
        for org in range(head.conv.weight.shape[0]):
            src = (organism_init or {}).get(org, org)
            if src >= w.shape[0]:
                src = 0
            for cond, (plus, minus) in track_rows.items():
                head.conv.weight[org, cond] = w[src, plus]
                head.conv.weight[org, n + cond] = w[src, minus]
                head.conv.bias[org, cond] = b[src, plus]
                head.conv.bias[org, n + cond] = b[src, minus]
    return sorted(track_rows)


def usage_track_rows(
    condition_labels: dict[str, int],
    tissue_tracks: dict[str, str],
    metadata_csv: str,
) -> dict[int, tuple[int, int]]:
    """Condition index → (+ row, - row) of the pretrained usage head, by track name.

    Args:
        condition_labels: ``{"Testis_14": 5, ...}`` (tissue = the part before the
            last ``_``, matched case-insensitively against *tissue_tracks*).
        tissue_tracks: tissue → pretrained usage track name (the metadata CSV's
            ``name``, e.g. ``"usage_UBERON:0000473 gtex Testis polyA plus RNA-seq"``).
        metadata_csv: AlphaGenome track metadata (``alphagenome_metadata_<organism>.csv``);
            its first column is the row in the pretrained usage head.

    Raises:
        ValueError: a configured track name is not in the metadata on both strands.
    """
    import pandas as pd

    meta = pd.read_csv(metadata_csv)
    meta = meta[meta["output_type"].astype(str).str.contains("SPLICE_SITE_USAGE")]
    row = {(n, s): int(i) for i, n, s in zip(meta.iloc[:, 0], meta["name"], meta["strand"])}
    tracks = {k.lower(): v for k, v in tissue_tracks.items()}
    out: dict[int, tuple[int, int]] = {}
    for cond_name, cond_idx in condition_labels.items():
        name = tracks.get(cond_name.rsplit("_", 1)[0].lower())
        if name is None:
            continue
        if (name, "+") not in row or (name, "-") not in row:
            raise ValueError(f"usage track {name!r} (condition {cond_name}) not in {metadata_csv} on both strands")
        out[int(cond_idx)] = (row[(name, "+")], row[(name, "-")])
    return out


def create_splice_usage_finetuning_head(
    n_conditions: int,
    num_organisms: int = 1,
    stranded: bool = False,
) -> SpliceSitesUsageHead:
    """Create a :class:`~alphagenome_pytorch.heads.SpliceSitesUsageHead` with
    a dataset-specific number of conditions for fine-tuning.

    Produces sigmoid outputs at 1 bp resolution, one channel per condition.
    Use this when your dataset has fewer (or different) conditions than the
    pretrained model's 734-track head.

    Args:
        n_conditions: Number of output conditions.
        num_organisms: Number of organisms (default: 1 for fine-tuning).
        stranded: build a :class:`StrandMergedSpliceUsageHead` (a + and a -
            output per condition, merged), which can start from pretrained
            usage tracks. The config key ``usage_head_stranded`` records it.

    Returns:
        Configured :class:`~alphagenome_pytorch.heads.SpliceSitesUsageHead`.

    Example:
        >>> head = create_splice_usage_finetuning_head(n_conditions=62)
    """
    if stranded:
        return StrandMergedSpliceUsageHead(n_conditions, num_organisms=num_organisms)
    return SpliceSitesUsageHead(
        in_channels=TRUNK_DIM,
        num_output_tracks=n_conditions,
        num_organisms=num_organisms,
    )


def create_splice_junction_finetuning_head(
    n_conditions: int,
    num_organisms: int = 1,
    pretrained_state: dict[str, torch.Tensor] | None = None,
    organism_init: dict[int, int] | None = None,
    pretrained_num_tissues: tuple[int, ...] = (367, 90),
    tissue_init: dict[int, dict[int, list[int]]] | None = None,
) -> SpliceSitesJunctionHead:
    """Create a :class:`~alphagenome_pytorch.heads.SpliceSitesJunctionHead`
    with a dataset-specific number of conditions for fine-tuning.

    The head predicts read counts for every (donor, acceptor) pair of the
    splice sites passed to it, one track per condition and strand
    (``2 * n_conditions`` outputs).

    Args:
        n_conditions: Number of conditions (tissue × timepoint).
        num_organisms: Number of organisms in the model.
        pretrained_state: Optional state dict of the pretrained junction head
            (keys without the ``splice_sites_junction_head.`` prefix).  When
            given, the shared projection is copied per organism and each
            per-condition RoPE scale/offset is initialised from pretrained
            tissues: the mean of the tissues listed in *tissue_init* for that
            condition, or else the mean over all pretrained tissues.  The
            pretrained tissue parameters are nearly orthogonal, so the
            all-tissue mean is close to zero and a much weaker start than a
            matched tissue.
        organism_init: Mapping new organism index → pretrained organism index
            (default: identity, falling back to 0 = human when the pretrained
            model has no such organism).
        pretrained_num_tissues: Number of valid pretrained tissues per
            pretrained organism (human 367, mouse 90); only those are averaged.
        tissue_init: ``{pretrained organism: {condition: [pretrained tissue
            indices]}}``, e.g. condition ``Testis_3`` → the pretrained testis
            tracks (see ``scripts/finetune_splice.py:junction_tissue_init``).

    Returns:
        Configured :class:`~alphagenome_pytorch.heads.SpliceSitesJunctionHead`.
    """
    head = SpliceSitesJunctionHead(
        in_channels=TRUNK_DIM,
        num_tissues=n_conditions,
        num_organisms=num_organisms,
    )
    if pretrained_state is None:
        # The head initialises its RoPE params to zeros (they are normally loaded);
        # all-zero scales would make every condition identical, so follow the JAX
        # initialiser instead.
        for p in head.rope_params.values():
            torch.nn.init.trunc_normal_(p, std=0.1)
        return head

    conv_w = pretrained_state["conv.weight"]
    conv_b = pretrained_state["conv.bias"]
    n_pretrained = conv_w.shape[0]
    organism_init = organism_init or {}
    with torch.no_grad():
        for org in range(num_organisms):
            src = organism_init.get(org, org)
            if src >= n_pretrained:
                src = 0
            head.conv.weight[org] = conv_w[src]
            head.conv.bias[org] = conv_b[src]
            n_valid = pretrained_num_tissues[src] if src < len(pretrained_num_tissues) else None
            matched = (tissue_init or {}).get(src, {})
            for name, param in head.rope_params.items():
                src_params = pretrained_state[f"rope_params.{name}"][src][:, :n_valid]  # (2, T_pre, H)
                param[org] = src_params.mean(dim=1, keepdim=True).expand_as(param[org])
                for cond, tissues in matched.items():
                    if tissues and cond < n_conditions:
                        param[org, :, cond] = src_params[:, tissues].mean(dim=1)
    return head


# Embedding dimension of the raw CNN encoder output (before transformer/decoder).
ENCODER_EMBEDDING_DIM = 1536

__all__ = [
    'ASSAY_TYPES',
    'ENCODER_EMBEDDING_DIM',
    'create_finetuning_head',
    'create_splice_classification_finetuning_head',
    'create_splice_junction_finetuning_head',
    'create_splice_usage_finetuning_head',
]
