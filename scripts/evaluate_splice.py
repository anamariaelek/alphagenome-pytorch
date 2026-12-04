#!/usr/bin/env python3
"""Evaluate splice-site model performance on a test split.

Computes per-organism:
  - AUPRC for splice site classification
      * Binary: any splice site (Donor/Acceptor) vs. background
      * Per-class one-vs-rest: Donor+, Acceptor+, Donor-, Acceptor-
  - Pearson r for splice site usage (per condition, then averaged)

Usage requires:
  - Model checkpoint (contains best_model.pth and config.json with model architecture)
  - Data config JSON (defines species with genome paths, annotations, BED files)
  - Species to evaluate (can evaluate subsets of species)

Examples
--------
    # Evaluate mouse and rat from a human-trained model
    python scripts/evaluate_splice.py \\
        --checkpoint /path/to/132kb_human_lora \\
        --data-config /data/data_config.json \\
        --eval-species mouse rat \\
        --output-dir /results/predictions \\
        --device cuda

    # Evaluate single species with custom model config
    python scripts/evaluate_splice.py \\
        --checkpoint /path/to/132kb_lora \\
        --model-config /path/to/custom_config.json \\
        --data-config /data/data_config.json \\
        --eval-species rat \\
        --output-dir /results/predictions_rat \\
        --bed /data/human_test.bed /data/mouse_test.bed \\
        --output-dir results/eval
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import os
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

# The default "file_descriptor" sharing strategy holds one open fd per tensor
# passed from a DataLoader worker to the main process until both sides release
# their reference; with num_workers>0 and several usage tensors per batch
# (sequence/usage_positions/usage_values/usage_mask/usage_coverage/...), a long
# inference run can exhaust a low open-fd ulimit, failing partway through with
# "RuntimeError: received 0 items of ancdata". We previously worked around
# this with the "file_system" strategy (named /dev/shm segments instead of
# fds), but on Slurm clusters where /dev/shm is accounted against the job's
# --mem cgroup (e.g. Helix), that just trades an fd leak for a host-memory
# leak. The actual fix is to raise the fd ulimit instead (see slurm/env.sh),
# so we stay on the default strategy here.

from alphagenome_pytorch.utils.paths import expand_path, expand_paths_in_dict


def setup_logging(log_path: Path) -> logging.Logger:
    """Configure logging to write to both file and console."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger("evaluate_splice")
    logger.setLevel(logging.DEBUG)
    
    # Remove any existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # File handler (verbose, all levels)
    fh = logging.FileHandler(log_path, mode="w")
    fh.setLevel(logging.DEBUG)
    
    # Console handler (info and above)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    
    # Formatter with timestamp
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)-8s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


# Splice class labels (must match SpliceSiteAnnotation)
SPLICE_CLASS_NAMES = ["Donor+", "Acceptor+", "Donor-", "Acceptor-"]
BACKGROUND_CLASS = 4
ORGANISM_NAMES = {0: "human", 1: "mouse", 2: "rat", 3: "rabbit", 4: "opossum", 5: "macaque", 6: "chicken"}

# Visual labels and colors matching predict_splicing_windows.py
CLASS_LABELS = {0: 'donor +', 1: 'acceptor +', 2: 'donor -', 3: 'acceptor -', 4: 'no splice site'}
CLASS_COLORS  = {0: '#ff7f00', 1: '#33a02c', 2: '#fdbf6f', 3: '#b2df8a', 4: '#1f78b4'}




# ---------------------------------------------------------------------------
# Source-annotation helpers
# ---------------------------------------------------------------------------

def build_usage_position_set(usage_parquet: str) -> set[tuple[str, int]]:
    """Return set of (chrom, 0-based position) present in usage.parquet."""
    import pandas as pd
    usage_json = Path(usage_parquet).with_suffix(".json")
    with open(usage_json) as f:
        meta = json.load(f)
    none_class = meta["class_labels"].get("None", 4)
    df = pd.read_parquet(usage_parquet)
    df = df[df["Label"] != none_class]
    df["Chromosome"] = df["Chromosome"].astype(str)
    df["Position"]   = df["Position"].astype(int)
    # Convert from 1-based (Spliser format) to 0-based (internal format)
    # This matches SpliceSiteUsageIndex which does: df["Position"] = df["Position"] - 1
    df["Position"] = df["Position"] - 1
    return set(zip(df["Chromosome"], df["Position"]))


def build_gtf_position_set(gtf_parquet: str) -> set[tuple[str, int]]:
    """Return set of (chrom, 0-based position) present in a GTF-derived parquet."""
    import pandas as pd
    df = pd.read_parquet(gtf_parquet)
    df["Chromosome"] = df["Chromosome"].astype(str)
    df["Position"]   = df["Position"].astype(int)
    return set(zip(df["Chromosome"], df["Position"]))






# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate splice AUPRC and usage Pearson r on a test split",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to checkpoint directory (contains best_model.pth + config.json) "
             "or directly to the .pth file. The companion config.json should be in the "
             "same directory. Required unless --pretrained-ag1 is given.",
    )
    parser.add_argument(
        "--pretrained-ag1", default=None, metavar="WEIGHTS",
        help="Evaluate the pre-trained AlphaGenome instead of a fine-tuned checkpoint: "
             "its weights (.safetensors/.pth, with heads). Every species runs as human "
             "(organism_index 0); classification = AlphaGenome's SPLICE_SITES head; usage = "
             "the SPLICE_SITE_USAGE tracks of --ag1-usage-tracks, one per tissue, on the "
             "strand AlphaGenome itself calls a site on (higher splice-site probability).",
    )
    parser.add_argument(
        "--ag1-usage-tracks", default=None, metavar="TSV",
        help="With --pretrained-ag1: tab-separated tissue, plus_index, minus_index (output "
             "indices of AlphaGenome's human SPLICE_SITE_USAGE head). Each tissue becomes "
             "a usage condition <tissue>_0; use --condition-match tissue-latest.",
    )
    parser.add_argument(
        "--model-config",
        default=None,
        help="Optional model config.json path. If not specified, config.json in the --checkpoint "
             "directory will be used. This config defines model architecture, LoRA settings, etc.",
    )
    parser.add_argument(
        "--data-config",
        required=True,
        help="Path to data config JSON containing species definitions with genome paths, "
             "annotation parquets, usage parquets, and test/val BED files.",
    )
    parser.add_argument(
        "--eval-species",
        nargs="+",
        required=True,
        help="Species to evaluate (e.g., 'mouse' 'rat'). Must match keys in --data-config.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--min-coverage", type=int, default=10,
                        help="Min (Alpha+Beta) coverage for usage targets (default: 10)")
    parser.add_argument(
        "--condition-match", choices=["exact", "tissue-latest"], default="exact",
        help="How data usage conditions are paired with a usage head's conditions. "
             "exact (default): identical names. tissue-latest: per tissue, the data's "
             "latest timepoint against the head's latest timepoint of that tissue -- for "
             "adult-only data (Brawand) scored with a developmental (Cardoso-Moreira) head.",
    )
    parser.add_argument(
        "--model-usage-dir", default=None,
        help="Fallback directory for the model's usage condition metadata when the "
             "path in config.json is gone (e.g. a Slurm scratch copy): "
             "<dir>/<Species>/usage.json.",
    )
    parser.add_argument(
        "--impute-unobserved-tissues", dest="impute_unobserved_tissues",
        action=argparse.BooleanOptionalAction, default=None,
        help="With --observed-conditions-only, score tissues where a site has no "
             "observation as usage 0. Default: the model config's "
             "impute_unobserved_tissues (matching training), else True.",
    )
    parser.add_argument("--output-dir", required=True,
                        help="Directory to save results JSON and plots.")
    parser.add_argument(
        "--skip-predictions", action="store_true",
        help="Skip inference; load saved predictions from --output-dir instead.",
    )

    parser.add_argument(
        "--per-condition", action="store_true",
        help="Evaluate and plot usage separately per condition.",
    )
    parser.add_argument(
        "--per-tissue", action="store_true",
        help="Evaluate and plot usage separately per tissue (from usage metadata).",
    )
    parser.add_argument(
        "--trajectory-corr", action="store_true",
        help="Compute per-site, per-tissue trajectory metrics, restricted to "
             "(site, tissue) trajectories eligible under the same excursion filter "
             "used by the training-time trajectory losses (splice_losses._per_tissue_"
             "pearson_loss and _per_tissue_delta_mse) -- i.e. genuinely dynamic, not "
             "flat/noisy/single-point-outlier. Covers both trajectory loss terms: "
             "'trajectory_correlation' (direction/shape, mirrors trajectory_pearson) "
             "and 'trajectory_magnitude' (rmse + amplitude R^2 + trajectory R^2, mirrors delta_mse). "
             "Reports overall and per-tissue values for both, and adds them to "
             "metrics.json. Combine with --skip-predictions to compute this on "
             "already-saved predictions without rerunning inference.",
    )
    parser.add_argument(
        "--traj-min-timepoints", type=int, default=3,
        help="Minimum observed timepoints for a (site, tissue) trajectory to be "
             "eligible for --trajectory-corr (default: 3, matches training).",
    )
    parser.add_argument(
        "--traj-exc-floor", type=float, default=0.08,
        help="Minimum median-filtered excursion from baseline for a (site, tissue) "
             "trajectory to count as genuinely dynamic for --trajectory-corr "
             "(default: 0.08, matches training).",
    )
    parser.add_argument(
        "--tissue-contrast", action="store_true",
        help="Compute per-site, per-tissue one-vs-rest usage-contrast metrics, the "
             "evaluation-time counterpart of the training-time tissue_contrast loss "
             "(splice_losses._tissue_vs_rest_contrast) -- restricted to sites where "
             "a tissue is a genuine one-vs-rest marker (true own-vs-rest contrast > "
             "--tissue-contrast-marker-floor). Reports overall and per-tissue "
             "compression_ratio/rmse/pearson_r/sign_correct_frac and adds them to "
             "metrics.json as 'tissue_contrast'. Combine with --skip-predictions to "
             "compute this on already-saved predictions without rerunning inference.",
    )
    parser.add_argument(
        "--tissue-contrast-marker-floor", type=float, default=0.25,
        help="Minimum true one-vs-rest usage contrast for a (site, tissue) to count "
             "as a genuine marker for --tissue-contrast (default: 0.25, matches "
             "training's marker_floor default).",
    )
    parser.add_argument(
        "--tissue-contrast-min-conditions", type=int, default=None,
        help="Minimum observed conditions required in both the own tissue and the "
             "pooled rest for a (site, tissue) to be scored by --tissue-contrast. "
             "Default: the model config's tissue_contrast_min_conditions (matching "
             "training), else 2. Datasets with one sample per tissue (e.g. Brawand) "
             "need 1, otherwise no site is eligible.",
    )
    parser.add_argument(
        "--observed-conditions-only", action="store_true",
        help="When set, only evaluate usage on conditions observed in the data (and 0s only if no condition in tissue is observed). "
             "Otherwise, evaluate on all conditions (infering 0 usage for unobserved conditions).",
    )
    parser.add_argument(
        "--cross-species-usage", action="store_true",
        help="When set, also evaluate usage predictions from all model species against the target species' conditions (if metadata allows matching). "
             "This enables cross-species evaluation of usage heads.",
    )
    parser.add_argument(
        "--skip-plots", action="store_true",
        help="Skip all plotting (metrics only, faster).",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing predictions. If not set, will skip prediction generation for species with existing predictions.",
    )
    parser.add_argument(
        "--skip-usage", action="store_true",
        help="Skip usage prediction accumulation (e.g., when evaluating a model trained on a different organism).",
    )
    parser.add_argument(
        "--max-windows", type=int, default=None,
        help="Maximum number of test windows to evaluate per species. If set, randomly samples this many windows.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducible sampling when --max-windows is used (default: 42).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Checkpoint / config loading
# ---------------------------------------------------------------------------

def resolve_checkpoint(checkpoint_arg: str) -> tuple[Path, Path]:
    """Return (pth_path, config_path) from a directory or .pth path."""
    p = Path(checkpoint_arg)
    if p.is_dir():
        pth = p / "best_model.pth"
        cfg = p / "config.json"
    else:
        pth = p
        cfg = p.parent / "config.json"

    if not pth.exists():
        sys.exit(f"Checkpoint not found: {pth}")
    if not cfg.exists():
        sys.exit(f"config.json not found: {cfg}")
    return pth, cfg


def _rebase_under_home(path_str: str) -> str | None:
    """If ``path_str`` doesn't exist, try rebasing it onto the current user's home
    directory via the shared ``.../sds/...`` mount convention. Checkpoints trained
    under a different account/machine bake in an absolute path (e.g.
    ``/home/elek/sds/sd17d003/...``) that may not exist here even though the same
    shared storage is mounted under this account's ``$HOME`` (e.g.
    ``/home/hd/hd_hd/hd_mf354/sds/sd17d003/...``). Returns the rebased path if it
    exists, else None.
    """
    marker = "/sds/"
    if marker not in path_str:
        return None
    rebased = str(Path.home() / "sds" / path_str.split(marker, 1)[1])
    return rebased if os.path.exists(rebased) else None


def rebase_missing_paths_in_dict(
    d: dict, path_keys: set[str], logger: logging.Logger | None = None
) -> dict:
    """Recursively rewrite paths (matching ``path_keys``) that don't exist on this
    machine by rebasing them onto the current user's home directory (see
    ``_rebase_under_home``). Paths that already exist, or that can't be rebased, are
    left untouched so the eventual "file not found" error still reports a real path.
    """
    result = {}
    for key, value in d.items():
        if key in path_keys and isinstance(value, str) and value and not os.path.exists(value):
            rebased = _rebase_under_home(value)
            if rebased is not None:
                msg = f"  Path not found, rebased under $HOME: {value} -> {rebased}"
                (logger.warning if logger else print)(msg)
                result[key] = rebased
            else:
                result[key] = value
        elif isinstance(value, dict):
            result[key] = rebase_missing_paths_in_dict(value, path_keys, logger)
        elif isinstance(value, list):
            result[key] = [
                rebase_missing_paths_in_dict(item, path_keys, logger) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            result[key] = value
    return result


def load_config(cfg_path: Path, logger: logging.Logger | None = None) -> dict:
    """Load config and expand paths with ~ and $HOME."""
    with open(cfg_path) as f:
        cfg = json.load(f)

    # Expand paths in model config
    path_keys = {
        "genome", "annotation_parquet", "usage_parquet",
        "train_bed", "val_bed", "test_bed", "pretrained_weights",
    }
    cfg = expand_paths_in_dict(cfg, path_keys)
    # Rebase any path that's still missing (e.g. a checkpoint trained under a
    # different account) onto this machine's $HOME before callers try to use it.
    cfg = rebase_missing_paths_in_dict(cfg, path_keys, logger=logger)
    return cfg


def load_data_config(data_cfg_path: Path, eval_species: list[str]) -> list[dict]:
    """Load data config and extract species_specs for requested species.
    
    Args:
        data_cfg_path: Path to data config JSON file
        eval_species: List of species names to evaluate (e.g., ['mouse', 'rat'])
    
    Returns:
        List of species_spec dicts (organism_index will be added later by matching with model)
    """
    with open(data_cfg_path) as f:
        data_cfg = json.load(f)
    
    # Expand paths in data config
    path_keys = {
        "genome", "annotation_parquet", "usage_parquet",
        "train_bed", "val_bed", "test_bed"
    }
    data_cfg = expand_paths_in_dict(data_cfg, path_keys)
    
    # Support both {"species": {...}} and direct {species_name: {...}} formats
    species_dict = data_cfg.get("species", data_cfg)
    
    species_specs = []
    for species_name in eval_species:
        if species_name not in species_dict:
            sys.exit(
                f"Species '{species_name}' not found in data config. "
                f"Available: {list(species_dict.keys())}"
            )
        
        spec = species_dict[species_name].copy()
        spec["name"] = species_name
        
        # Validate required fields
        required = ["genome", "annotation_parquet"]
        missing = [f for f in required if f not in spec]
        if missing:
            sys.exit(
                f"Species '{species_name}' missing required fields: {missing}"
            )
        
        # NOTE: organism_index is NOT set here - it's model-specific and will be
        # determined by matching annotation paths with the model's species_specs
        
        species_specs.append(spec)
    
    return species_specs

# Map common species names to scientific names
# Used to match data config species (by common name) to model species (by annotation path)
SPECIES_NAME_MAP = {
    "human": "Homo_sapiens",
    "chimpanzee": "Pan_troglodytes",
    "bonobo": "Pan_paniscus",
    "gorilla": "Gorilla_gorilla",
    "orangutan": "Pongo_abelii",
    "mouse": "Mus_musculus",
    "rat": "Rattus_norvegicus",
    "rabbit": "Oryctolagus_cuniculus",
    "opossum": "Monodelphis_domestica",
    "macaque": "Macaca_mulatta",
    "chicken": "Gallus_gallus"
}


def extract_species_from_path(path: str | Path) -> str | None:
    """Extract species scientific name from annotation_parquet path.
    
    Args:
        path: Path containing species name (e.g., ".../Homo_sapiens/splice_sites.parquet")
    
    Returns:
        Species scientific name (e.g., "Homo_sapiens") or None if not found
    """
    parts = Path(path).parts
    # Look for directory names matching species pattern (Genus_species)
    for part in reversed(parts):
        if part in SPECIES_NAME_MAP.values():
            return part
        # Check if it looks like a scientific name (capitalized with underscore)
        if "_" in part and part[0].isupper() and not part.startswith("FOLD"):
            return part
    return None


def match_species_to_model(
    model_cfg: dict,
    data_spec: dict,
) -> tuple[int, dict] | None:
    """Match a data species to the model's species by scientific name.
    
    Args:
        model_cfg: Model config with species_specs
        data_spec: Data species spec with common name (e.g., "mouse", "rat")
    
    Returns:
        (organism_index, matched_model_spec) or None if no match found
    """
    # Map common name to scientific name
    data_common_name = data_spec.get("name", "")
    data_scientific = SPECIES_NAME_MAP.get(data_common_name)
    
    if not data_scientific:
        return None
    
    # Match against model species by extracting from annotation paths
    for model_spec in model_cfg.get("species_specs", []):
        model_scientific = extract_species_from_path(
            model_spec.get("annotation_parquet", "")
        )
        
        if model_scientific == data_scientific:
            return model_spec["organism_index"], model_spec
    
    return None


def _model_usage_meta_path(model_cfg: dict, model_spec: dict) -> Path:
    """The model species' usage metadata JSON (its condition labels, i.e. the usage
    head's output order). If the path baked into config.json is gone (e.g. a Slurm
    scratch copy), fall back to <--model-usage-dir>/<species dir>/<file name>."""
    p = Path(model_spec["usage_parquet"]).with_suffix(".json")
    fallback_dir = model_cfg.get("_eval_model_usage_dir")
    if not p.exists() and fallback_dir:
        alt = Path(fallback_dir) / p.parent.name / p.name
        if alt.exists():
            return alt
    return p


def _split_condition(name: str) -> tuple[str, int | None]:
    tissue, _, stage = name.rpartition("_")
    try:
        return tissue, int(stage)
    except ValueError:
        return name, None


def _pair_condition_names(
    model_labels: dict[str, int], data_labels: dict[str, int], mode: str
) -> list[tuple[str, str]]:
    """(data condition name, model condition name) pairs.

    exact:         identical names (default).
    tissue-latest: per tissue, the data's latest timepoint against the model's
                   latest timepoint of the same tissue -- for adult-only data (e.g.
                   Brawand, all labelled <Tissue>_14) scored with a developmental
                   (Cardoso-Moreira) head, whose stages differ by tissue and species.
    """
    if mode == "exact":
        return [(n, n) for n in sorted(set(model_labels) & set(data_labels))]

    def latest(labels: dict[str, int]) -> dict[str, str]:
        best: dict[str, tuple[int, str]] = {}
        for n in labels:
            tissue, stage = _split_condition(n)
            s = -1 if stage is None else stage
            if tissue not in best or s > best[tissue][0]:
                best[tissue] = (s, n)
        return {t: n for t, (_, n) in best.items()}

    m, d = latest(model_labels), latest(data_labels)
    return [(d[t], m[t]) for t in sorted(set(m) & set(d))]


def match_usage_conditions(
    model_cfg: dict,
    data_spec: dict,
    logger: logging.Logger | None = None,
) -> tuple[list[int] | None, dict[int, int] | None]:
    """Match trained usage conditions to data usage conditions (intersect).
    
    Args:
        model_cfg: Model config with trained conditions metadata
        data_spec: Data species spec with usage_parquet path and organism_index
        logger: Optional logger for info messages
    
    Returns:
        (data_condition_indices, model_to_data_mapping) or (None, None) if no usage
        - data_condition_indices: List of condition indices in data to evaluate
        - model_to_data_mapping: Dict mapping model output index to data condition index
    """
    if "usage_parquet" not in data_spec or not data_spec["usage_parquet"]:
        return None, None
    
    # Load data usage metadata
    data_usage_meta_path = Path(data_spec["usage_parquet"]).with_suffix(".json")
    if not data_usage_meta_path.exists():
        if logger:
            logger.warning(
                f"No usage metadata found at {data_usage_meta_path}; "
                f"cannot match conditions, will use all data conditions"
            )
        return None, None
    
    with open(data_usage_meta_path) as f:
        data_usage_meta = json.load(f)
    data_condition_labels = data_usage_meta.get("condition_labels", {})
    if not data_condition_labels:
        return None, None
    
    # Find model's species spec by organism_index (already matched in main())
    org_idx = data_spec["organism_index"]
    model_species = None
    for spec in model_cfg.get("species_specs", []):
        if spec["organism_index"] == org_idx:
            model_species = spec
            break
    
    if not model_species or "usage_parquet" not in model_species:
        # Model wasn't trained with usage for this organism
        return None, None
    
    model_usage_meta_path = _model_usage_meta_path(model_cfg, model_species)
    if not model_usage_meta_path.exists():
        if logger:
            logger.warning(
                f"No model usage metadata at {model_usage_meta_path}; "
                f"cannot match conditions"
            )
        return None, None

    with open(model_usage_meta_path) as f:
        model_usage_meta = json.load(f)
    model_condition_labels = model_usage_meta.get("condition_labels", {})

    # Pair data conditions with model conditions (--condition-match)
    mode = model_cfg.get("_eval_condition_match", "exact")
    pairs = _pair_condition_names(model_condition_labels, data_condition_labels, mode)

    if not pairs:
        if logger:
            logger.warning(
                f"No overlapping condition names between model and data; "
                f"skipping usage evaluation"
            )
        return None, None

    # Build mapping: model condition index -> data condition index
    model_to_data = {}
    data_condition_indices = []

    for data_name, model_name in pairs:
        model_idx = model_condition_labels[model_name]
        data_idx = data_condition_labels[data_name]
        model_to_data[model_idx] = data_idx
        data_condition_indices.append(data_idx)

    if logger:
        logger.info(
            f"Matched {len(pairs)} conditions between model and data "
            f"(model has {len(model_condition_labels)}, data has {len(data_condition_labels)}; "
            f"mode {mode}, metadata {model_usage_meta_path})"
        )
        if mode != "exact":
            logger.info("  " + ", ".join(f"{d} <- {m}" for d, m in pairs))
    
    return data_condition_indices, model_to_data


def match_cross_species_usage_conditions(
    model_cfg: dict,
    data_spec: dict,
    logger: logging.Logger | None = None,
) -> dict[int, dict[int, int]]:
    """Match usage conditions for cross-species evaluation.
    
    For each model species with usage data, find overlapping conditions with
    the evaluation data. This enables evaluating predictions from multiple
    species-specific usage heads against the target species' conditions.
    
    Args:
        model_cfg: Model config with trained conditions metadata
        data_spec: Data species spec with usage_parquet path
        logger: Optional logger for info messages
    
    Returns:
        Dict mapping organism_index → condition_mapping (data_idx → model_idx)
        Empty dict if no usage data or no matches found.
    """
    if "usage_parquet" not in data_spec or not data_spec["usage_parquet"]:
        return {}
    
    # Load data usage metadata
    data_usage_meta_path = Path(data_spec["usage_parquet"]).with_suffix(".json")
    if not data_usage_meta_path.exists():
        if logger:
            logger.warning(
                f"No usage metadata found at {data_usage_meta_path}; "
                f"skipping cross-species usage evaluation"
            )
        return {}
    
    with open(data_usage_meta_path) as f:
        data_usage_meta = json.load(f)
    data_condition_labels = data_usage_meta.get("condition_labels", {})
    if not data_condition_labels:
        return {}
    
    data_cond_names = set(data_condition_labels.keys())
    cross_species_mappings: dict[int, dict[int, int]] = {}
    
    # Try matching against each model species' usage conditions
    for model_spec in model_cfg.get("species_specs", []):
        if "usage_parquet" not in model_spec:
            continue
            
        org_idx = model_spec["organism_index"]
        model_usage_meta_path = _model_usage_meta_path(model_cfg, model_spec)

        if not model_usage_meta_path.exists():
            if logger:
                logger.warning(f"    No model usage metadata at {model_usage_meta_path}")
            continue

        with open(model_usage_meta_path) as f:
            model_usage_meta = json.load(f)
        model_condition_labels = model_usage_meta.get("condition_labels", {})

        if not model_condition_labels:
            continue

        # Pair data conditions with model conditions (--condition-match)
        pairs = _pair_condition_names(
            model_condition_labels, data_condition_labels,
            model_cfg.get("_eval_condition_match", "exact"),
        )
        common_cond_names = [d for d, _ in pairs]

        if not pairs:
            continue

        # Build mapping: data_idx -> model_idx
        condition_mapping = {}
        for data_name, model_name in pairs:
            data_idx = data_condition_labels[data_name]
            model_idx = model_condition_labels[model_name]
            condition_mapping[data_idx] = model_idx
        
        cross_species_mappings[org_idx] = condition_mapping
        
        if logger:
            model_species = extract_species_from_path(model_spec.get("annotation_parquet", ""))
            common_name = next((k for k, v in SPECIES_NAME_MAP.items() if v == model_species), model_species)
            logger.info(
                f"    Matched {len(common_cond_names)} conditions with {common_name} usage head "
                f"(organism_index {org_idx})"
            )
    
    return cross_species_mappings
    


# ---------------------------------------------------------------------------
# Model reconstruction
# ---------------------------------------------------------------------------

def build_model(cfg: dict, ckpt: dict, device: torch.device, logger: logging.Logger | None = None) -> nn.Module:
    """Reconstruct the AlphaGenome model with LoRA and splice heads from a checkpoint.

    Mirrors the model construction logic in finetune_splice.py:create_model().
    """
    from alphagenome_pytorch import AlphaGenome
    from alphagenome_pytorch.config import DtypePolicy
    from alphagenome_pytorch.extensions.finetuning.heads import (
        create_splice_classification_finetuning_head,
        create_splice_usage_finetuning_head,
    )
    from alphagenome_pytorch.extensions.finetuning.transfer import (
        load_trunk,
        remove_all_heads,
        prepare_for_transfer,
        TransferConfig,
    )

    species_specs = cfg["species_specs"]
    num_organisms = max(s["organism_index"] for s in species_specs) + 1

    dtype_str = cfg.get("dtype", "bfloat16")
    dtype_policy = (
        DtypePolicy.full_float32() if dtype_str == "float32"
        else DtypePolicy.mixed_precision()
    )

    msg = f"Building model (mode={cfg['mode']}, dtype={dtype_str}, num_organisms={num_organisms})..."
    if logger:
        logger.info(msg)
    else:
        print(msg)

    model = AlphaGenome(num_organisms=num_organisms, dtype_policy=dtype_policy)

    # Load pretrained trunk weights (base model, no heads).
    # The stored path may be from a different machine/user; resolve with $HOME expansion
    # and fall back to the local checkpoints/ directory if the stored path doesn't exist.
    _pretrained = Path(os.path.expandvars(os.path.expanduser(cfg["pretrained_weights"])))
    if not _pretrained.exists():
        _fallback = Path(__file__).parent.parent / "checkpoints" / _pretrained.name
        if _fallback.exists():
            msg = (
                f"  Pretrained weights not found at {_pretrained}; "
                f"using local fallback {_fallback}"
            )
            (logger.warning if logger else print)(msg)
            _pretrained = _fallback
        else:
            raise FileNotFoundError(
                f"Pretrained weights not found: {_pretrained}\n"
                f"Also checked local fallback: {_fallback}\n"
                f"Set 'pretrained_weights' in your config or place the file in checkpoints/."
            )
    model = load_trunk(model, str(_pretrained), exclude_heads=True)

    # Remove all heads so we can attach fresh fine-tuned ones
    model = remove_all_heads(model)

    # Apply LoRA adapters (must happen *before* loading model_state_dict
    # so the parameter names match)
    if cfg["mode"] == "lora" and cfg.get("lora_rank", 0) > 0:
        lora_targets = [t.strip() for t in cfg["lora_targets"].split(",")]
        msg = f"  Applying LoRA: rank={cfg['lora_rank']}, alpha={cfg['lora_alpha']}, targets={lora_targets}"
        if logger:
            logger.info(msg)
        else:
            print(msg)
        lora_cfg = TransferConfig(
            mode="lora",
            lora_targets=lora_targets,
            lora_rank=cfg["lora_rank"],
            lora_alpha=cfg["lora_alpha"],
        )
        model = prepare_for_transfer(model, lora_cfg)

    # Attach the fine-tuned classification head
    cls_head = create_splice_classification_finetuning_head(num_organisms=num_organisms)
    model.splice_sites_classification_head = cls_head
    
    # Attach usage heads (per-organism, stored as ModuleDict in model.splice_sites_usage_head)
    species_n_conditions: dict[int, int] = {
        int(k): v for k, v in cfg.get("species_n_conditions", {}).items()
    }
    usage_heads_modules = {}
    for org_idx, n_cond in species_n_conditions.items():
        if n_cond > 0:
            head = create_splice_usage_finetuning_head(
                n_conditions=n_cond,
                num_organisms=num_organisms,
                stranded=bool(cfg.get("usage_head_stranded", False)),
            )
            usage_heads_modules[str(org_idx)] = head
    
    if usage_heads_modules:
        model.splice_sites_usage_head = nn.ModuleDict(usage_heads_modules)
    else:
        model.splice_sites_usage_head = None

    # Load fine-tuned weights (LoRA adapters + heads)
    # Strip _orig_mod. prefix that torch.compile adds to state-dict keys.
    raw_sd = ckpt["model_state_dict"]
    sd = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v for k, v in raw_sd.items()}
    model.load_state_dict(sd, strict=False)
    
    # Load usage head weights from separate storage
    usage_heads_state_dicts: dict[str, dict] = ckpt.get("usage_heads_state_dicts", {})
    if model.splice_sites_usage_head is not None and usage_heads_state_dicts:
        for org_key, raw_usd in usage_heads_state_dicts.items():
            if org_key in model.splice_sites_usage_head:
                usd = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v for k, v in raw_usd.items()}
                model.splice_sites_usage_head[org_key].load_state_dict(usd)
    
    msg = f"  Loaded model_state_dict (epoch {ckpt.get('epoch', '?')})"
    if logger:
        logger.info(msg)
    else:
        print(msg)

    model.to(device).eval()
    return model


def build_usage_heads(
    cfg: dict,
    ckpt: dict,
    device: torch.device,
    logger: logging.Logger | None = None,
) -> dict[int, nn.Module]:
    """Extract usage heads from model.splice_sites_usage_head.
    
    **DEPRECATED**: This function is kept for backward compatibility with notebooks
    that expect a separate dict. Usage heads are now built in build_model() and
    stored in model.splice_sites_usage_head. New code should extract heads directly
    from the model instead of calling this function.
    
    For backward compatibility with notebooks that expect a separate dict.
    The actual heads are now stored in model.splice_sites_usage_head as a ModuleDict.
    """
    # This function is now deprecated - usage heads are built in build_model()
    # But we keep it for backward compatibility with existing notebooks
    
    # Build a minimal model just to extract usage heads
    # (This is inefficient but maintains API compatibility)
    temp_model = build_model(cfg, ckpt, device, logger=logger)
    
    usage_heads: dict[int, nn.Module] = {}
    if temp_model.splice_sites_usage_head is not None:
        for org_key, head in temp_model.splice_sites_usage_head.items():
            usage_heads[int(org_key)] = head
    
    return usage_heads


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Pre-trained AlphaGenome (--pretrained-ag1)
# ---------------------------------------------------------------------------

def ag1_model_config(data_cfg_path: Path, tracks_tsv: Path, out_dir: Path) -> dict:
    """A model config for the pre-trained AlphaGenome, shaped like a fine-tuned one so
    the rest of main() runs unchanged: every data species is "trained" with
    organism_index 0 (human), and one usage head (index 0) whose conditions are the
    tissues of tracks_tsv (labels <tissue>_0, in an ag1_usage_conditions.json written
    to out_dir)."""
    import pandas as pd

    tracks = pd.read_csv(tracks_tsv, sep="\t")
    missing = {"tissue", "plus_index", "minus_index"} - set(tracks.columns)
    if missing:
        sys.exit(f"{tracks_tsv}: missing columns {sorted(missing)}")
    ag1_tracks = [(str(r.tissue), int(r.plus_index), int(r.minus_index)) for r in tracks.itertuples()]
    meta = out_dir / "ag1_usage_conditions.json"
    with open(meta, "w") as f:
        json.dump({"condition_labels": {f"{t}_0": i for i, (t, _, _) in enumerate(ag1_tracks)},
                   "ag1_tracks": [{"tissue": t, "plus_index": p, "minus_index": m}
                                  for t, p, m in ag1_tracks]}, f, indent=2)
    with open(data_cfg_path) as f:
        raw = json.load(f)
    names = list(raw.get("species", raw).keys())
    specs = [{"name": s["name"], "organism_index": 0,
              "annotation_parquet": s["annotation_parquet"],
              "usage_parquet": str(meta.with_suffix(".parquet"))}  # only its .json is read
             for s in load_data_config(data_cfg_path, names)]
    return {"mode": "pretrained", "sequence_length": 131_072, "species_specs": specs,
            "species_n_conditions": {"0": len(ag1_tracks)}, "_ag1_tracks": ag1_tracks}


class AG1TissueUsageHead(nn.Module):
    """Pre-trained AlphaGenome's SPLICE_SITE_USAGE head reduced to one output per
    tissue: at each position, the tissue's + or - strand track, whichever strand
    AlphaGenome's SPLICE_SITES head gives the higher donor/acceptor probability
    (as 04.4_predict_sites_alphagenome.py --all-usage-tracks). Same call signature
    and output key as the fine-tuned usage heads."""

    def __init__(self, usage_head: nn.Module, cls_head: nn.Module, tracks: list[tuple[str, int, int]]):
        super().__init__()
        self.usage_head = usage_head
        self.cls_head = cls_head
        self.register_buffer("plus_idx", torch.tensor([p for _, p, _ in tracks]), persistent=False)
        self.register_buffer("minus_idx", torch.tensor([m for _, _, m in tracks]), persistent=False)

    def forward(self, embeddings_1bp, organism_index, channels_last=False):
        human = torch.zeros_like(organism_index)
        pred = self.usage_head(embeddings_1bp, human, channels_last=False)["predictions"]  # (B, T, S)
        probs = self.cls_head(embeddings_1bp, human, channels_last=False)["probs"]        # (B, 5, S)
        is_plus = probs[:, [0, 1]].amax(1) >= probs[:, [2, 3]].amax(1)                   # (B, S)
        out = torch.where(is_plus[:, None], pred[:, self.plus_idx], pred[:, self.minus_idx])
        return {"predictions": out.transpose(1, 2) if channels_last else out}


def build_ag1_model(weights: Path, tracks, device, logger) -> tuple[nn.Module, dict[int, nn.Module]]:
    from alphagenome_pytorch import AlphaGenome
    from alphagenome_pytorch.config import DtypePolicy

    logger.info(f"Loading pre-trained AlphaGenome (all heads) from {weights} ...")
    model = AlphaGenome.from_pretrained(str(weights), dtype_policy=DtypePolicy.mixed_precision(),
                                        device=device)
    model.eval()
    head = AG1TissueUsageHead(model.splice_sites_usage_head, model.splice_sites_classification_head,
                              tracks).to(device).eval()
    return model, {0: head}


def collect_predictions(
    model: nn.Module,
    usage_heads: dict[int, nn.Module],
    loader,
    device: torch.device,
    usage_head_configs: dict[int, dict[int, int] | None] | None = None,
    collect_positions: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[int, dict], np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Run classification and usage inference for one organism in a single pass.

    Each batch goes through the trunk exactly once: the classification head output and
    the 1bp embeddings come from the same ``model.predict`` call, and every requested
    usage head is then applied to those embeddings. The trunk only depends on the
    batch's (data) organism index, so this is equivalent to separate passes per head.

    Args:
        usage_head_configs: Dict mapping usage-head organism index -> condition mapping
                          (data condition index -> model condition index, or None for a
                          1:1 correspondence). Usage predictions are accumulated separately
                          for each listed head. None/empty skips usage entirely.
        collect_positions: When True, also return the genomic (chrom_idx, position) coordinate
                          of every returned classification row, computed from each window's
                          ``window_start``/``chrom_idx`` (so callers can build a tidy per-position
                          dataframe without re-reading a BED file).

    Returns
    -------
    cls_probs               : (N_masked_positions, 5)  float32 - only positions where loss_mask=True
    cls_labels              : (N_masked_positions,)    int64 - only positions where loss_mask=True
    usage_by_head           : dict  usage_head_org_idx -> usage_per_cond, where usage_per_cond is
                               condition_idx -> {'pred', 'true', 'chrom_idx', 'genomic_pos'} lists.
                               Has an (possibly empty) entry for every key of usage_head_configs.
    loss_mask_full          : (N_all_positions,) bool - full loss_mask before filtering, or None
    genomic_pos_full        : (N_masked_positions,) int64 - absolute genomic position per row,
                               or None unless collect_positions=True
    chrom_idx_full          : (N_masked_positions,) int32 - chromosome index per row (index into
                               the dataset's ``chrom_names``), or None unless collect_positions=True

    Note:
        If loss_mask is present in batches, only predictions for masked positions
        (gene body regions) are returned. If loss_mask is absent, all positions are returned.
        The loss_mask_full return value is the concatenated mask before filtering is applied.
        Masking (and the gather of usage predictions at site positions) happens per batch on
        the GPU, so only the rows that are kept are copied to host memory.
    """
    all_cls_probs: list[np.ndarray] = []
    all_cls_labels: list[np.ndarray] = []
    all_loss_masks: list[np.ndarray] = []
    all_genomic_pos: list[np.ndarray] = []
    all_chrom_idx_pos: list[np.ndarray] = []

    usage_head_configs = usage_head_configs or {}
    usage_by_head: dict[int, dict] = {idx: {} for idx in usage_head_configs}
    # Only heads that actually exist on the model produce predictions; a configured head
    # without a module yields an empty usage_per_cond (as before).
    active_heads = {
        idx: (usage_heads[idx], cond_map)
        for idx, cond_map in usage_head_configs.items()
        if usage_heads.get(idx) is not None
    }

    # Mirror model.predict()'s mixed-precision handling for the classification head.
    device_type = "cuda" if torch.device(device).type == "cuda" else "cpu"
    compute_dtype = model.dtype_policy.compute_dtype
    use_amp = compute_dtype != torch.float32

    for batch in tqdm(loader, desc="  Inference", unit="batch"):
        seq = batch["sequence"].to(device)
        org_idx_t = batch["organism_index"].to(device)
        has_mask = "loss_mask" in batch

        with torch.no_grad():
            # Trunk only, NCL embeddings (B, C, S): the layout every splice head consumes,
            # so no transpose copies. Heads are applied below on these embeddings.
            emb_1bp = model.predict(
                seq, org_idx_t,
                resolutions=(1,),
                channels_last=False,
                embeddings_only=True,
            )["embeddings_1bp"]  # (B, C, S) float32

            # Classification head with the same autocast/output casting model.predict()
            # applies, and softmax over the last dim (channels_last=True), so the probs
            # are bit-identical to model.predict(seq, org_idx_t, resolutions=(1,)).
            with torch.autocast(device_type=device_type, dtype=compute_dtype, enabled=use_amp):
                cls_out = model.splice_sites_classification_head(
                    emb_1bp, org_idx_t, channels_last=True
                )
            cls_probs_t = model._upcast_outputs(model._cast_outputs(cls_out["probs"]))  # (B, S, 5)
            if has_mask:
                mask_t = batch["loss_mask"].to(device, non_blocking=True)
                cls_kept = cls_probs_t[mask_t]  # (n_kept, 5), row-major (window, position) order
            else:
                cls_kept = cls_probs_t.reshape(-1, 5)
            all_cls_probs.append(cls_kept.cpu().numpy())

            if active_heads and "usage_positions" in batch:
                # Usage heads run outside autocast on the float32 embeddings (as before).
                B = emb_1bp.shape[0]
                positions = batch["usage_positions"]  # (B, max_sites), -1 padded
                gather_idx = positions.clamp(min=0).to(device)[:, None, :]  # (B, 1, max_sites)

                for usage_org_idx, (usage_head, cond_map) in active_heads.items():
                    # Pass the usage head's organism index, not the data's organism index
                    head_org_t = torch.full((B,), usage_org_idx, dtype=torch.long, device=device)
                    preds_ncl = usage_head(
                        emb_1bp, head_org_t, channels_last=False
                    )["predictions"].float()  # (B, T_model, S)
                    preds_at_sites = torch.gather(
                        preds_ncl, 2, gather_idx.expand(-1, preds_ncl.shape[1], -1)
                    ).transpose(1, 2)  # (B, max_sites, T_model)

                    _accumulate_usage(
                        preds_at_sites.cpu().numpy(),
                        positions.numpy(),
                        batch["usage_values"].numpy(),
                        batch["usage_mask"].numpy(),
                        usage_by_head[usage_org_idx],
                        condition_mapping=cond_map,
                        window_starts=batch["window_start"].numpy() if "window_start" in batch else None,
                        chrom_idxs=batch["chrom_idx"].numpy() if "chrom_idx" in batch else None,
                        coverage=batch["usage_coverage"].numpy() if "usage_coverage" in batch else None,
                    )

        labels_b = batch["classification_labels"].numpy()  # (B, S)
        if has_mask:
            mask_b = batch["loss_mask"].numpy()
            all_loss_masks.append(mask_b.reshape(-1))
            all_cls_labels.append(labels_b[mask_b])
        else:
            mask_b = None
            all_cls_labels.append(labels_b.reshape(-1))

        if collect_positions:
            win_starts_b = batch["window_start"].numpy().astype(np.int64)  # (B,)
            chrom_idx_b = batch["chrom_idx"].numpy().astype(np.int32)      # (B,)
            if mask_b is not None:
                b_idx, s_idx = np.nonzero(mask_b)  # row-major, same order as boolean indexing
            else:
                b_idx, s_idx = np.divmod(np.arange(labels_b.size, dtype=np.int64), labels_b.shape[1])
            all_genomic_pos.append(win_starts_b[b_idx] + s_idx.astype(np.int64))
            all_chrom_idx_pos.append(chrom_idx_b[b_idx])

    cls_probs = np.concatenate(all_cls_probs, axis=0)
    cls_labels = np.concatenate(all_cls_labels, axis=0)

    loss_mask_full = np.concatenate(all_loss_masks, axis=0) if all_loss_masks else None
    genomic_pos_full = None
    chrom_idx_full = None
    if collect_positions and all_genomic_pos and loss_mask_full is not None:
        genomic_pos_full = np.concatenate(all_genomic_pos, axis=0)
        chrom_idx_full = np.concatenate(all_chrom_idx_pos, axis=0)

    return (
        cls_probs,
        cls_labels,
        usage_by_head,
        loss_mask_full,
        genomic_pos_full,
        chrom_idx_full,
    )


def _accumulate_usage(
    site_preds: np.ndarray,     # (B, max_sites, T_model) predictions gathered at each site slot
    positions: np.ndarray,      # (B, max_sites)  -1 padded
    values: np.ndarray,         # (B, max_sites, n_data_cond, max_replicates)
    mask: np.ndarray,           # (B, max_sites, n_data_cond, max_replicates) bool
    acc: dict,
    condition_mapping: dict[int, int] | None = None,
    window_starts: np.ndarray | None = None,  # (B,) int64 genomic start of each window
    chrom_idxs: np.ndarray | None = None,     # (B,) int32 chromosome index per window
    coverage: np.ndarray | None = None,       # (B, max_sites, n_data_cond, max_replicates)
) -> None:
    """Accumulate usage predictions and ground truth.

    ``values``/``mask``/``coverage`` carry one entry per real biological
    replicate (see ``SpliceSiteUsageIndex.query``); they're pooled here into a
    single coverage-weighted representative true-usage value per (site,
    condition) before comparison against the model's single per-condition
    prediction.

    Vectorised over the batch. Entries are appended in window-major, then site order
    for each condition, and new conditions are added to ``acc`` in the order they are
    first observed (window, then condition index) -- the same layout a per-window loop
    produces.

    Args:
        site_preds: Model predictions at each site slot (B, max_sites, T_model); entries for
                    padded slots (positions == -1) are ignored.
        condition_mapping: Optional mapping from data condition index -> model condition index
                          for cross-species evaluation. Only accumulates mapped conditions.
        window_starts: Optional genomic start coordinate for each window in the batch.
        chrom_idxs: Optional chromosome integer index for each window in the batch.
    """
    B, max_sites = positions.shape

    # Pool the replicate axis into one coverage-weighted value per (B, max_sites,
    # n_data_cond), and a "any real replicate observed" mask of the same shape.
    rep_w = (coverage if coverage is not None else mask.astype(np.float64)) * mask
    denom = rep_w.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        values_pooled = np.where(denom > 0, (values * rep_w).sum(-1) / np.where(denom > 0, denom, 1), 0.0)

    valid = positions != -1                                    # (B, max_sites)
    obs_all = mask.any(-1) & valid[:, :, None]                 # (B, max_sites, n_data_cond)
    win_has_cond = obs_all.any(1)                              # (B, n_data_cond)
    present = np.flatnonzero(win_has_cond.any(0))
    if present.size == 0:
        return
    # Order conditions by the first window that observes them (ties by index), so that
    # dict insertion order of new keys matches a window-by-window accumulation.
    first_win = win_has_cond[:, present].argmax(0)
    present = present[np.lexsort((present, first_win))]

    win_start = (np.asarray(window_starts, dtype=np.int64) if window_starts is not None
                 else np.zeros(B, dtype=np.int64))
    chrom = (np.asarray(chrom_idxs, dtype=np.int64) if chrom_idxs is not None
             else np.full(B, -1, dtype=np.int64))
    genomic_positions = positions.astype(np.int64) + win_start[:, None]  # (B, max_sites)
    chrom_per_site = np.broadcast_to(chrom[:, None], (B, max_sites))

    for data_c in present:
        data_c = int(data_c)
        # Map data condition index to model condition index if needed
        if condition_mapping is not None:
            if data_c not in condition_mapping:
                # This data condition wasn't in model training, skip
                continue
            model_c = condition_mapping[data_c]
        else:
            # No mapping, assume 1:1 correspondence
            model_c = data_c

        obs = obs_all[:, :, data_c]  # (B, max_sites)
        # Extract predictions from model output index, store under data index
        entry = acc.setdefault(data_c, {"pred": [], "true": [], "chrom_idx": [], "genomic_pos": []})
        entry["pred"].extend(site_preds[:, :, model_c][obs].tolist())
        entry["true"].extend(values_pooled[:, :, data_c][obs].tolist())
        entry["chrom_idx"].extend(chrom_per_site[obs].tolist())
        entry["genomic_pos"].extend(genomic_positions[obs].tolist())


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_classification_metrics(probs: np.ndarray, labels: np.ndarray) -> dict:
    try:
        from sklearn.metrics import average_precision_score
    except ImportError:
        sys.exit("scikit-learn is required. Install: pip install scikit-learn")

    y_binary = (labels != BACKGROUND_CLASS).astype(np.int32)
    s_binary = 1.0 - probs[:, BACKGROUND_CLASS]
    binary_auprc = float(average_precision_score(y_binary, s_binary))
    pos_rate = float(y_binary.mean())

    per_class_auprc: dict[str, float] = {}
    per_class_n: dict[str, int] = {}
    for c, name in enumerate(SPLICE_CLASS_NAMES):
        y_c = (labels == c).astype(np.int32)
        n_pos = int(y_c.sum())
        if n_pos == 0:
            continue
        ap = float(average_precision_score(y_c, probs[:, c]))
        per_class_auprc[name] = ap
        per_class_n[name] = n_pos

    mean_per_class = (
        float(np.mean(list(per_class_auprc.values()))) if per_class_auprc else float("nan")
    )

    return {
        "binary_auprc": binary_auprc,
        "positive_rate": pos_rate,
        "per_class_auprc": per_class_auprc,
        "per_class_n_positives": per_class_n,
        "mean_splice_class_auprc": mean_per_class,
        "n_positions": int(len(labels)),
    }


def compute_usage_metrics(usage_per_cond: dict) -> dict:
    try:
        from scipy.stats import pearsonr
    except ImportError:
        sys.exit("scipy is required. Install: pip install scipy")

    n_obs_total = sum(len(data["pred"]) for data in usage_per_cond.values())

    all_pred: list[np.ndarray] = []
    all_true: list[np.ndarray] = []
    rs: list[float] = []
    for data in usage_per_cond.values():
        pred = np.array(data["pred"], dtype=np.float32)
        true = np.array(data["true"], dtype=np.float32)
        all_pred.append(pred)
        all_true.append(true)
        if len(pred) < 2 or pred.std() < 1e-8 or true.std() < 1e-8:
            continue
        r, _ = pearsonr(pred, true)
        rs.append(float(r))

    # Pooled (global) Pearson r across all observations
    pooled_r = float("nan")
    if all_pred:
        pool_pred = np.concatenate(all_pred)
        pool_true = np.concatenate(all_true)
        if len(pool_pred) >= 2 and pool_pred.std() > 1e-8 and pool_true.std() > 1e-8:
            pooled_r, _ = pearsonr(pool_pred, pool_true)
            pooled_r = float(pooled_r)

    if not rs:
        return {
            "usage_pearson_r": pooled_r,
            "usage_mean_pearson_r": float("nan"),
            "usage_median_pearson_r": float("nan"),
            "usage_n_conditions_evaluated": 0,
            "usage_n_conditions_total": len(usage_per_cond),
            "usage_n_observations": n_obs_total,
        }

    return {
        "usage_pearson_r": pooled_r,
        "usage_mean_pearson_r": float(np.mean(rs)),
        "usage_median_pearson_r": float(np.median(rs)),
        "usage_n_conditions_evaluated": len(rs),
        "usage_n_conditions_total": len(usage_per_cond),
        "usage_n_observations": n_obs_total,
    }


def _pearson_from_sufficient_stats(
    n: np.ndarray,
    sum_x: np.ndarray,
    sum_y: np.ndarray,
    sum_x2: np.ndarray,
    sum_y2: np.ndarray,
    sum_xy: np.ndarray,
) -> np.ndarray:
    """Compute Pearson r from sufficient statistics (vectorized, exact)."""
    n = n.astype(np.float64, copy=False)
    mean_x = sum_x / np.maximum(n, 1.0)
    mean_y = sum_y / np.maximum(n, 1.0)
    var_x = sum_x2 - n * (mean_x * mean_x)
    var_y = sum_y2 - n * (mean_y * mean_y)
    cov_xy = sum_xy - n * (mean_x * mean_y)
    denom = np.sqrt(np.maximum(var_x, 0.0) * np.maximum(var_y, 0.0))

    r = np.full_like(denom, np.nan, dtype=np.float64)
    valid = (n >= 2.0) & (denom > 1e-12)
    r[valid] = cov_xy[valid] / denom[valid]
    return r


def compute_usage_metrics_from_stats(usage_stats: dict | None) -> dict:
    """Compute usage metrics from cached sufficient statistics."""
    if not usage_stats or len(usage_stats.get("n", [])) == 0:
        return {
            "usage_pearson_r": float("nan"),
            "usage_mean_pearson_r": float("nan"),
            "usage_median_pearson_r": float("nan"),
            "usage_n_conditions_evaluated": 0,
            "usage_n_conditions_total": int(len(usage_stats.get("cond_ids", []))) if usage_stats else 0,
            "usage_n_observations": 0,
        }

    n = np.asarray(usage_stats["n"], dtype=np.float64)
    sum_pred = np.asarray(usage_stats["sum_pred"], dtype=np.float64)
    sum_true = np.asarray(usage_stats["sum_true"], dtype=np.float64)
    sum_pred2 = np.asarray(usage_stats["sum_pred2"], dtype=np.float64)
    sum_true2 = np.asarray(usage_stats["sum_true2"], dtype=np.float64)
    sum_prod = np.asarray(usage_stats["sum_prod"], dtype=np.float64)

    rs = _pearson_from_sufficient_stats(n, sum_pred, sum_true, sum_pred2, sum_true2, sum_prod)
    valid_rs = rs[np.isfinite(rs)]

    # Pooled (global) Pearson r: sum sufficient statistics across all conditions
    pooled_r_arr = _pearson_from_sufficient_stats(
        np.array([n.sum()]),
        np.array([sum_pred.sum()]),
        np.array([sum_true.sum()]),
        np.array([sum_pred2.sum()]),
        np.array([sum_true2.sum()]),
        np.array([sum_prod.sum()]),
    )
    pooled_r = float(pooled_r_arr[0]) if np.isfinite(pooled_r_arr[0]) else float("nan")

    if valid_rs.size == 0:
        return {
            "usage_pearson_r": pooled_r,
            "usage_mean_pearson_r": float("nan"),
            "usage_median_pearson_r": float("nan"),
            "usage_n_conditions_evaluated": 0,
            "usage_n_conditions_total": int(n.size),
            "usage_n_observations": int(n.sum()),
        }

    return {
        "usage_pearson_r": pooled_r,
        "usage_mean_pearson_r": float(np.mean(valid_rs)),
        "usage_median_pearson_r": float(np.median(valid_rs)),
        "usage_n_conditions_evaluated": int(valid_rs.size),
        "usage_n_conditions_total": int(n.size),
        "usage_n_observations": int(n.sum()),
    }


def _nanmedian_torch_style(windows: np.ndarray) -> np.ndarray:
    """``nanmedian`` matching torch's convention (used by the training loss), not
    numpy's: for an *even* count of valid values, torch's ``nanmedian`` returns the
    LOWER of the two middle values, while numpy's averages them. This isn't
    cosmetic -- it can flip which side of the exc_floor threshold a borderline
    trajectory falls on, so eligibility genuinely wouldn't match training without it.

    ``windows``: ``(..., win)``, NaN for out-of-mask/out-of-bounds positions.
    """
    sorted_w = np.sort(windows, axis=-1)  # NaNs sort to the end (ascending)
    n_valid = np.sum(~np.isnan(windows), axis=-1)
    idx = np.clip((n_valid - 1) // 2, 0, windows.shape[-1] - 1)
    return np.take_along_axis(sorted_w, idx[..., None], axis=-1).squeeze(-1)


def _masked_median_filter_np(x: np.ndarray, mask: np.ndarray, win: int = 5) -> np.ndarray:
    """Numpy port of splice_losses._masked_median_filter for a 2D ``(N, T)`` batch
    (N sites, T timepoints). See that function's docstring for the rationale
    (median, not mean, so an isolated noisy point is outvoted, not diluted).

    ``win`` is capped at ``T`` (kept odd), matching training.
    """
    N, T = x.shape
    win = max(1, min(win, T if T % 2 == 1 else T - 1))
    half = win // 2
    x_nan = np.where(mask, x, np.nan)
    x_pad = np.pad(x_nan, ((0, 0), (half, half)), mode="constant", constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(x_pad, win, axis=1)  # (N, T, win)
    n_valid = np.sum(~np.isnan(windows), axis=-1)
    filt = _nanmedian_torch_style(windows)
    return np.where(n_valid > 0, filt, 0.0)


def _trajectory_excursion_np(dt: np.ndarray, mask: np.ndarray, win: int = 3) -> np.ndarray:
    """Numpy port of splice_losses._trajectory_excursion: max deviation from baseline
    of the median-filtered, self-recentered trajectory. ``dt``, ``mask``: ``(N, T)``
    centered-target arrays -> ``(N,)`` excursion per site.
    """
    dt_filt = _masked_median_filter_np(dt, mask, win=win)
    denom = np.clip(mask.sum(axis=1), 1, None).astype(np.float64)
    mu_filt = (dt_filt * mask).sum(axis=1) / denom
    dt_filt_c = dt_filt - mu_filt[:, None]
    big = np.finfo(np.float64).max / 4
    exc_max = np.where(mask, dt_filt_c, -big).max(axis=1)
    exc_min = np.where(mask, dt_filt_c, big).min(axis=1)
    return np.maximum(exc_max, -exc_min)


def _site_keys_for(entry: dict) -> list:
    """Per-observation site identity for grouping conditions into trajectories.

    Freshly accumulated predictions (``_accumulate_usage``) carry parallel
    ``chrom_idx``/``genomic_pos`` int lists; predictions reloaded from a saved
    usage NPZ (``load_predictions``) carry a ``site_key`` list of ``"chrom:pos"``
    strings instead (see ``chr_pos`` in ``save_predictions``). Either is a fine
    grouping key within a single evaluation run -- they're never compared across
    sources.
    """
    if "site_key" in entry:
        return list(entry["site_key"])
    return list(zip(entry["chrom_idx"], entry["genomic_pos"]))


def _amplitude_r2(true_amp: np.ndarray, pred_amp: np.ndarray) -> float:
    """Unrefit coefficient of determination between true and predicted excursion
    magnitudes: ``1 - sum((pred-true)^2) / sum((true-mean(true))^2)``.

    Deliberately *not* Pearson r: r is scale/shift-invariant, so a model that
    uniformly compresses every amplitude (e.g. predicts exactly half the true
    excursion everywhere) scores a perfect r=1.0 while being systematically
    wrong on magnitude. R^2 penalizes that directly (goes negative -- worse
    than always predicting the mean -- for a uniform 2x compression).
    """
    if true_amp.size < 2:
        return float("nan")
    ss_tot = np.sum((true_amp - true_amp.mean()) ** 2)
    if ss_tot < 1e-12:
        return float("nan")
    ss_res = np.sum((pred_amp - true_amp) ** 2)
    return float(1.0 - ss_res / ss_tot)


def compute_trajectory_correlation(
    usage_per_cond: dict,
    idx_to_label: dict[int, str],
    min_tp: int = 3,
    exc_floor: float = 0.08,
    median_win: int = 3,
) -> dict:
    """Per-(site, tissue) Pearson r, filtered the same way as the training-time
    trajectory loss (``splice_losses._per_tissue_pearson_loss``): a (site, tissue)
    trajectory is scored only if it has >= ``min_tp`` observed timepoints AND its
    median-filtered excursion from its own baseline exceeds ``exc_floor`` -- i.e.
    it's genuinely dynamic, not flat, noisy, or a single-point outlier.

    Unlike the training loss (which regularizes the correlation's denominator with
    ``var_floor`` for gradient stability), this reports the standard Pearson r via
    ``scipy.stats.pearsonr``, matching this script's other usage-correlation metrics.

    Tissue grouping and timepoint ordering exactly mirror
    ``SpliceSiteUsageIndex.tissue_cond_groups``: tissue = condition name split on
    the *first* underscore, timepoint = the integer after the *last* underscore.

    Returns ``{"overall": {...}, "per_tissue": {tissue: {...}, ...}}``, each with
    ``n_sites_total`` (had >= min_tp observations), ``n_sites_eligible`` (also
    cleared the excursion gate), ``n_sites_valid_r`` (had nonzero pred/true
    variance, so r is defined), ``mean_pearson_r``, ``median_pearson_r``.
    """
    from scipy.stats import pearsonr

    tissue_to_idx: dict[str, list[int]] = {}
    for cond_idx, name in idx_to_label.items():
        tissue = name.split("_")[0]
        tissue_to_idx.setdefault(tissue, []).append(cond_idx)

    def _timepoint(cond_idx: int) -> int:
        name = idx_to_label.get(cond_idx, "")
        try:
            return int(name.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            return cond_idx

    per_tissue: dict[str, dict] = {}
    all_rs: list[float] = []

    for tissue in sorted(tissue_to_idx):
        cond_idxs = sorted(
            (c for c in tissue_to_idx[tissue] if c in usage_per_cond),
            key=_timepoint,
        )
        if len(cond_idxs) < min_tp:
            continue

        # Pivot the per-condition flat lists into per-site rows: site_key ->
        # {condition position in this tissue's ordering -> (pred, true)}.
        site_data: dict = {}
        for j, c in enumerate(cond_idxs):
            entry = usage_per_cond[c]
            keys = _site_keys_for(entry)
            for k, p, t in zip(keys, entry["pred"], entry["true"]):
                site_data.setdefault(k, {})[j] = (float(p), float(t))

        if not site_data:
            continue

        site_keys = list(site_data.keys())
        N, T = len(site_keys), len(cond_idxs)
        pred_mat = np.zeros((N, T), dtype=np.float64)
        true_mat = np.zeros((N, T), dtype=np.float64)
        mask_mat = np.zeros((N, T), dtype=bool)
        for i, k in enumerate(site_keys):
            for j, (p, t) in site_data[k].items():
                pred_mat[i, j] = p
                true_mat[i, j] = t
                mask_mat[i, j] = True

        n_obs = mask_mat.sum(axis=1)
        denom = np.clip(n_obs, 1, None).astype(np.float64)
        mu_p = (pred_mat * mask_mat).sum(axis=1) / denom
        mu_t = (true_mat * mask_mat).sum(axis=1) / denom
        dp = np.where(mask_mat, pred_mat - mu_p[:, None], 0.0)
        dt = np.where(mask_mat, true_mat - mu_t[:, None], 0.0)

        # Eligibility is judged on the TRUE trajectory only (a flat prediction
        # against a genuinely dynamic target should still be scored, not skipped).
        excursion = _trajectory_excursion_np(dt, mask_mat, win=median_win)
        eligible = (n_obs >= min_tp) & (excursion > exc_floor)
        n_eligible = int(eligible.sum())

        rs: list[float] = []
        for i in np.where(eligible)[0]:
            m = mask_mat[i]
            p, t = pred_mat[i, m], true_mat[i, m]
            if p.std() < 1e-8 or t.std() < 1e-8:
                continue
            r, _ = pearsonr(p, t)
            if np.isfinite(r):
                rs.append(float(r))
                all_rs.append(float(r))

        per_tissue[tissue] = {
            "n_sites_total": int(N),
            "n_sites_eligible": n_eligible,
            "n_sites_valid_r": len(rs),
            "mean_pearson_r": float(np.mean(rs)) if rs else float("nan"),
            "median_pearson_r": float(np.median(rs)) if rs else float("nan"),
        }

    return {
        "overall": {
            "n_sites_valid_r": len(all_rs),
            "mean_pearson_r": float(np.mean(all_rs)) if all_rs else float("nan"),
            "median_pearson_r": float(np.median(all_rs)) if all_rs else float("nan"),
        },
        "per_tissue": per_tissue,
    }


def compute_trajectory_magnitude(
    usage_per_cond: dict,
    idx_to_label: dict[int, str],
    min_tp: int = 3,
    exc_floor: float = 0.08,
    median_win: int = 3,
) -> dict:
    """Per-(site, tissue) magnitude agreement between predicted and true
    developmental trajectories -- the evaluation-time counterpart of the
    training-time delta_mse loss (splice_losses._per_tissue_delta_mse). Same
    tissue grouping, timepoint ordering, and eligibility gate (>= min_tp
    observed timepoints AND true excursion > exc_floor) as
    compute_trajectory_correlation, so all three metrics (usage_pearson_r for
    bce, trajectory_correlation for trajectory_pearson, this for delta_mse)
    are directly comparable and cover the three usage loss components 1:1.

    Unlike trajectory_correlation (direction/shape, scale-invariant), this
    scores AMPLITUDE: a prediction that's perfectly rank-correlated with the
    true trajectory but compressed or exaggerated in scale gets a good
    trajectory_pearson but a bad score here.

    Returns three views of the same eligible set, per (site, tissue):
    - "rmse": literal, uncentered residual (true - pred) at each observed
      timepoint, squared and averaged first within each trajectory (its own
      observed timepoints), then averaged equally across sites, then sqrt'd
      into raw usage-fraction units (0=perfect, lower is better). Unlike the
      training-time delta_mse loss (splice_losses._per_tissue_delta_mse),
      which centers each trajectory on its own mean before differencing --
      deliberately ignoring absolute level/bias error, since that's
      usage_pearson_r/bce's job -- this evaluation metric uses the raw
      residual, so it also reflects any level miscalibration alongside
      magnitude error. Not a bit-for-bit mirror of delta_mse; a more literal,
      directly-interpretable "how far off is the raw prediction" number.
    - "amplitude_r2": coefficient of determination (R^2, *not* Pearson r^2 --
      computed directly on the true/predicted excursion magnitudes with no
      refit) between each site's true and predicted excursion magnitude
      (1=perfect, 0=no better than predicting the mean, can go negative;
      higher is better) -- a secondary, bounded-above headline number for
      when a single "did it get the size right" number is more useful than
      an RMSE in raw units. Pearson r is deliberately NOT used here: r is
      invariant to scale and shift, so a model that uniformly compresses
      every amplitude by e.g. 2x (true=[0.2,0.4,0.8], pred=[0.1,0.2,0.4])
      scores a perfect r=1.0 despite being systematically wrong on
      magnitude -- exactly what this metric exists to catch. R^2 scores
      that same example negative, correctly flagging it as worse than the
      trivial mean-predictor baseline. Excursion itself is still computed on
      each trajectory's own self-recentered curve (deviation from its own
      baseline is what "excursion" means), so amplitude_r2 is unaffected by
      the raw-vs-centered residual distinction above.
    - "trajectory_r2": like "amplitude_r2" but scored across every observed
      timepoint of every eligible trajectory instead of each site's single
      peak-excursion point -- won't look fine when the model is wrong in the
      middle of a trajectory (or vice versa). Shares "rmse"'s literal
      residual as its SS_res numerator (so it moves with rmse, and also
      picks up level/bias error); SS_tot is each trajectory's own variance
      around its own mean (same per-site baseline amplitude_r2 uses), i.e.
      "does the raw prediction beat the trivial baseline of this same site's
      own average value at every timepoint". Both rmse and trajectory_r2
      still weight big absolute errors more than small ones (raw squared
      error, not per-site variance-normalized), same as delta_mse.

    Returns ``{"overall": {...}, "per_tissue": {tissue: {...}, ...}}``.
    """

    tissue_to_idx: dict[str, list[int]] = {}
    for cond_idx, name in idx_to_label.items():
        tissue = name.split("_")[0]
        tissue_to_idx.setdefault(tissue, []).append(cond_idx)

    def _timepoint(cond_idx: int) -> int:
        name = idx_to_label.get(cond_idx, "")
        try:
            return int(name.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            return cond_idx

    per_tissue: dict[str, dict] = {}
    all_site_mse: list[float] = []
    all_true_amp: list[float] = []
    all_pred_amp: list[float] = []
    all_dt_points: list[float] = []
    all_residual_points: list[float] = []

    for tissue in sorted(tissue_to_idx):
        cond_idxs = sorted(
            (c for c in tissue_to_idx[tissue] if c in usage_per_cond),
            key=_timepoint,
        )
        if len(cond_idxs) < min_tp:
            continue

        site_data: dict = {}
        for j, c in enumerate(cond_idxs):
            entry = usage_per_cond[c]
            keys = _site_keys_for(entry)
            for k, p, t in zip(keys, entry["pred"], entry["true"]):
                site_data.setdefault(k, {})[j] = (float(p), float(t))

        if not site_data:
            continue

        site_keys = list(site_data.keys())
        N, T = len(site_keys), len(cond_idxs)
        pred_mat = np.zeros((N, T), dtype=np.float64)
        true_mat = np.zeros((N, T), dtype=np.float64)
        mask_mat = np.zeros((N, T), dtype=bool)
        for i, k in enumerate(site_keys):
            for j, (p, t) in site_data[k].items():
                pred_mat[i, j] = p
                true_mat[i, j] = t
                mask_mat[i, j] = True

        n_obs = mask_mat.sum(axis=1)
        denom = np.clip(n_obs, 1, None).astype(np.float64)
        mu_p = (pred_mat * mask_mat).sum(axis=1) / denom
        mu_t = (true_mat * mask_mat).sum(axis=1) / denom
        dp = np.where(mask_mat, pred_mat - mu_p[:, None], 0.0)
        dt = np.where(mask_mat, true_mat - mu_t[:, None], 0.0)

        # Literal, uncentered residual (true - pred) at each observed timepoint -- unlike dp/dt
        # above (which self-recenter each trajectory on its own mean, purely to define
        # "deviation from baseline" for the excursion/amplitude_r2 computation below), rmse and
        # trajectory_r2 are meant to answer "how far off is the raw prediction", including any
        # absolute level/bias error, not just relative-shape error.
        residual = np.where(mask_mat, true_mat - pred_mat, 0.0)
        site_mse = (residual ** 2 * mask_mat).sum(axis=1) / denom

        excursion_true = _trajectory_excursion_np(dt, mask_mat, win=median_win)
        excursion_pred = _trajectory_excursion_np(dp, mask_mat, win=median_win)
        eligible = (n_obs >= min_tp) & (excursion_true > exc_floor)
        n_eligible = int(eligible.sum())

        tissue_mse = site_mse[eligible]
        true_amp = excursion_true[eligible]
        pred_amp = excursion_pred[eligible]
        all_site_mse.extend(tissue_mse.tolist())
        all_true_amp.extend(true_amp.tolist())
        all_pred_amp.extend(pred_amp.tolist())

        amp_r2 = _amplitude_r2(true_amp, pred_amp)

        # trajectory_r2's R^2: SS_res from the literal residual above (same numerator as rmse);
        # SS_tot from dt (each trajectory's own variance around its own mean) -- i.e. "does the
        # raw prediction beat the trivial baseline of this same site's own average value at
        # every timepoint", not the much weaker "beats the global average across all sites".
        # Can't reuse _amplitude_r2 here since its SS_tot/SS_res come from the same pair of
        # arrays -- here they're deliberately different quantities.
        eligible_pt_mask = mask_mat & eligible[:, None]
        tissue_dt_points = dt[eligible_pt_mask]
        tissue_residual_points = residual[eligible_pt_mask]
        all_dt_points.extend(tissue_dt_points.tolist())
        all_residual_points.extend(tissue_residual_points.tolist())

        tissue_ss_tot = float(np.sum(tissue_dt_points ** 2))
        traj_r2 = (float(1.0 - np.sum(tissue_residual_points ** 2) / tissue_ss_tot)
                   if tissue_ss_tot > 1e-12 else float("nan"))

        per_tissue[tissue] = {
            "n_sites_total": int(N),
            "n_sites_eligible": n_eligible,
            "rmse": float(np.sqrt(tissue_mse.mean())) if n_eligible else float("nan"),
            "amplitude_r2": amp_r2,
            "trajectory_r2": traj_r2,
        }

    true_amp_arr = np.array(all_true_amp)
    pred_amp_arr = np.array(all_pred_amp)
    overall_amp_r2 = _amplitude_r2(true_amp_arr, pred_amp_arr)

    overall_ss_tot = float(np.sum(np.array(all_dt_points) ** 2))
    overall_traj_r2 = (float(1.0 - np.sum(np.array(all_residual_points) ** 2) / overall_ss_tot)
                        if overall_ss_tot > 1e-12 else float("nan"))

    return {
        "overall": {
            "n_sites_eligible": len(all_site_mse),
            "rmse": float(np.sqrt(np.mean(all_site_mse))) if all_site_mse else float("nan"),
            "amplitude_r2": overall_amp_r2,
            "trajectory_r2": overall_traj_r2,
        },
        "per_tissue": per_tissue,
    }


def compute_tissue_contrast(
    usage_per_cond: dict,
    idx_to_label: dict[int, str],
    min_conditions: int = 2,
    marker_floor: float = 0.25,
) -> dict:
    """Per-(site, tissue) one-vs-rest usage-contrast agreement -- the
    evaluation-time counterpart of the training-time tissue_contrast loss
    (splice_losses._tissue_vs_rest_contrast). For each site and tissue,
    compares that tissue's own mean usage against the mean usage pooled
    across every *other* tissue, for both true and predicted values, then
    scores how well the predicted contrast (own - rest) reproduces the true
    contrast -- restricted to sites where the tissue is a genuine one-vs-rest
    marker (true contrast > marker_floor), the same additive-magnitude proxy
    _tissue_vs_rest_contrast uses for Figure 8's marker-site definition in
    splicing_specificity_eval/report.md (see that function's docstring for
    why this isn't the report's exact Wilcoxon+BH statistic).

    Unlike compute_trajectory_correlation/_magnitude (which only need one
    tissue's own timepoints per site), this needs conditions from *every*
    tissue present for a site, so it pivots once across ALL conditions in
    usage_per_cond rather than per-tissue.

    Returns ``{"overall": {...}, "per_tissue": {tissue: {...}, ...}}``, each
    with:
    - n_sites_eligible: markers passing the gate.
    - mean_true_gap / mean_pred_gap: average one-vs-rest contrast, true vs
      predicted -- Figure 8's core finding is that predicted usage at marker
      sites is compressed toward the middle, i.e. mean_pred_gap noticeably
      smaller than mean_true_gap.
    - compression_ratio: mean_pred_gap / mean_true_gap (1.0 = no compression,
      < 1 = under-predicted magnitude, matching that finding).
    - rmse: sqrt(mean((pred_gap - true_gap)^2)), raw usage-fraction units.
    - pearson_r: correlation of pred_gap vs true_gap across eligible sites --
      scale/shift-invariant, so a uniformly compressed prediction can still
      score r=1.0 here (that's what compression_ratio is for).
    - sign_correct_frac: fraction of eligible sites where pred_gap > 0 (the
      model at least predicts the right *direction* of enrichment) -- mirrors
      the report's cross-species "sign-correct %" statistic (Fig 15).
    - spearman_r: rank correlation of pred_gap vs true_gap across eligible
      sites -- less driven by a few large gaps than pearson_r.
    Computed on every (site, tissue) pair passing the coverage gate, no marker
    floor (the marker gate truncates true_gap, which lowers pearson_r/spearman_r):
    - n_pairs, all_pairs_pearson_r, all_pairs_spearman_r: correlation of
      pred_gap vs true_gap over all those pairs.
    - false_marker_frac: among pairs with |true_gap| < 0.05 (no tissue
      contrast), the fraction predicted as markers (pred_gap > marker_floor).
    """
    from scipy.stats import pearsonr, spearmanr

    tissue_to_idx: dict[str, list[int]] = {}
    for cond_idx, name in idx_to_label.items():
        tissue = name.split("_")[0]
        tissue_to_idx.setdefault(tissue, []).append(cond_idx)

    _empty_slot = {
        "n_sites_eligible": 0, "mean_true_gap": float("nan"), "mean_pred_gap": float("nan"),
        "compression_ratio": float("nan"), "rmse": float("nan"), "pearson_r": float("nan"),
        "spearman_r": float("nan"), "sign_correct_frac": float("nan"),
        "n_pairs": 0, "all_pairs_pearson_r": float("nan"), "all_pairs_spearman_r": float("nan"),
        "false_marker_frac": float("nan"),
    }

    def _corr(a: np.ndarray, b: np.ndarray, fn) -> float:
        if a.size < 2 or a.std() <= 1e-8 or b.std() <= 1e-8:
            return float("nan")
        r = fn(a, b)[0]
        return float(r) if np.isfinite(r) else float("nan")

    all_cond_idxs = sorted({c for idxs in tissue_to_idx.values() for c in idxs if c in usage_per_cond})
    if len(tissue_to_idx) < 2 or not all_cond_idxs:
        return {"overall": dict(_empty_slot), "per_tissue": {}}

    col_of = {c: j for j, c in enumerate(all_cond_idxs)}

    # Global per-site pivot across every condition (needed so "rest" can draw
    # on other tissues' conditions for the same site) -- unlike the per-tissue
    # pivot in compute_trajectory_correlation/_magnitude.
    site_data: dict = {}
    for c in all_cond_idxs:
        entry = usage_per_cond[c]
        keys = _site_keys_for(entry)
        j = col_of[c]
        for k, p, t in zip(keys, entry["pred"], entry["true"]):
            site_data.setdefault(k, {})[j] = (float(p), float(t))

    site_keys = list(site_data.keys())
    N, T = len(site_keys), len(all_cond_idxs)
    pred_mat = np.zeros((N, T), dtype=np.float64)
    true_mat = np.zeros((N, T), dtype=np.float64)
    mask_mat = np.zeros((N, T), dtype=bool)
    for i, k in enumerate(site_keys):
        for j, (p, t) in site_data[k].items():
            pred_mat[i, j] = p
            true_mat[i, j] = t
            mask_mat[i, j] = True

    def _own_rest_gap(cols_own: list[int]):
        own_mask = np.zeros(T, dtype=bool)
        own_mask[cols_own] = True
        rest_mask = ~own_mask
        own_n = mask_mat[:, own_mask].sum(axis=1)
        rest_n = mask_mat[:, rest_mask].sum(axis=1)
        own_denom = np.clip(own_n, 1, None).astype(np.float64)
        rest_denom = np.clip(rest_n, 1, None).astype(np.float64)
        own_pred = (pred_mat[:, own_mask] * mask_mat[:, own_mask]).sum(axis=1) / own_denom
        own_true = (true_mat[:, own_mask] * mask_mat[:, own_mask]).sum(axis=1) / own_denom
        rest_pred = (pred_mat[:, rest_mask] * mask_mat[:, rest_mask]).sum(axis=1) / rest_denom
        rest_true = (true_mat[:, rest_mask] * mask_mat[:, rest_mask]).sum(axis=1) / rest_denom
        return own_n, rest_n, own_pred - rest_pred, own_true - rest_true

    def _summarize(pred_gap: np.ndarray, true_gap: np.ndarray,
                   pair_pred: np.ndarray, pair_true: np.ndarray) -> dict:
        """pred_gap/true_gap: marker sites; pair_pred/pair_true: all gated pairs."""
        out = dict(_empty_slot)
        if pair_pred.size:
            flat = np.abs(pair_true) < 0.05
            out.update({
                "n_pairs": int(pair_pred.size),
                "all_pairs_pearson_r": _corr(pair_pred, pair_true, pearsonr),
                "all_pairs_spearman_r": _corr(pair_pred, pair_true, spearmanr),
                "false_marker_frac": float((pair_pred[flat] > marker_floor).mean()) if flat.any() else float("nan"),
            })
        if pred_gap.size == 0:
            return out
        mean_true_gap = float(true_gap.mean())
        mean_pred_gap = float(pred_gap.mean())
        out.update({
            "n_sites_eligible": int(pred_gap.size),
            "mean_true_gap": mean_true_gap,
            "mean_pred_gap": mean_pred_gap,
            "compression_ratio": mean_pred_gap / mean_true_gap if abs(mean_true_gap) > 1e-8 else float("nan"),
            "rmse": float(np.sqrt(np.mean((pred_gap - true_gap) ** 2))),
            "pearson_r": _corr(pred_gap, true_gap, pearsonr),
            "spearman_r": _corr(pred_gap, true_gap, spearmanr),
            "sign_correct_frac": float((pred_gap > 0).mean()),
        })
        return out

    per_tissue: dict[str, dict] = {}
    all_pred_gap: list[np.ndarray] = []
    all_true_gap: list[np.ndarray] = []
    all_pair_pred: list[np.ndarray] = []
    all_pair_true: list[np.ndarray] = []

    for tissue in sorted(tissue_to_idx):
        cols_own = [col_of[c] for c in tissue_to_idx[tissue] if c in col_of]
        if not cols_own or len(cols_own) >= T:
            continue
        own_n, rest_n, pred_gap, true_gap = _own_rest_gap(cols_own)
        gated = (own_n >= min_conditions) & (rest_n >= min_conditions)
        eligible = gated & (true_gap > marker_floor)
        pg, tg = pred_gap[eligible], true_gap[eligible]
        pp, pt = pred_gap[gated], true_gap[gated]
        per_tissue[tissue] = _summarize(pg, tg, pp, pt)
        all_pred_gap.append(pg)
        all_true_gap.append(tg)
        all_pair_pred.append(pp)
        all_pair_true.append(pt)

    cat = lambda xs: np.concatenate(xs) if xs else np.empty(0)
    overall = _summarize(cat(all_pred_gap), cat(all_true_gap), cat(all_pair_pred), cat(all_pair_true))
    return {"overall": overall, "per_tissue": per_tissue}


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_pr_curves(
    cls_probs: np.ndarray,
    cls_labels: np.ndarray,
    title: str,
    output_path: Path,
) -> None:
    """Precision-recall curves for the 4 splice-site classes (one-vs-rest)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, average_precision_score

    fig, ax = plt.subplots(figsize=(5, 4))
    n_sites = len(cls_labels)
    for c in range(4):
        y_true = (cls_labels == c).astype(np.int32)
        n_pos = y_true.sum()
        if n_pos == 0:
            continue
        precision, recall, _ = precision_recall_curve(y_true, cls_probs[:, c])
        pr_auc = float(average_precision_score(y_true, cls_probs[:, c]))
        ax.plot(recall, precision,
                label=f"{CLASS_LABELS[c]} (AUC={pr_auc:.3f}, n={n_pos:,})",
                color=CLASS_COLORS[c])

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"PR Curve – {title} (n={n_sites:,})")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logging.getLogger("evaluate_splice").info(f"  Saved: {output_path}")


def plot_usage_density(
    usage_per_cond: dict,
    title: str,
    output_path: Path,
) -> None:
    """Hexbin density plot of predicted vs true splice-site usage.

    Adapted from ``plot_sse_density`` in predict_splicing_windows.py.
    Pools all conditions into a single scatter; shows marginal histograms and
    the overall Pearson r.
    """
    if not usage_per_cond:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    true_all: list[float] = []
    pred_all: list[float] = []
    for data in usage_per_cond.values():
        true_all.extend(data["true"])
        pred_all.extend(data["pred"])

    if len(true_all) < 2:
        return

    true_arr = np.array(true_all, dtype=np.float32)
    pred_arr = np.array(pred_all, dtype=np.float32)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))

    hb = ax.hexbin(true_arr, pred_arr, gridsize=25, cmap="magma_r", mincnt=1)

    num_points = len(true_arr)
    if true_arr.std() > 1e-8 and pred_arr.std() > 1e-8:
        corr = float(np.corrcoef(true_arr, pred_arr)[0, 1])
        ax.text(0.05, 0.95, f"r = {corr:.3f}\nn = {num_points:,}",
                transform=ax.transAxes, fontsize=10, verticalalignment="top")

    # Marginal histograms
    ax_histx = ax.inset_axes([0, 1.05, 1, 0.2], sharex=ax)
    ax_histx.hist(true_arr, bins=30, color="gray", alpha=0.7)
    ax_histx.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)

    ax_histy = ax.inset_axes([1.05, 0, 0.2, 1], sharey=ax)
    ax_histy.hist(pred_arr, bins=30, orientation="horizontal", color="gray", alpha=0.7)
    ax_histy.tick_params(axis="y", which="both", left=False, right=False, labelleft=False)

    # Place colorbar below the marginal histograms
    cax = ax.inset_axes([1.28, 0, 0.04, 1])
    fig.colorbar(hb, cax=cax, label="Count")

    ax.set_xlabel("True Usage")
    ax.set_ylabel("Predicted Usage")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.getLogger("evaluate_splice").info(f"  Saved: {output_path}")


def plot_usage_per_condition(
    usage_per_cond: dict,
    out_dir: Path,
    org_name: str,
) -> None:
    """One hexbin plot per condition."""
    if not usage_per_cond:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for cond_idx, data in sorted(usage_per_cond.items()):
        true_vals = np.array(data["true"], dtype=np.float32)
        pred_vals = np.array(data["pred"], dtype=np.float32)

        if len(true_vals) < 2:
            continue

        fig, ax = plt.subplots(figsize=(4.8, 4))
        hb = ax.hexbin(true_vals, pred_vals, gridsize=25, cmap="magma_r", mincnt=1)
        plt.colorbar(hb, ax=ax, label="Count", pad=0.02)

        num_points = len(true_vals)
        if true_vals.std() > 1e-8 and pred_vals.std() > 1e-8:
            corr = float(np.corrcoef(true_vals, pred_vals)[0, 1])
            ax.text(0.05, 0.95, f"r = {corr:.3f}\nn = {num_points:,}",
                    transform=ax.transAxes, fontsize=10, verticalalignment="top")

        ax.set_xlabel("True Usage")
        ax.set_ylabel("Predicted Usage")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"Usage Condition {cond_idx}")
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fn = out_dir / f"usage_per_condition_{org_name}_cond_{cond_idx}.png"
        fig.savefig(fn, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logging.getLogger("evaluate_splice").info(f"  Saved: {fn}")


def plot_usage_per_tissue(
    usage_per_cond: dict,
    usage_metadata_path: Path,
    out_dir: Path,
    org_name: str,
) -> None:
    """Group conditions by tissue and plot aggregated usage."""
    if not usage_per_cond:
        return
    
    if not usage_metadata_path.exists():
        logging.getLogger("evaluate_splice").warning(f"Usage metadata not found at {usage_metadata_path}, skipping per-tissue plots")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Load condition labels from metadata and build tissue map on the fly.
    # condition_labels is {"Brain_1": 0, "Cerebellum_2": 8, ...}
    # We invert to {0: "Brain_1", 8: "Cerebellum_2", ...} then split on
    # the last underscore to extract tissue name.
    try:
        with open(usage_metadata_path) as f:
            metadata = json.load(f)
    except Exception as e:
        logging.getLogger("evaluate_splice").warning(f"Could not load usage metadata: {e}, skipping per-tissue plots")
        return

    condition_labels = metadata.get("condition_labels", {})
    if not condition_labels:
        logging.getLogger("evaluate_splice").warning("No condition_labels in metadata, skipping per-tissue plots")
        return

    # Invert: condition index -> label string
    idx_to_label = {int(v): k for k, v in condition_labels.items()}

    # Group conditions by tissue
    tissue_data: dict[str, dict[str, list]] = {}
    for cond_idx, data in usage_per_cond.items():
        label = idx_to_label.get(int(cond_idx), f"unknown_{cond_idx}")
        # Split on last underscore: "Brain_1" -> tissue="Brain"
        tissue = label.rsplit("_", 1)[0] if "_" in label else label
        if tissue not in tissue_data:
            tissue_data[tissue] = {"pred": [], "true": []}
        tissue_data[tissue]["pred"].extend(data["pred"])
        tissue_data[tissue]["true"].extend(data["true"])

    # Plot per tissue
    for tissue, data in sorted(tissue_data.items()):
        true_vals = np.array(data["true"], dtype=np.float32)
        pred_vals = np.array(data["pred"], dtype=np.float32)

        if len(true_vals) < 2:
            continue

        fig, ax = plt.subplots(figsize=(4.8, 4))
        hb = ax.hexbin(true_vals, pred_vals, gridsize=30, cmap="magma_r", mincnt=1)
        plt.colorbar(hb, ax=ax, label="Count", pad=0.02)

        num_points = len(true_vals)
        if true_vals.std() > 1e-8 and pred_vals.std() > 1e-8:
            corr = float(np.corrcoef(true_vals, pred_vals)[0, 1])
            ax.text(0.05, 0.95, f"r = {corr:.3f}\nn = {num_points:,}",
                    transform=ax.transAxes, fontsize=10, verticalalignment="top")

        ax.set_xlabel("True Usage")
        ax.set_ylabel("Predicted Usage")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"Usage Tissue: {tissue}")
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fn = out_dir / f"usage_per_tissue_{org_name}_{tissue}.png"
        fig.savefig(fn, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logging.getLogger("evaluate_splice").info(f"  Saved: {fn}")


def plot_usage_correlation_by_tissue(
    usage_per_cond: dict,
    usage_metadata_path: Path,
    out_dir: Path,
    org_name: str,
) -> dict | None:
    """Plot boxplots of per-condition correlations grouped by tissue.
    
    Creates a single plot with boxplots showing the distribution of correlation
    values across timepoints for each tissue. Individual points are overlaid
    with size scaled to timepoint and colored by tissue.
    
    Returns:
        Dictionary with per-tissue metrics (mean, median, std) if successful,
        None otherwise.
    """
    if not usage_per_cond:
        return None
    
    if not usage_metadata_path.exists():
        logging.getLogger("evaluate_splice").warning(
            f"Usage metadata not found at {usage_metadata_path}, skipping tissue correlation boxplot"
        )
        return None

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy.stats import pearsonr

    # Load condition labels from metadata
    try:
        with open(usage_metadata_path) as f:
            metadata = json.load(f)
    except Exception as e:
        logging.getLogger("evaluate_splice").warning(
            f"Could not load usage metadata: {e}, skipping tissue correlation boxplot"
        )
        return None

    condition_labels = metadata.get("condition_labels", {})
    if not condition_labels:
        logging.getLogger("evaluate_splice").warning(
            "No condition_labels in metadata, skipping tissue correlation boxplot"
        )
        return None

    # Parse tissue and timepoint from condition names
    condition_info = {}
    for cond_name, cond_idx in condition_labels.items():
        parts = cond_name.rsplit('_', 1)
        if len(parts) == 2:
            tissue = parts[0]
            try:
                timepoint = int(parts[1])
                condition_info[cond_idx] = {
                    'name': cond_name,
                    'tissue': tissue,
                    'timepoint': timepoint
                }
            except ValueError:
                continue

    # Compute per-condition correlations
    condition_correlations = []
    for cond_idx, data in usage_per_cond.items():
        if len(data["pred"]) > 1 and cond_idx in condition_info:
            try:
                # Check if data has variance (not all constant)
                if np.std(data["true"]) == 0 or np.std(data["pred"]) == 0:
                    continue  # Skip constant arrays
                r, p_value = pearsonr(data["true"], data["pred"])
                if not np.isnan(r):  # Only include valid correlations
                    condition_correlations.append({
                        'condition_idx': cond_idx,
                        'condition_name': condition_info[cond_idx]['name'],
                        'tissue': condition_info[cond_idx]['tissue'],
                        'timepoint': condition_info[cond_idx]['timepoint'],
                        'correlation': r,
                        'p_value': p_value,
                        'n_sites': len(data["pred"])
                    })
            except Exception:
                continue

    if not condition_correlations:
        logging.getLogger("evaluate_splice").warning(
            "No valid condition correlations computed, skipping tissue correlation boxplot"
        )
        return None

    import pandas as pd
    corr_df = pd.DataFrame(condition_correlations)
    
    # Skip tissue plot if fewer than 2 conditions (not enough for boxplot)
    if len(corr_df) < 2:
        logging.getLogger("evaluate_splice").info(
            f"Only {len(corr_df)} valid condition(s) for tissue plot; skipping tissue correlation boxplot"
        )
        return None
    
    # Filter out tissues with no valid correlation values
    valid_tissues = corr_df.groupby('tissue')['correlation'].apply(
        lambda x: x.notna().any()
    )
    valid_tissues = valid_tissues[valid_tissues].index.tolist()
    
    if len(valid_tissues) == 0:
        logging.getLogger("evaluate_splice").warning(
            "No tissues with valid correlations; skipping tissue correlation boxplot"
        )
        return None
    
    corr_df = corr_df[corr_df['tissue'].isin(valid_tissues)].copy()
    
    # Tissue colors (matching notebook)
    TISSUE_COLORS = {
        'Brain': '#3399cc',
        'Midbrain': '#34b3e6',
        'Cerebellum': '#34ccff',
        'Heart': '#cc0100',
        'Kidney': '#cc9900',
        'Liver': '#339900',
        'Ovary': '#cc329a',
        'Testis': '#ff6600'
    }
    
    tissues = sorted(corr_df['tissue'].unique())
    n_tissues = len(tissues)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(max(6, n_tissues * 0.8), 5))
    
    # Create boxplot - use hue parameter to satisfy seaborn API
    sns.boxplot(
        data=corr_df,
        x='tissue',
        y='correlation',
        hue='tissue',
        order=tissues,
        palette=[TISSUE_COLORS.get(t, '#888888') for t in tissues],
        showfliers=False,
        legend=False,
        ax=ax,
        zorder=1
    )
    
    # Add individual points with size scaled to timepoint and colored by tissue
    for i, tissue in enumerate(tissues):
        tissue_data = corr_df[corr_df['tissue'] == tissue]
        x_positions = np.random.default_rng(42).normal(i, 0.04, size=len(tissue_data))
        point_sizes = tissue_data['timepoint'].values * 3
        tissue_color = TISSUE_COLORS.get(tissue, '#888888')
        ax.scatter(
            x_positions,
            tissue_data['correlation'].values,
            s=point_sizes,
            color=tissue_color,
            alpha=0.4,
            edgecolors='black',
            linewidths=0.5,
            zorder=3
        )
    
    # Customize plot
    ax.set_ylim(0, 1)
    ax.set_xlabel('Tissue', fontsize=12)
    ax.set_ylabel('Pearson Correlation (r)', fontsize=12)
    ax.set_title(f'Splice Usage Correlations by Tissue\n{org_name}', fontsize=14, pad=20)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    plt.xticks(rotation=45, ha='right')
    
    # Add sample size annotations
    for i, tissue in enumerate(tissues):
        n = len(corr_df[corr_df['tissue'] == tissue])
        ax.text(i, 0.05, f'n={n}', ha='center', va='top', fontsize=8)
    
    plt.tight_layout()
    fn = out_dir / f"usage_correlation_by_tissue_{org_name}.png"
    fig.savefig(fn, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logging.getLogger("evaluate_splice").info(f"  Saved: {fn}")
    
    # Log summary statistics
    logger = logging.getLogger("evaluate_splice")
    logger.info(f"\n{org_name} – Correlation Summary by Tissue:")
    summary = corr_df.groupby('tissue')['correlation'].agg(['count', 'mean', 'median', 'std'])
    for tissue in tissues:
        stats = summary.loc[tissue]
        logger.info(
            f"  {tissue:<15s} n={int(stats['count']):>3d}  "
            f"mean={stats['mean']:>5.3f}  median={stats['median']:>5.3f}  "
            f"std={stats['std']:>5.3f}"
        )
    
    # Build per-tissue metrics dictionary
    per_tissue_metrics = {}
    for tissue in tissues:
        stats = summary.loc[tissue]
        per_tissue_metrics[tissue] = {
            "n_conditions": int(stats['count']),
            "mean_pearson_r": float(stats['mean']),
            "median_pearson_r": float(stats['median']),
            "std_pearson_r": float(stats['std']),
        }
    
    return per_tissue_metrics


# ---------------------------------------------------------------------------
# Tidy Parquet outputs
# ---------------------------------------------------------------------------

def load_condition_labels(usage_parquet: str | None) -> dict[int, str]:
    """condition index -> 'Tissue_Timepoint' label, from the usage parquet's sibling json."""
    if not usage_parquet:
        return {}
    meta_path = Path(usage_parquet).with_suffix(".json")
    if not meta_path.exists():
        return {}
    with open(meta_path) as f:
        meta = json.load(f)
    return {int(v): k for k, v in meta.get("condition_labels", {}).items()}


def build_classification_dataframe(
    chrom_names: list[str],
    chrom_idx: np.ndarray,
    genomic_pos: np.ndarray,
    cls_labels: np.ndarray,
    cls_probs: np.ndarray,
):
    """Tidy per-position classification dataframe: one row per evaluated (masked) position,
    with Chromosome/Position plus the per-class probabilities and predicted label.

    Mirrors the ``predictions_<species>.parquet`` previously built by hand in
    ``splice_model_eval.ipynb``, but derives genomic coordinates directly from each
    window's ``window_start``/``chrom_idx`` instead of re-reading a BED file.
    """
    import pandas as pd
    names = np.asarray(chrom_names, dtype=object)
    df = pd.DataFrame({
        "Chromosome": names[chrom_idx],
        "Position": genomic_pos.astype(np.int64),
        "class_label": cls_labels.astype(np.int64),
    })
    for i in range(cls_probs.shape[1]):
        df[f"prob_{i}"] = cls_probs[:, i].astype(np.float32)
    df["predicted_class_label"] = cls_probs.argmax(axis=1).astype(np.int64)
    return df


def build_usage_dataframe(
    usage_per_cond: dict,
    chrom_names: list[str] | None,
    species_name: str,
    idx_to_label: dict[int, str],
):
    """Tidy per-(site, condition) usage dataframe: Species, Chromosome, Position, SSE_true,
    SSE_pred, Condition_Name, Tissue, Timepoint. Mirrors the ``usage_<species>.parquet``
    previously built by hand (e.g. ``ensure_pred_parquet`` in
    ``splice_cross_species_usage_trajectory.ipynb``). Returns None if no genomic coordinates
    were collected (e.g. older cached usage arrays without ``genomic_pos``/``chrom_idx``).
    """
    import pandas as pd
    if chrom_names is None:
        return None
    names = np.asarray(chrom_names, dtype=object)
    chrom_chunks, pos_chunks, cond_chunks, pred_chunks, true_chunks = [], [], [], [], []
    for cond_idx, data in usage_per_cond.items():
        pred = np.asarray(data["pred"], dtype=np.float32)
        true = np.asarray(data["true"], dtype=np.float32)
        gpos = np.asarray(data.get("genomic_pos", []), dtype=np.int64)
        cidx = np.asarray(data.get("chrom_idx", []), dtype=np.int32)
        if pred.size == 0 or gpos.size != pred.size:
            continue
        chrom_chunks.append(names[cidx])
        pos_chunks.append(gpos)
        cond_chunks.append(np.full(pred.size, int(cond_idx), dtype=np.int32))
        pred_chunks.append(pred)
        true_chunks.append(true)

    if not pred_chunks:
        return None

    df = pd.DataFrame({
        "Chromosome": np.concatenate(chrom_chunks),
        "Position": np.concatenate(pos_chunks),
        "cond_id": np.concatenate(cond_chunks),
        "SSE_true": np.concatenate(true_chunks),
        "SSE_pred": np.concatenate(pred_chunks),
    })
    df["Species"] = species_name
    df["Condition_Name"] = df["cond_id"].map(idx_to_label).fillna("None_0")
    split = df["Condition_Name"].str.rsplit("_", n=1, expand=True)
    df["Tissue"] = split[0]
    df["Timepoint"] = split[1].astype(int)
    return df[["Species", "Chromosome", "Position", "SSE_true", "SSE_pred",
               "Condition_Name", "Tissue", "Timepoint"]]


# ---------------------------------------------------------------------------
# Save / load predictions
# ---------------------------------------------------------------------------

def save_predictions(
    out_dir: Path,
    org_name: str,
    cls_probs: np.ndarray,
    cls_labels: np.ndarray,
    usage_per_cond: dict,
    chrom_names: list[str] | None = None,
) -> None:
    """Persist prediction arrays to disk for later re-plotting / re-analysis as Parquet."""

    out_dir.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    # Save predictions as before
    npz_kwargs: dict = dict(
        cls_probs  = cls_probs.astype(np.float32),
        cls_labels = cls_labels.astype(np.int64),
    )
    npz_path = out_dir / f"predictions_{org_name}.npz"
    np.savez_compressed(npz_path, **npz_kwargs)

    # Save usage predictions
    usage_path = out_dir / f"usage_{org_name}.npz"
    save_usage_npz(usage_path, usage_per_cond, chrom_names=chrom_names)

    logging.getLogger("evaluate_splice").info(f"  Saved: {npz_path}  {usage_path}")


def save_usage_npz(
    usage_path: Path,
    usage_per_cond: dict,
    chrom_names: list[str] | None = None,
) -> None:
    """Write one ``usage_*.npz``: flat per-observation arrays plus per-condition
    sufficient statistics (and ``chr_pos`` strings when coordinates are available)."""
    cond_ids_chunks: list[np.ndarray] = []
    pred_chunks: list[np.ndarray] = []
    true_chunks: list[np.ndarray] = []
    genomic_pos_chunks: list[np.ndarray] = []
    chrom_idx_chunks: list[np.ndarray] = []
    stats_cond_ids: list[int] = []
    stats_n: list[int] = []
    stats_sum_pred: list[float] = []
    stats_sum_true: list[float] = []
    stats_sum_pred2: list[float] = []
    stats_sum_true2: list[float] = []
    stats_sum_prod: list[float] = []
    has_coords = False

    for cond_idx, data in usage_per_cond.items():
        pred = np.asarray(data["pred"], dtype=np.float32)
        true = np.asarray(data["true"], dtype=np.float32)
        if pred.size == 0 or pred.size != true.size:
            continue
        cond_ids_chunks.append(np.full(pred.size, int(cond_idx), dtype=np.int32))
        pred_chunks.append(pred)
        true_chunks.append(true)

        # Genomic coordinate arrays (present when batch contained window_start/chrom_idx)
        if "genomic_pos" in data and "chrom_idx" in data:
            gpos = np.asarray(data["genomic_pos"], dtype=np.int64)
            cidx = np.asarray(data["chrom_idx"], dtype=np.int32)
            genomic_pos_chunks.append(gpos)
            chrom_idx_chunks.append(cidx)
            has_coords = True

        stats_cond_ids.append(int(cond_idx))
        stats_n.append(int(pred.size))
        p64 = pred.astype(np.float64, copy=False)
        t64 = true.astype(np.float64, copy=False)
        stats_sum_pred.append(float(p64.sum()))
        stats_sum_true.append(float(t64.sum()))
        stats_sum_pred2.append(float((p64 * p64).sum()))
        stats_sum_true2.append(float((t64 * t64).sum()))
        stats_sum_prod.append(float((p64 * t64).sum()))

    if cond_ids_chunks:
        cond_ids_arr = np.concatenate(cond_ids_chunks, axis=0)
        pred_arr = np.concatenate(pred_chunks, axis=0)
        true_arr = np.concatenate(true_chunks, axis=0)
    else:
        cond_ids_arr = np.array([], dtype=np.int32)
        pred_arr = np.array([], dtype=np.float32)
        true_arr = np.array([], dtype=np.float32)

    npz_kwargs: dict = dict(
        cond_ids=cond_ids_arr,
        pred=pred_arr,
        true=true_arr,
        stats_cond_ids=np.array(stats_cond_ids, dtype=np.int32),
        stats_n=np.array(stats_n, dtype=np.int64),
        stats_sum_pred=np.array(stats_sum_pred, dtype=np.float64),
        stats_sum_true=np.array(stats_sum_true, dtype=np.float64),
        stats_sum_pred2=np.array(stats_sum_pred2, dtype=np.float64),
        stats_sum_true2=np.array(stats_sum_true2, dtype=np.float64),
        stats_sum_prod=np.array(stats_sum_prod, dtype=np.float64),
    )

    if has_coords and genomic_pos_chunks and chrom_names:
        # Combine into "chrom:position" strings — one entry per observation
        all_chrom_idxs = np.concatenate(chrom_idx_chunks, axis=0)
        all_genomic_pos = np.concatenate(genomic_pos_chunks, axis=0)
        chr_pos = np.array(
            [f"{chrom_names[ci]}:{gp}" for ci, gp in zip(all_chrom_idxs, all_genomic_pos)],
            dtype=str,
        )
        npz_kwargs["chr_pos"] = chr_pos

    np.savez_compressed(usage_path, **npz_kwargs)


def load_usage_npz(usage_file: Path) -> dict:
    """Load one usage NPZ (either the primary ``usage_<species>.npz`` or a
    cross-species ``usage_<species>_from_<source>.npz``) into ``{cond_idx: {"pred":
    ..., "true": ..., "site_key": ...}}``, same shape as ``_accumulate_usage``'s
    in-process output. Includes ``site_key`` (from ``chr_pos``) whenever present, so
    callers can group observations into per-site trajectories -- see
    ``_site_keys_for``.
    """
    u = np.load(usage_file)
    loaded: dict = {}
    if "cond_ids" not in u:
        return loaded
    cond_ids = u["cond_ids"].astype(np.int32, copy=False)
    pred = u["pred"].astype(np.float32, copy=False)
    true = u["true"].astype(np.float32, copy=False)
    chr_pos = u["chr_pos"] if "chr_pos" in u else None
    if cond_ids.size == 0:
        return loaded
    order = np.argsort(cond_ids, kind="stable")
    cond_sorted = cond_ids[order]
    pred_sorted = pred[order]
    true_sorted = true[order]
    chr_pos_sorted = chr_pos[order] if chr_pos is not None else None
    uniq, starts, counts = np.unique(cond_sorted, return_index=True, return_counts=True)
    for c, s, k in zip(uniq.tolist(), starts.tolist(), counts.tolist()):
        entry = {"pred": pred_sorted[s:s + k], "true": true_sorted[s:s + k]}
        if chr_pos_sorted is not None:
            entry["site_key"] = chr_pos_sorted[s:s + k]
        loaded[int(c)] = entry
    return loaded


def load_predictions(
    out_dir: Path,
    org_name: str,
    require_usage_arrays: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """Load predictions saved by save_predictions."""
    npz_path = out_dir / f"predictions_{org_name}.npz"
    if not npz_path.exists():
        sys.exit(f"Prediction file not found: {npz_path}  (run without --skip-predictions first)")
    data       = np.load(npz_path)
    cls_probs  = data["cls_probs"]
    cls_labels = data["cls_labels"]

    usage_path_npz = out_dir / f"usage_{org_name}.npz"
    usage_path_json = out_dir / f"usage_{org_name}.json"
    usage_per_cond: dict = {}
    usage_stats: dict = {}
    if usage_path_npz.exists():
        u = np.load(usage_path_npz)
        if "stats_cond_ids" in u:
            usage_stats = {
                "cond_ids": u["stats_cond_ids"].astype(np.int32, copy=False),
                "n": u["stats_n"].astype(np.int64, copy=False),
                "sum_pred": u["stats_sum_pred"].astype(np.float64, copy=False),
                "sum_true": u["stats_sum_true"].astype(np.float64, copy=False),
                "sum_pred2": u["stats_sum_pred2"].astype(np.float64, copy=False),
                "sum_true2": u["stats_sum_true2"].astype(np.float64, copy=False),
                "sum_prod": u["stats_sum_prod"].astype(np.float64, copy=False),
            }
        if require_usage_arrays or not usage_stats:
            cond_ids = u["cond_ids"].astype(np.int32, copy=False)
            pred = u["pred"].astype(np.float32, copy=False)
            true = u["true"].astype(np.float32, copy=False)
            # "chrom:pos" per observation, parallel to cond_ids/pred/true (see
            # save_predictions) -- lets trajectory-correlation group observations
            # by site even when predictions were loaded from disk, not just
            # freshly generated in this process.
            chr_pos = u["chr_pos"] if "chr_pos" in u else None
            if cond_ids.size > 0:
                order = np.argsort(cond_ids, kind="stable")
                cond_sorted = cond_ids[order]
                pred_sorted = pred[order]
                true_sorted = true[order]
                chr_pos_sorted = chr_pos[order] if chr_pos is not None else None
                uniq, starts, counts = np.unique(cond_sorted, return_index=True, return_counts=True)
                for c, s, k in zip(uniq.tolist(), starts.tolist(), counts.tolist()):
                    entry = {
                        "pred": pred_sorted[s:s + k],
                        "true": true_sorted[s:s + k],
                    }
                    if chr_pos_sorted is not None:
                        entry["site_key"] = chr_pos_sorted[s:s + k]
                    usage_per_cond[int(c)] = entry
    elif usage_path_json.exists():
        with open(usage_path_json) as f:
            usage_per_cond = {int(k): v for k, v in json.load(f).items()}
    

    
    logging.getLogger("evaluate_splice").info(f"  Loaded predictions from {npz_path}")
    return cls_probs, cls_labels, usage_stats, usage_per_cond


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_metrics(org_name: str, cls_m: dict, usage_m: dict | None, logger: logging.Logger | None = None) -> None:
    sep = "=" * 62
    log_func = logger.info if logger else print
    log_func(sep)
    log_func(f"  {org_name.upper()} RESULTS")
    log_func(sep)
    
    # Only print classification metrics if cls_m is not empty
    if cls_m:
        log_func(f"  Positions evaluated : {cls_m['n_positions']:>12,}")
        log_func(f"  Positive rate       : {cls_m['positive_rate']:>12.4%}  (splice / all)")
        log_func(f"\n  Classification AUPRC")
        log_func(f"  {'Binary (splice vs background)':<38s} {cls_m['binary_auprc']:.4f}")
        log_func(f"  {'Mean per-class AUPRC':<38s} {cls_m['mean_splice_class_auprc']:.4f}")
        for name in SPLICE_CLASS_NAMES:
            if name in cls_m["per_class_auprc"]:
                auprc = cls_m["per_class_auprc"][name]
                n = cls_m["per_class_n_positives"][name]
                log_func(f"    {name:<36s} {auprc:.4f}  (n={n:,})")

    if usage_m and usage_m.get("usage_n_conditions_evaluated", 0) > 0:
        # Add newline before usage section only if we printed classification metrics
        prefix = "\n  " if cls_m else "  "
        log_func(
            f"{prefix}Usage Pearson r  (evaluated on "
            f"{usage_m['usage_n_conditions_evaluated']} / "
            f"{usage_m['usage_n_conditions_total']} conditions, "
            f"{usage_m['usage_n_observations']:,} observations)"
        )
        log_func(f"  {'Mean r':<38s} {usage_m['usage_mean_pearson_r']:.4f}")
        log_func(f"  {'Median r':<38s} {usage_m['usage_median_pearson_r']:.4f}")
    elif usage_m:
        prefix = "\n  " if cls_m else "  "
        log_func(f"{prefix}Usage: no valid conditions found (too few observations per condition)")


def print_usage_metrics(org_name: str, usage_m: dict, logger: logging.Logger | None = None) -> None:
    log_func = logger.info if logger else print
    log_func(f"\n{org_name} – Usage Prediction Metrics:")
    log_func(f"  Mean Pearson r (across conditions): {usage_m['usage_mean_pearson_r']:.4f}")
    log_func(f"  Median Pearson r (across conditions): {usage_m['usage_median_pearson_r']:.4f}")
    log_func(
        f"  Conditions evaluated: {usage_m['usage_n_conditions_evaluated']} / {usage_m['usage_n_conditions_total']}"
    )
    log_func(f"  Total observations: {usage_m['usage_n_observations']:,}")


def print_trajectory_metrics(org_name: str, traj_m: dict, logger: logging.Logger | None = None) -> None:
    log_func = logger.info if logger else print
    overall = traj_m.get("overall", {})
    log_func(f"\n{org_name} - Trajectory Pearson r (exc5-filtered, same gate as training):")
    log_func(
        f"  {'Overall':<15s} mean r={overall.get('mean_pearson_r', float('nan')):>7.4f}  "
        f"median r={overall.get('median_pearson_r', float('nan')):>7.4f}  "
        f"n={overall.get('n_sites_valid_r', 0):,}"
    )
    for tissue, m in sorted(traj_m.get("per_tissue", {}).items()):
        log_func(
            f"  {tissue:<15s} mean r={m['mean_pearson_r']:>7.4f}  "
            f"median r={m['median_pearson_r']:>7.4f}  "
            f"n={m['n_sites_valid_r']:,} (eligible {m['n_sites_eligible']:,}/{m['n_sites_total']:,})"
        )


def print_trajectory_magnitude_metrics(org_name: str, mag_m: dict, logger: logging.Logger | None = None) -> None:
    log_func = logger.info if logger else print
    overall = mag_m.get("overall", {})
    log_func(f"\n{org_name} - Trajectory Magnitude (exc5-filtered, same gate as training):")
    log_func(
        f"  {'Overall':<15s} rmse={overall.get('rmse', float('nan')):>7.4f}  "
        f"amplitude R2={overall.get('amplitude_r2', float('nan')):>7.4f}  "
        f"trajectory R2={overall.get('trajectory_r2', float('nan')):>7.4f}  "
        f"n={overall.get('n_sites_eligible', 0):,}"
    )
    for tissue, m in sorted(mag_m.get("per_tissue", {}).items()):
        log_func(
            f"  {tissue:<15s} rmse={m['rmse']:>7.4f}  "
            f"amplitude R2={m['amplitude_r2']:>7.4f}  "
            f"trajectory R2={m.get('trajectory_r2', float('nan')):>7.4f}  "
            f"n={m['n_sites_eligible']:,}/{m['n_sites_total']:,}"
        )


def print_tissue_contrast_metrics(org_name: str, tc_m: dict, logger: logging.Logger | None = None) -> None:
    log_func = logger.info if logger else print
    overall = tc_m.get("overall", {})
    log_func(f"\n{org_name} - Tissue Contrast (one-vs-rest marker sites, mirrors training tissue_contrast loss):")
    nan = float("nan")

    def line(name: str, m: dict) -> str:
        return (
            f"  {name:<15s} true_gap={m.get('mean_true_gap', nan):>7.4f}  "
            f"pred_gap={m.get('mean_pred_gap', nan):>7.4f}  "
            f"compression={m.get('compression_ratio', nan):>6.2f}  "
            f"rmse={m.get('rmse', nan):>7.4f}  "
            f"r={m.get('pearson_r', nan):>7.4f}  "
            f"rho={m.get('spearman_r', nan):>7.4f}  "
            f"sign_correct={m.get('sign_correct_frac', nan):>6.1%}  "
            f"n={m.get('n_sites_eligible', 0):,}  |  "
            f"all pairs r={m.get('all_pairs_pearson_r', nan):>7.4f}  "
            f"rho={m.get('all_pairs_spearman_r', nan):>7.4f}  "
            f"false_marker={m.get('false_marker_frac', nan):>6.1%}  "
            f"n={m.get('n_pairs', 0):,}"
        )

    log_func(line("Overall", overall))
    for tissue, m in sorted(tc_m.get("per_tissue", {}).items()):
        log_func(line(tissue, m))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -- Resolve checkpoint/config paths BEFORE touching the log file --------
    # setup_logging() opens eval.log with mode="w", which truncates it
    # immediately -- including any historical "Checkpoint   :"/"Data config  :"
    # lines list_prediction_dirs.sh relies on to rediscover this directory's
    # inputs later. Validating these cheap, side-effect-free paths first (and
    # sys.exit'ing via resolve_checkpoint/the checks below, same as before)
    # means a stale/moved path fails fast without destroying that history --
    # it's preserved for a future run once the path is fixed, rather than
    # being wiped by every failed attempt in between.
    if args.pretrained_ag1:
        if args.checkpoint:
            sys.exit("Give either --checkpoint or --pretrained-ag1, not both")
        pth_path = Path(os.path.expanduser(args.pretrained_ag1))
        if not pth_path.exists():
            sys.exit(f"Pre-trained weights not found: {pth_path}")
        if not args.ag1_usage_tracks or not Path(args.ag1_usage_tracks).exists():
            sys.exit("--pretrained-ag1 needs an existing --ag1-usage-tracks TSV")
        model_cfg_path = None
    else:
        if not args.checkpoint:
            sys.exit("--checkpoint is required (or --pretrained-ag1)")
        pth_path, default_cfg_path = resolve_checkpoint(args.checkpoint)
        model_cfg_path = Path(args.model_config) if args.model_config is not None else default_cfg_path
        if not model_cfg_path.exists():
            sys.exit(f"Model config not found: {model_cfg_path}")
    data_cfg_path = Path(args.data_config)
    if not data_cfg_path.exists():
        sys.exit(f"Data config not found: {data_cfg_path}")

    # -- Set up logging -------------------------------------------------------
    log_path = out_dir / "eval.log"
    logger = setup_logging(log_path)

    logger.info(f"=== evaluate_splice  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===")
    logger.info(f"Log: {log_path}")

    # -- Load model config ----------------------------------------------------
    if args.pretrained_ag1:
        model_cfg = ag1_model_config(data_cfg_path, Path(args.ag1_usage_tracks), out_dir)
        logger.info(f"Pre-trained  : {pth_path}")
        logger.info(f"AG1 usage tracks: {args.ag1_usage_tracks} -> "
                    f"{', '.join(f'{t} (+{p}/-{m})' for t, p, m in model_cfg['_ag1_tracks'])}")
    else:
        model_cfg = load_config(model_cfg_path, logger=logger)
        logger.info(f"Checkpoint   : {pth_path}")
        logger.info(f"Model config : {model_cfg_path}")
    # Private keys read by match_usage_conditions / match_cross_species_usage_conditions
    model_cfg["_eval_condition_match"] = args.condition_match
    if args.model_usage_dir:
        model_cfg["_eval_model_usage_dir"] = os.path.expanduser(args.model_usage_dir)
    logger.info(f"Condition match: {args.condition_match}")
    tc_min_conditions = (
        args.tissue_contrast_min_conditions
        if args.tissue_contrast_min_conditions is not None
        else int(model_cfg.get("tissue_contrast_min_conditions", 2))
    )
    if args.tissue_contrast:
        logger.info(f"Tissue contrast min conditions: {tc_min_conditions}")
    # Synthetic usage-0 targets for tissues where a site is unobserved: follow
    # the model's training setting unless overridden (old configs lack the key
    # and trained with the loader default, True).
    impute_unobserved = (
        args.impute_unobserved_tissues
        if args.impute_unobserved_tissues is not None
        else bool(model_cfg.get("impute_unobserved_tissues", True))
    )
    if args.observed_conditions_only:
        logger.info(f"Impute unobserved tissues as usage 0: {impute_unobserved}")

    # -- Load data config and resolve species --------------------------------
    species_specs = load_data_config(data_cfg_path, args.eval_species)
    logger.info(f"Data config  : {data_cfg_path}")
    logger.info(f"Eval species : {[s['name'] for s in species_specs]}")
    
    # Match each data species to model's organism_index by species name
    # If species not found, allow cross-species evaluation (use organism_index 0 for classification)
    for spec in species_specs:
        match_result = match_species_to_model(model_cfg, spec)
        if match_result is None:
            # Cross-species evaluation: species not in training data
            # Use organism_index 0 for classification head (species-agnostic)
            spec["organism_index"] = 0
            spec["cross_species"] = True
            
            # Collect trained species for info message
            model_species_list = []
            for ms in model_cfg.get('species_specs', []):
                species = extract_species_from_path(ms.get('annotation_parquet', ''))
                if species:
                    common_name = next((k for k, v in SPECIES_NAME_MAP.items() if v == species), species)
                    model_species_list.append(common_name)
            
            logger.info(
                f"  '{spec['name']}' not in model training data → cross-species evaluation"
            )
            logger.info(
                f"    Model trained on: {', '.join(model_species_list) if model_species_list else 'unknown'}"
            )
            logger.info(
                f"    Using organism_index 0 for classification (species-agnostic head)"
            )
            if spec.get("usage_parquet"):
                logger.info(
                    f"    Will match '{spec['name']}' usage conditions against all trained species"
                )
        else:
            # Same-species evaluation: direct match
            org_idx, model_spec = match_result
            spec["organism_index"] = org_idx
            spec["cross_species"] = False
            model_species = extract_species_from_path(model_spec['annotation_parquet'])
            logger.info(
                f"  Matched '{spec['name']}' → organism_index {org_idx} ({model_species})"
            )

    # Use test_bed from data config (default to val_bed if test_bed not present)
    bed_files = []
    for spec in species_specs:
        bed_file = spec.get("test_bed") or spec.get("val_bed")
        if not bed_file:
            sys.exit(f"Species '{spec['name']}' missing both 'test_bed' and 'val_bed' in data config")
        bed_files.append(bed_file)
    logger.info(f"BED files    : {bed_files}")

    def species_needs_inference(spec: dict) -> bool:
        """Return True when this species still needs inference in the current run."""
        if args.skip_predictions:
            return False
        if args.overwrite:
            return True
        org_idx = spec["organism_index"]
        org_name = spec.get("name", ORGANISM_NAMES.get(org_idx, f"organism_{org_idx}"))
        pred_npz = out_dir / f"predictions_{org_name}.npz"
        usage_json = out_dir / f"usage_{org_name}.json"
        usage_npz = out_dir / f"usage_{org_name}.npz"
        base_exists = pred_npz.exists() and (usage_json.exists() or usage_npz.exists())
        if not base_exists:
            return True
        # Base predictions exist. If cross-species-usage is requested for a same-species
        # eval (i.e. this species' head was trained), check whether the cross-species usage
        # files have been generated yet.
        if (
            args.cross_species_usage
            and not spec.get("cross_species", False)
            and spec.get("usage_parquet")
            and not args.skip_usage
        ):
            cross_files = list(out_dir.glob(f"usage_{org_name}_from_*.npz"))
            if not cross_files:
                return True  # Cross-species usage files not yet generated
        return False

    needs_inference = [species_needs_inference(spec) for spec in species_specs]

    device = torch.device(args.device)

    model_loaded = False
    gpu_released_after_inference = False
    if not args.skip_predictions and any(needs_inference):
        usage_heads: dict[int, nn.Module] = {}
        if args.pretrained_ag1:
            model, usage_heads = build_ag1_model(pth_path, model_cfg["_ag1_tracks"], device, logger)
        else:
            ckpt = torch.load(pth_path, map_location="cpu", weights_only=False)
            model = build_model(model_cfg, ckpt, device, logger=logger)

            # Extract usage heads from the built model (usage heads are now built in build_model)
            if model.splice_sites_usage_head is not None:
                for org_key, head in model.splice_sites_usage_head.items():
                    usage_heads[int(org_key)] = head
        
        model_loaded = True

        from torch.utils.data import DataLoader
        from alphagenome_pytorch.extensions.finetuning.splice_datasets import (
            SpliceSiteAnnotation,
            SpliceSiteDataset,
            SpliceSiteUsageIndex,
            collate_splice,
        )
    elif not args.skip_predictions:
        logger.info("All predictions already exist. Inference is not needed; skipping model/GPU initialization.")

    all_results: dict[str, dict] = {}

    # Trajectory correlation needs per-site raw pred/true arrays (to pair up
    # observations across a tissue's conditions) -- sufficient statistics alone
    # can't reconstruct which observations belong to the same site.
    need_usage_arrays = (not args.skip_plots) or args.trajectory_corr or args.tissue_contrast
    if args.skip_predictions and args.skip_plots and not args.trajectory_corr and not args.tissue_contrast:
        logger.info("Using stats-first loading mode: raw usage arrays are skipped for faster exact metrics.")


    import pandas as pd
    for i, (spec, bed_file) in enumerate(zip(species_specs, bed_files)):
        org_idx: int = spec["organism_index"]
        org_name: str = spec.get("name", ORGANISM_NAMES.get(org_idx, f"organism_{org_idx}"))

        logger.info(f"{'='*62}")
        logger.info(f"  {org_name.upper()}")
        logger.info(f"{'='*62}")

        # Check if predictions already exist
        pred_npz = out_dir / f"predictions_{org_name}.npz"
        usage_json = out_dir / f"usage_{org_name}.json"
        usage_npz = out_dir / f"usage_{org_name}.npz"
        _cross_species_missing = (
            args.cross_species_usage
            and not spec.get("cross_species", False)
            and spec.get("usage_parquet")
            and not args.skip_usage
            and not list(out_dir.glob(f"usage_{org_name}_from_*.npz"))
        )
        if (not args.overwrite and pred_npz.exists() and (usage_json.exists() or usage_npz.exists()) and not _cross_species_missing):
            logger.info(f"[{org_name}] Predictions already exist. Skipping generation (use --overwrite to force).")
            cls_probs, cls_labels, usage_stats, usage_per_cond = load_predictions(
                out_dir,
                org_name,
                require_usage_arrays=need_usage_arrays,
            )
            seq_len = model_cfg.get("sequence_length", 131_072)
            
            # Reconstruct usage_results from saved files
            usage_results: dict[str, tuple[dict, str]] = {}
            # Check for cross-species usage files (usage_{org_name}_from_*.npz)
            for usage_file in out_dir.glob(f"usage_{org_name}_from_*.npz"):
                suffix = usage_file.stem.replace(f"usage_{org_name}_", "")
                source_name = suffix.replace("from_", "")
                usage_results[suffix] = (load_usage_npz(usage_file), source_name)
            
            # If no cross-species files, use the standard usage file
            if not usage_results and usage_per_cond:
                usage_results[""] = (usage_per_cond, org_name)

        elif args.skip_predictions:
            logger.info(f"[{org_name}] Loading saved predictions …")
            cls_probs, cls_labels, usage_stats, usage_per_cond = load_predictions(
                out_dir,
                org_name,
                require_usage_arrays=need_usage_arrays,
            )
            seq_len = model_cfg.get("sequence_length", 131_072)
            
            # Reconstruct usage_results from saved files
            usage_results: dict[str, tuple[dict, str]] = {}
            # Check for cross-species usage files (usage_{org_name}_from_*.npz)
            for usage_file in out_dir.glob(f"usage_{org_name}_from_*.npz"):
                suffix = usage_file.stem.replace(f"usage_{org_name}_", "")
                source_name = suffix.replace("from_", "")
                usage_results[suffix] = (load_usage_npz(usage_file), source_name)
            
            # If no cross-species files, use the standard usage file
            if not usage_results and usage_per_cond:
                usage_results[""] = (usage_per_cond, org_name)
        else:
            # -- Dataset & loader --------------------------------------------
            seq_len = model_cfg.get("sequence_length", 131_072)
            
            logger.info(f"[{org_name}] Loading annotation from {spec['annotation_parquet']} …")
            annotation = SpliceSiteAnnotation(spec["annotation_parquet"])

            usage_index: SpliceSiteUsageIndex | None = None
            
            # For cross-species evaluation, we may have multiple usage heads to evaluate
            # Map: organism_index -> (condition_mapping, source_species_name)
            usage_head_configs: dict[int, tuple[dict[int, int], str]] = {}
            
            if spec.get("usage_parquet") and not args.skip_usage:
                logger.info(f"[{org_name}] Loading usage index from {spec['usage_parquet']} …")
                # usage.parquet is already in 0-based coordinates (verified by direct overlap with annotations)
                # Use usage_coord_base=0 to prevent incorrect -1 conversion.
                # Keep all conditions per observed site so unobserved site-condition pairs are treated as 0 usage.
                usage_index = SpliceSiteUsageIndex(
                    spec["usage_parquet"],
                    min_coverage=args.min_coverage,
                    usage_coord_base=0,
                    observed_conditions_only=args.observed_conditions_only,
                    impute_unobserved_tissues=impute_unobserved,
                )

                # Match conditions between model and data
                if spec.get("cross_species", False):
                    # Cross-species: match against all model species' usage heads
                    cross_species_mappings = match_cross_species_usage_conditions(
                        model_cfg, spec, logger=logger
                    )
                    
                    if cross_species_mappings:
                        # Evaluate with ALL usage heads that have overlapping conditions
                        for usage_org_idx, condition_mapping in cross_species_mappings.items():
                            # Get source species name
                            source_spec = next(
                                (s for s in model_cfg.get("species_specs", []) 
                                 if s["organism_index"] == usage_org_idx),
                                None
                            )
                            if source_spec:
                                source_species = extract_species_from_path(
                                    source_spec.get("annotation_parquet", "")
                                )
                                source_name = next(
                                    (k for k, v in SPECIES_NAME_MAP.items() if v == source_species),
                                    f"org{usage_org_idx}"
                                )
                                usage_head_configs[usage_org_idx] = (condition_mapping, source_name)
                                logger.info(
                                    f"[{org_name}] Will evaluate with {source_name} usage head "
                                    f"(organism_index {usage_org_idx}, {len(condition_mapping)} conditions)"
                                )
                    else:
                        logger.info(f"[{org_name}] No overlapping usage conditions found with any trained species")
                else:
                    # Same-species: first add the matching head
                    data_condition_indices, model_to_data_map = match_usage_conditions(
                        model_cfg, spec, logger=logger
                    )
                    
                    if model_to_data_map is not None:
                        # Invert mapping: we need data_idx -> model_idx for accumulation
                        condition_mapping = {v: k for k, v in model_to_data_map.items()}
                        usage_head_configs[org_idx] = (condition_mapping, org_name)
                        logger.info(
                            f"[{org_name}] Using condition mapping: "
                            f"{len(condition_mapping)} matched conditions"
                        )

                    if args.cross_species_usage or spec.get("cross_species", False):
                        # Also evaluate with all OTHER trained usage heads that have overlapping conditions
                        all_cross_mappings = match_cross_species_usage_conditions(
                            model_cfg, spec, logger=logger
                        )
                        for other_org_idx, other_cond_mapping in all_cross_mappings.items():
                            if other_org_idx == org_idx:
                                continue  # Already handled above
                            source_spec = next(
                                (s for s in model_cfg.get("species_specs", [])
                                if s["organism_index"] == other_org_idx),
                                None,
                            )
                            if source_spec:
                                source_species = extract_species_from_path(
                                    source_spec.get("annotation_parquet", "")
                                )
                                source_name = next(
                                    (k for k, v in SPECIES_NAME_MAP.items() if v == source_species),
                                    f"org{other_org_idx}",
                                )
                                usage_head_configs[other_org_idx] = (other_cond_mapping, source_name)
                                logger.info(
                                    f"[{org_name}] Will also evaluate with {source_name} usage head "
                                    f"(organism_index {other_org_idx}, {len(other_cond_mapping)} conditions)"
                                )

            logger.info(f"[{org_name}] Building dataset from {bed_file} …")
            dataset = SpliceSiteDataset(
                genome=spec["genome"],
                bed_file=bed_file,
                annotation=annotation,
                usage_index=usage_index,
                sequence_length=seq_len,
                organism_index=org_idx,
                max_sites=model_cfg.get("max_sites", 1024),
            )
            
            total_windows = len(dataset)
            
            # Random sampling if max_windows is specified
            sampled_bed_file = None
            if args.max_windows is not None and args.max_windows < total_windows:
                import random
                from torch.utils.data import Subset
                
                random.seed(args.seed)
                indices = random.sample(range(total_windows), args.max_windows)
                indices_sorted = sorted(indices)
                # Use sorted indices for Subset to maintain consistent ordering
                dataset = Subset(dataset, indices_sorted)
                logger.info(
                    f"[{org_name}] Randomly sampled {len(dataset):,} / {total_windows:,} windows "
                    f"(seed={args.seed})"
                )
                
                # Save a filtered BED with only the sampled windows
                # Build from actual dataset positions, not BED line indices
                # (some BED lines may have been skipped during dataset creation)
                sampled_bed_file = out_dir / f"sampled_windows_{org_name}.bed"
                with open(sampled_bed_file, "w") as fout:
                    for idx in indices_sorted:
                        chrom, win_start, win_end = dataset.dataset._positions[idx]
                        mask_start_rel, mask_end_rel = dataset.dataset._loss_masks[idx]
                        # Write BED format: chr, start, end, gene_id (placeholder), mask_start_rel, mask_end_rel
                        fout.write(f"{chrom}\t{win_start}\t{win_end}\t.\t{mask_start_rel}\t{mask_end_rel}\n")
                logger.info(f"[{org_name}] Saved sampled windows to {sampled_bed_file}")
            else:
                logger.info(f"[{org_name}] {total_windows:,} windows to evaluate")

            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                collate_fn=collate_splice,
            )

            # Chromosome name list from the dataset, for coordinate tracking / tidy Parquet output
            _ds = dataset.dataset if hasattr(dataset, "dataset") else dataset
            _chrom_names = getattr(_ds, "chrom_names", None)

            # -- Inference ---------------------------------------------------
            # One pass over the windows: classification predictions plus every
            # usage head configuration, all from the same trunk forward pass.
            run_usage = bool(usage_head_configs) and not args.skip_usage
            head_desc = (
                ", ".join(
                    f"{source_name} (organism_index {usage_org_idx})"
                    for usage_org_idx, (_, source_name) in usage_head_configs.items()
                )
                if run_usage else "none"
            )
            logger.info(
                f"[{org_name}] Running inference (classification + usage heads: {head_desc}) "
                f"in a single pass …"
            )
            cls_probs, cls_labels, usage_by_head, loss_mask_full, genomic_pos_full, chrom_idx_full = collect_predictions(
                model=model,
                usage_heads=usage_heads,
                loader=loader,
                device=device,
                usage_head_configs=(
                    {idx: cond_map for idx, (cond_map, _) in usage_head_configs.items()}
                    if run_usage else None
                ),
                collect_positions=_chrom_names is not None,
            )

            # Usage predictions (one per usage head configuration)
            usage_results: dict[str, tuple[dict, str]] = {}  # suffix -> (usage_per_cond, source_name)

            if run_usage:
                for usage_org_idx, (condition_mapping, source_name) in usage_head_configs.items():
                    usage_per_cond = usage_by_head[usage_org_idx]

                    # Create suffix for filenames:
                    # Use "from_{source_name}" whenever the head's organism_index differs
                    # from the eval species (including additional heads in same-species evals).
                    if usage_org_idx != org_idx or spec.get("cross_species", False):
                        suffix = f"from_{source_name}"
                    else:
                        suffix = ""
                    
                    usage_results[suffix] = (usage_per_cond, source_name)
            
            # Save predictions
            # Classification predictions (once, no usage)
            npz_kwargs: dict = dict(
                cls_probs=cls_probs.astype(np.float32),
                cls_labels=cls_labels.astype(np.int64),
            )
            # Also save loss_mask if it exists
            if loss_mask_full is not None:
                npz_kwargs["loss_mask"] = loss_mask_full
            if genomic_pos_full is not None and chrom_idx_full is not None:
                npz_kwargs["genomic_pos"] = genomic_pos_full
                npz_kwargs["chrom_idx"] = chrom_idx_full
                npz_kwargs["chrom_names"] = np.asarray(_chrom_names, dtype=object)
            cls_npz_path = out_dir / f"predictions_{org_name}.npz"
            np.savez_compressed(cls_npz_path, **npz_kwargs)
            logger.info(f"  Saved: {cls_npz_path}")

            # Tidy per-position classification Parquet, replacing the manual notebook step
            if genomic_pos_full is not None and chrom_idx_full is not None:
                cls_pq_path = out_dir / f"predictions_{org_name}.parquet"
                cls_df = build_classification_dataframe(
                    _chrom_names, chrom_idx_full, genomic_pos_full, cls_labels, cls_probs
                )
                cls_df.to_parquet(cls_pq_path, index=False)
                logger.info(f"  Saved: {cls_pq_path}")

            # Usage predictions (one file per usage head)
            if usage_results:
                idx_to_label = load_condition_labels(spec.get("usage_parquet"))

                for suffix, (usage_per_cond, source_name) in usage_results.items():
                    result_name = f"{org_name}_{suffix}" if suffix else org_name
                    usage_path = out_dir / f"usage_{result_name}.npz"

                    save_usage_npz(usage_path, usage_per_cond, chrom_names=_chrom_names)
                    logger.info(f"  Saved: {usage_path}")

                    # Tidy usage Parquet (Species/Chromosome/Position/SSE_true/SSE_pred/
                    # Condition_Name/Tissue/Timepoint), replacing the manual notebook step
                    if idx_to_label:
                        usage_df = build_usage_dataframe(
                            usage_per_cond, _chrom_names, org_name, idx_to_label
                        )
                        if usage_df is not None:
                            usage_pq_path = out_dir / f"usage_{result_name}.parquet"
                            usage_df.to_parquet(usage_pq_path, index=False)
                            logger.info(f"  Saved: {usage_pq_path}")

            usage_stats = {}

            # If there are no remaining species that still require inference,
            # free GPU model memory immediately before CPU metrics/plotting.
            if model_loaded and not any(needs_inference[i + 1:]) and not gpu_released_after_inference:
                logger.info("=" * 62)
                logger.info("Inference complete. Releasing GPU memory...")
                logger.info("=" * 62)

                model.cpu()
                del model
                for h in usage_heads.values():
                    h.cpu()
                del usage_heads
                model_loaded = False

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()

                logger.info("GPU memory released. Proceeding with metrics and plotting on CPU...")
                gpu_released_after_inference = True

        logger.info(f"{'='*62}")
        logger.info(f"  {org_name.upper()} - Metrics & Plotting")
        logger.info(f"{'='*62}")

        # -- Metrics ---------------------------------------------------------
        logger.info(f"[{org_name}] Computing metrics …")
        cls_m = compute_classification_metrics(cls_probs, cls_labels)
        
        # Compute usage metrics for each usage head variant
        usage_metrics_by_head: dict[str, dict] = {}
        per_tissue_by_head: dict[str, dict] = {}
        trajectory_metrics_by_head: dict[str, dict] = {}
        trajectory_magnitude_by_head: dict[str, dict] = {}
        tissue_contrast_by_head: dict[str, dict] = {}

        # Condition index -> "Tissue_Timepoint" label, needed for --trajectory-corr's/
        # --tissue-contrast's tissue grouping. Read directly from the data species'
        # own usage metadata regardless of which usage head produced the predictions
        # (usage_per_cond is always keyed by data condition index, never the source
        # head's own index).
        idx_to_label = (
            load_condition_labels(spec.get("usage_parquet"))
            if (args.trajectory_corr or args.tissue_contrast) else {}
        )

        if usage_results:
            for suffix, (usage_per_cond, source_name) in usage_results.items():
                result_key = suffix if suffix else "same_species"
                logger.info(
                    f"[{org_name}] Computing usage metrics for {source_name} head" +
                    (f" ({suffix})" if suffix else "")
                )
                usage_m = compute_usage_metrics(usage_per_cond) if usage_per_cond else None
                if usage_m:
                    usage_metrics_by_head[result_key] = usage_m
                    print_metrics(
                        f"{org_name} ({source_name} head)" if suffix else org_name,
                        cls_m if not suffix else {},  # Only print classification once
                        usage_m,
                        logger=logger
                    )

                if args.trajectory_corr and usage_per_cond and idx_to_label:
                    traj_m = compute_trajectory_correlation(
                        usage_per_cond, idx_to_label,
                        min_tp=args.traj_min_timepoints,
                        exc_floor=args.traj_exc_floor,
                    )
                    trajectory_metrics_by_head[result_key] = traj_m
                    print_trajectory_metrics(
                        f"{org_name} ({source_name} head)" if suffix else org_name,
                        traj_m, logger=logger,
                    )

                    mag_m = compute_trajectory_magnitude(
                        usage_per_cond, idx_to_label,
                        min_tp=args.traj_min_timepoints,
                        exc_floor=args.traj_exc_floor,
                    )
                    trajectory_magnitude_by_head[result_key] = mag_m
                    print_trajectory_magnitude_metrics(
                        f"{org_name} ({source_name} head)" if suffix else org_name,
                        mag_m, logger=logger,
                    )

                if args.tissue_contrast and usage_per_cond and idx_to_label:
                    tc_m = compute_tissue_contrast(
                        usage_per_cond, idx_to_label,
                        marker_floor=args.tissue_contrast_marker_floor,
                        min_conditions=tc_min_conditions,
                    )
                    tissue_contrast_by_head[result_key] = tc_m
                    print_tissue_contrast_metrics(
                        f"{org_name} ({source_name} head)" if suffix else org_name,
                        tc_m, logger=logger,
                    )

                # Plots for this usage head
                if not args.skip_plots and usage_per_cond:
                    plot_suffix = f"_{suffix}" if suffix else ""
                    logger.info(
                        f"[{org_name}] Generating plots for {source_name} head" +
                        (f" ({suffix})" if suffix else "")
                    )
                    
                    # Only plot classification PR curve once
                    if not suffix or len(usage_results) == 1:
                        plot_pr_curves(
                            cls_probs, cls_labels, org_name,
                            out_dir / f"pr_curve_{org_name}.png"
                        )
                    
                    # Usage plots for each head
                    plot_usage_density(
                        usage_per_cond, f"{org_name} ({source_name})",
                        out_dir / f"usage_density_{org_name}{plot_suffix}.png"
                    )
                    
                    # Per-tissue metrics and plots
                    if args.per_tissue and spec.get("usage_parquet"):
                        usage_metadata_path = Path(spec["usage_parquet"]).with_suffix(".json")
                        per_tissue_metrics = plot_usage_correlation_by_tissue(
                            usage_per_cond, usage_metadata_path, out_dir,
                            f"{org_name}{plot_suffix}"
                        )
                        if per_tissue_metrics:
                            per_tissue_by_head[result_key] = per_tissue_metrics
        
        # Build results structure
        all_results[org_name] = {**cls_m}
        
        # Add usage metrics
        if len(usage_metrics_by_head) == 1:
            # Single usage head - add directly for backward compatibility
            single_metrics = next(iter(usage_metrics_by_head.values()))
            all_results[org_name].update(single_metrics)
            
            if per_tissue_by_head:
                all_results[org_name]["per_tissue_usage"] = next(iter(per_tissue_by_head.values()))
            if trajectory_metrics_by_head:
                all_results[org_name]["trajectory_correlation"] = next(iter(trajectory_metrics_by_head.values()))
            if trajectory_magnitude_by_head:
                all_results[org_name]["trajectory_magnitude"] = next(iter(trajectory_magnitude_by_head.values()))
            if tissue_contrast_by_head:
                all_results[org_name]["tissue_contrast"] = next(iter(tissue_contrast_by_head.values()))
        elif len(usage_metrics_by_head) > 1:
            # Multiple usage heads - nest under "usage_by_head"
            all_results[org_name]["usage_by_head"] = usage_metrics_by_head

            if per_tissue_by_head:
                all_results[org_name]["per_tissue_by_head"] = per_tissue_by_head
            if trajectory_metrics_by_head:
                all_results[org_name]["trajectory_correlation_by_head"] = trajectory_metrics_by_head
            if trajectory_magnitude_by_head:
                all_results[org_name]["trajectory_magnitude_by_head"] = trajectory_magnitude_by_head
            if tissue_contrast_by_head:
                all_results[org_name]["tissue_contrast_by_head"] = tissue_contrast_by_head

        del cls_probs, cls_labels, usage_results, usage_stats

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -- Release GPU memory after all species are processed ------------------
    if not args.skip_predictions and model_loaded:
        logger.info("="*62)
        logger.info("Species-by-species evaluation complete. Releasing GPU memory...")
        logger.info("="*62)

        model.cpu()
        del model
        for h in usage_heads.values():
            h.cpu()
        del usage_heads
        model_loaded = False

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        logger.info("GPU memory released.")

    # -- Multi-species macro-average -----------------------------------------
    if len(species_specs) > 1:
        keys_to_avg = [
            "binary_auprc", "mean_splice_class_auprc",
            "usage_pearson_r", "usage_mean_pearson_r", "usage_median_pearson_r",
        ]
        logger.info(f"{'='*62}")
        logger.info("  MACRO-AVERAGE ACROSS SPECIES")
        logger.info(f"{'='*62}")
        for k in keys_to_avg:
            vals = [v[k] for v in all_results.values()
                    if k in v and not np.isnan(v.get(k, float("nan")))]
            if vals:
                logger.info(f"  {k:<38s} {np.mean(vals):.4f}")

    # -- Save JSON -------------------------------------------------------------
    # Merge onto any existing metrics.json rather than overwriting it outright:
    # a run invoked with only one of --trajectory-corr/--tissue-contrast (as the
    # backfill_*.sh scripts each do, to recompute one metric family without
    # rerunning the other) only populates that family's key in all_results --
    # dumping all_results alone would silently delete whatever metric family a
    # previous run had already computed and this one didn't touch. --overwrite
    # still governs whether *this run's own* keys get fresh values (vs. reusing
    # cached predictions/metrics, checked earlier); it doesn't mean "discard
    # every key this invocation didn't itself recompute".
    out_path = out_dir / "metrics.json"
    existing_results: dict[str, dict] = {}
    if out_path.exists():
        try:
            with open(out_path) as f:
                existing_results = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Could not read existing {out_path} to merge ({e}); overwriting it.")
            existing_results = {}
    for org_name, org_results in all_results.items():
        existing_results[org_name] = {**existing_results.get(org_name, {}), **org_results}
    with open(out_path, "w") as f:
        json.dump(existing_results, f, indent=2, default=lambda x: None)

    logger.info(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
