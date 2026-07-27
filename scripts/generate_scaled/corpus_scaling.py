import json
import random
import numpy as np
from pathlib import Path
from collections import defaultdict
from src.utils.setup_logging import setup_logger

logger = setup_logger()


def compute_tier_totals(num_golds: int, total_docs: int, n_tiers: int) -> list[int]:
    """
    Compute n_tiers target total sizes (golds + noise) evenly spaced
    in log scale between factor=1 (control) and factor=max (large/full).

    Returns a list of n_tiers integers, each representing total doc count.
    """
    max_factor = total_docs / num_golds
    factors = np.logspace(0, np.log10(max_factor), n_tiers)
    totals = [int(round(f * num_golds)) for f in factors]
    totals = [max(num_golds, min(t, total_docs)) for t in totals]
    return totals


def scan_corpus(source_files: list[Path], target_ids: set[str], id_fields: list[str]) -> tuple[list[str], list[tuple]]:
    """
    Single pass over source files.
    Returns:
        gold_docs_content: list of sanitized gold lines
        noise_indices: list of (file_path, line_index) for non-gold lines
    """
    gold_docs_content = []
    noise_indices = []

    for file_path in source_files:
        with open(file_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                is_gold = False
                if any(f'"{field}"' in line for field in id_fields):
                    try:
                        doc = json.loads(line)
                        doc_id = None
                        for field in id_fields:
                            val = doc.get(field)
                            if val is not None:
                                doc_id = str(val).strip()
                                break
                        if doc_id and doc_id in target_ids:
                            gold_docs_content.append(line.strip() + "\n")
                            is_gold = True
                    except json.JSONDecodeError:
                        pass
                if not is_gold:
                    noise_indices.append((file_path, i))

    return gold_docs_content, noise_indices


def distribute_noise(
    source_files: list[Path],
    noise_map: dict,
    noise_needed: dict[str, int],
    output_handles: dict,
):
    """
    Single pass over source files to distribute noise docs into tier output handles.
    noise_map: {file_path: {line_index: rank}}
    noise_needed: {tier_name: n_noise_docs}
    output_handles: {tier_name: file_handle}
    """
    for file_path in source_files:
        if file_path not in noise_map:
            continue
        file_targets = noise_map[file_path]
        with open(file_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i in file_targets:
                    rank = file_targets[i]
                    sanitized = line.strip() + "\n"
                    for tier_name, needed in noise_needed.items():
                        if rank < needed:
                            output_handles[tier_name].write(sanitized)


def build_noise_map(noise_indices: list[tuple], max_noise: int) -> tuple[dict, list[tuple]]:
    """
    Shuffle and select up to max_noise noise docs.
    Returns noise_map {file_path: {line_index: rank}} and selected_noise list.
    """
    random.shuffle(noise_indices)
    selected_noise = noise_indices[:max_noise]
    noise_map = defaultdict(dict)
    for rank, (f_path, l_idx) in enumerate(selected_noise):
        noise_map[f_path][l_idx] = rank
    return noise_map, selected_noise


def log_tier_summary(tier_names: list[str], tier_totals: list[int], num_golds: int):
    logger.info("Computed tier sizes:")
    logger.info(f"  {'TIER':<10} | {'FACTOR':>8} | {'GOLDS':>6} | {'NOISE':>10} | {'TOTAL':>10}")
    logger.info("  " + "-" * 55)
    for name, total in zip(tier_names, tier_totals):
        noise = total - num_golds
        factor = total / num_golds
        logger.info(f"  {name:<10} | {factor:>8.1f}x | {num_golds:>6} | {noise:>10} | {total:>10}")


def save_factors(factors: dict[str, float], output_path: Path):
    """Save tier factors to a JSON file for reuse across corpora."""
    with open(output_path, "w") as f:
        json.dump(factors, f, indent=2)
    logger.info(f"Factors saved to {output_path}")


def load_factors(factors_path: Path) -> dict[str, float]:
    """Load tier factors from a previously saved JSON file."""
    with open(factors_path, "r") as f:
        factors = json.load(f)
    logger.info(f"Factors loaded from {factors_path}: {factors}")
    return factors