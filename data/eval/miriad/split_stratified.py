"""
split_stratified.py

Splits miriadmcqa_with_golds.json into dev (20%) and test (80%) sets
using stratified sampling by the correct answer label (A/B/C/D).

Outputs:
    dev/miriadmcqa_with_golds_dev.json
    test/miriadmcqa_with_golds_test.json
"""

import json
import os
import random
from collections import defaultdict

# ── Config ─────────────────────────────────────────────────────────────────────
SEED = 42
DEV_RATIO = 0.2

INPUT_FILE = os.path.join(os.path.dirname(__file__), "miriadmcqa_with_golds.json")
DEV_DIR    = os.path.join(os.path.dirname(__file__), "dev")
TEST_DIR   = os.path.join(os.path.dirname(__file__), "test")
DEV_FILE   = os.path.join(DEV_DIR,  "miriadmcqa_with_golds_dev.json")
TEST_FILE  = os.path.join(TEST_DIR, "miriadmcqa_with_golds_test.json")
# ───────────────────────────────────────────────────────────────────────────────


def stratified_split(items: list[dict], stratify_key: str, dev_ratio: float, seed: int):
    """
    Splits `items` into (dev, test) using stratified sampling.

    Args:
        items:         List of dataset samples.
        stratify_key:  Key whose value is used as the stratum label.
        dev_ratio:     Fraction of each stratum assigned to dev.
        seed:          Random seed for reproducibility.

    Returns:
        Tuple (dev_items, test_items).
    """
    rng = random.Random(seed)

    # Group indices by stratum
    strata: dict[str, list[int]] = defaultdict(list)
    for idx, item in enumerate(items):
        strata[item[stratify_key]].append(idx)

    dev_indices, test_indices = [], []

    for label, indices in sorted(strata.items()):  # sorted for determinism
        shuffled = indices[:]
        rng.shuffle(shuffled)

        n_dev = round(len(shuffled) * dev_ratio)
        dev_indices.extend(shuffled[:n_dev])
        test_indices.extend(shuffled[n_dev:])

        print(f"  Stratum '{label}': {len(shuffled)} total → {n_dev} dev, {len(shuffled) - n_dev} test")

    dev_items  = [items[i] for i in sorted(dev_indices)]
    test_items = [items[i] for i in sorted(test_indices)]

    return dev_items, test_items


def main():
    # Load
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} samples from {INPUT_FILE}")

    # Split
    print(f"\nStratified split (seed={SEED}, dev_ratio={DEV_RATIO}):")
    dev_data, test_data = stratified_split(data, stratify_key="answer", dev_ratio=DEV_RATIO, seed=SEED)

    print(f"\nResult: {len(dev_data)} dev / {len(test_data)} test")

    # Save
    os.makedirs(DEV_DIR,  exist_ok=True)
    os.makedirs(TEST_DIR, exist_ok=True)

    with open(DEV_FILE, "w", encoding="utf-8") as f:
        json.dump(dev_data, f, ensure_ascii=False, indent=2)
    print(f"Dev  → {DEV_FILE}")

    with open(TEST_FILE, "w", encoding="utf-8") as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)
    print(f"Test → {TEST_FILE}")


if __name__ == "__main__":
    main()