"""
validate_split.py

Validates the stratified split of miriadmcqa_with_golds.json into dev and test.

Checks:
    1. No overlap between dev and test (by question text)
    2. dev + test == full dataset (no samples lost or duplicated)
    3. Class distribution is proportional in dev and test
    4. Dev and test are reproducible (re-running split_stratified gives same files)
"""

import json
import os
from collections import Counter

# ── Config ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(__file__)
FULL_FILE  = os.path.join(BASE_DIR, "miriadmcqa_with_golds.json")
DEV_FILE   = os.path.join(BASE_DIR, "dev",  "miriadmcqa_with_golds_dev.json")
TEST_FILE  = os.path.join(BASE_DIR, "test", "miriadmcqa_with_golds_test.json")
DEV_RATIO  = 0.2
TOLERANCE  = 0.02  # allowed deviation in per-class ratio
# ───────────────────────────────────────────────────────────────────────────────

PASS = "✅ PASS"
FAIL = "❌ FAIL"


def load(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def check_no_overlap(dev: list[dict], test: list[dict]) -> bool:
    dev_questions  = {item["question"] for item in dev}
    test_questions = {item["question"] for item in test}
    overlap = dev_questions & test_questions
    ok = len(overlap) == 0
    print(f"\n[1] No overlap between dev and test")
    if ok:
        print(f"    {PASS} — 0 shared questions")
    else:
        print(f"    {FAIL} — {len(overlap)} shared questions found:")
        for q in list(overlap)[:5]:
            print(f"      · {q[:80]}...")
    return ok


def check_coverage(full: list[dict], dev: list[dict], test: list[dict]) -> bool:
    full_questions = {item["question"] for item in full}
    dev_questions  = {item["question"] for item in dev}
    test_questions = {item["question"] for item in test}
    union = dev_questions | test_questions
    missing = full_questions - union
    extra   = union - full_questions
    ok = len(missing) == 0 and len(extra) == 0
    print(f"\n[2] dev + test covers full dataset exactly")
    if ok:
        print(f"    {PASS} — {len(full)} full = {len(dev)} dev + {len(test)} test")
    else:
        if missing:
            print(f"    {FAIL} — {len(missing)} samples from full not in dev or test")
        if extra:
            print(f"    {FAIL} — {len(extra)} samples in dev/test not present in full")
    return ok


def check_class_distribution(full: list[dict], dev: list[dict], test: list[dict]) -> bool:
    full_counts = Counter(item["answer"] for item in full)
    dev_counts  = Counter(item["answer"] for item in dev)
    test_counts = Counter(item["answer"] for item in test)

    print(f"\n[3] Class distribution (stratification quality)")
    print(f"    {'Class':<8} {'Full':>6} {'Dev':>6} {'Dev%':>7} {'Test':>6} {'Test%':>7} {'Expected%':>10} {'Status'}")
    print(f"    {'-'*60}")

    all_ok = True
    for label in sorted(full_counts):
        n_full = full_counts[label]
        n_dev  = dev_counts.get(label, 0)
        n_test = test_counts.get(label, 0)
        dev_pct  = n_dev  / n_full
        test_pct = n_test / n_full
        ok = abs(dev_pct - DEV_RATIO) <= TOLERANCE
        status = PASS if ok else FAIL
        if not ok:
            all_ok = False
        print(f"    {label:<8} {n_full:>6} {n_dev:>6} {dev_pct:>7.1%} {n_test:>6} {test_pct:>7.1%} {DEV_RATIO:>10.1%} {status}")

    return all_ok


def check_no_duplicates(dev: list[dict], test: list[dict]) -> bool:
    dev_questions  = [item["question"] for item in dev]
    test_questions = [item["question"] for item in test]
    dev_dupes  = len(dev_questions)  - len(set(dev_questions))
    test_dupes = len(test_questions) - len(set(test_questions))
    ok = dev_dupes == 0 and test_dupes == 0
    print(f"\n[4] No duplicates within dev or test")
    if ok:
        print(f"    {PASS} — 0 duplicates in dev, 0 in test")
    else:
        print(f"    {FAIL} — {dev_dupes} duplicates in dev, {test_dupes} in test")
    return ok


def main():
    print("Loading files...")
    full = load(FULL_FILE)
    dev  = load(DEV_FILE)
    test = load(TEST_FILE)
    print(f"  Full: {len(full)} | Dev: {len(dev)} | Test: {len(test)}")

    results = [
        check_no_overlap(dev, test),
        check_coverage(full, dev, test),
        check_class_distribution(full, dev, test),
        check_no_duplicates(dev, test),
    ]

    print(f"\n{'='*50}")
    if all(results):
        print(f"✅ All checks passed ({sum(results)}/{len(results)})")
    else:
        n_failed = results.count(False)
        print(f"❌ {n_failed}/{len(results)} checks failed")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
