"""
convert_mirage.py
-----------------
Converts MIRAGE benchmark.json to the target format.

Usage:
    python convert_mirage.py                           # uses benchmark.json in the current directory
    python convert_mirage.py --input path/benchmark.json --output path/output
"""

import json
import os
import argparse


def convert_entry(entry: dict) -> dict:
    """
    Transforms a single entry from the MIRAGE format to the target format.

    Input:
        {
            "question": "...",
            "options": {"A": "...", "B": "...", "C": "...", "D": "..."},
            "answer": "B"
        }

    Output:
        {
            "question": "...",
            "choices": ["A. ...", "B. ...", "C. ...", "D. ..."],
            "answer": "B",
            "evidence_ids": [],
            "reference_answer": "<full text of the correct option>"
        }
    """
    options = entry["options"]
    answer_key = entry["answer"]

    # Build choices with prefix "A. ", "B. ", etc., sorted by key
    choices = [f"{k}. {v}" for k, v in sorted(options.items())]

    # reference_answer is the full text of the correct option
    reference_answer = options.get(answer_key, "")

    return {
        "question": entry["question"],
        "choices": choices,
        "answer": answer_key,
        "evidence_ids": [],
        "reference_answer": reference_answer,
    }


def process_benchmark(input_path: str, output_dir: str) -> None:
    print(f"Reading: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        benchmark = json.load(f)

    os.makedirs(output_dir, exist_ok=True)

    for dataset_name, questions in benchmark.items():
        # Create the dataset folder if it does not exist
        dataset_dir = os.path.join(output_dir, dataset_name)
        os.makedirs(dataset_dir, exist_ok=True)

        converted = []
        for qid, entry in questions.items():
            try:
                converted.append(convert_entry(entry))
            except KeyError as e:
                print(f"  [WARNING] {dataset_name}/{qid} — missing field: {e}, skipping entry.")

        output_path = os.path.join(dataset_dir, f"{dataset_name}.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(converted, f, ensure_ascii=False, indent=2)

        print(f"  [{dataset_name}] {len(converted)} questions → {output_path}")

    print("\nConversion complete.")


def main():
    parser = argparse.ArgumentParser(description="Converts MIRAGE benchmark.json to the target format.")
    parser.add_argument(
        "--input",
        default="benchmark.json",
        help="Path to the input benchmark.json (default: benchmark.json)",
    )
    parser.add_argument(
        "--output",
        default=".",
        help="Root directory where dataset folders will be created (default: current directory)",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"Error: file '{args.input}' not found.")
        raise SystemExit(1)

    process_benchmark(args.input, args.output)


if __name__ == "__main__":
    main()