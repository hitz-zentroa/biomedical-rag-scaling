#!/usr/bin/env python3
"""
Export corpus-scale ID manifests for reproducibility.

Each output file contains the source-document IDs used in one corpus scale.
For PubMed, source documents are identified by PMID.
For MIRIAD, source passages are identified by evidence_id / MD5 ID.

Outputs are written to:
data/rag/metadata/corpus_scales/
"""

import argparse
import gzip
import json
from pathlib import Path


PUBMED_INPUTS = {
    "control": "data/rag/corpora/pubmed_control/chunked/corpus.jsonl",
    "tiny": "data/rag/corpora/pubmed_tiny/chunked/corpus.jsonl",
    "small": "data/rag/corpora/pubmed_small/chunked/corpus.jsonl",
    "medium": "data/rag/corpora/pubmed_medium/chunked/corpus.jsonl",
    "large": "data/rag/corpora/pubmed_large/chunked/corpus.jsonl",
    "full": "data/rag/corpora/pubmed_full/chunked/corpus.jsonl",
}

MIRIAD_INPUTS = {
    "control": "data/rag/corpora/miriad_control_fulltext/chunked/corpus.jsonl",
    "tiny": "data/rag/corpora/miriad_tiny_fulltext/chunked/corpus.jsonl",
    "small": "data/rag/corpora/miriad_small_fulltext/chunked/corpus.jsonl",
    "medium": "data/rag/corpora/miriad_medium_fulltext/chunked/corpus.jsonl",
    "large": "data/rag/corpora/miriad_large_fulltext/chunked/corpus.jsonl",
}


def read_unique_ids(jsonl_path: Path, id_getter, corpus_name: str) -> list[str]:
    if not jsonl_path.exists():
        raise FileNotFoundError(f"{corpus_name} input file not found: {jsonl_path}")

    print(f"[read] {corpus_name}: {jsonl_path}", flush=True)

    seen = set()
    ids = []
    total_rows = 0
    duplicate_ids = 0
    missing_ids = 0

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            total_rows += 1

            if total_rows % 1_000_000 == 0:
                print(
                    f"[{corpus_name}] rows={total_rows:,} "
                    f"unique={len(ids):,} duplicates={duplicate_ids:,}",
                    flush=True,
                )

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {jsonl_path} at line {line_number}: {exc}"
                ) from exc

            doc_id = id_getter(record)

            if doc_id is None or str(doc_id).strip() == "":
                missing_ids += 1
                continue

            doc_id = str(doc_id).strip()

            if doc_id in seen:
                duplicate_ids += 1
                continue

            seen.add(doc_id)
            ids.append(doc_id)

    print(f"[{corpus_name}] rows:       {total_rows:,}", flush=True)
    print(f"[{corpus_name}] unique IDs: {len(ids):,}", flush=True)
    print(f"[{corpus_name}] duplicates: {duplicate_ids:,}", flush=True)
    print(f"[{corpus_name}] missing:    {missing_ids:,}", flush=True)

    return ids


def write_gzip_lines(ids: list[str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(output_path, "wt", encoding="utf-8") as f:
        for doc_id in ids:
            f.write(doc_id + "\n")

    print(f"[write] {output_path} ({len(ids):,} IDs)", flush=True)


def write_scales_yaml(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "pubmed:",
        "  source: pubmed",
        "  id_type: PMID",
        "  nested: true",
        "  manifests:",
    ]

    for scale in PUBMED_INPUTS:
        lines.append(f"    {scale}: pubmed_{scale}_pmids.txt.gz")

    lines.extend(
        [
            "",
            "miriad:",
            "  source: miriad/miriad-4.4M",
            "  source_text_column: passage_text",
            "  id_type: md5(passage_text.strip())",
            "  deduplication: exact match on passage_text.strip()",
            "  nested: true",
            "  manifests:",
        ]
    )

    for scale in MIRIAD_INPUTS:
        lines.append(f"    {scale}: miriad_{scale}_md5_ids.txt.gz")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {output_path}", flush=True)


def export_manifest(
    root: Path,
    input_relpath: str,
    output_path: Path,
    id_getter,
    corpus_name: str,
    overwrite: bool,
) -> None:
    if output_path.exists() and not overwrite:
        print(f"[skip] {output_path} already exists", flush=True)
        return

    ids = read_unique_ids(root / input_relpath, id_getter, corpus_name)
    write_gzip_lines(ids, output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export per-scale PubMed and MIRIAD ID manifests."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project root directory. Defaults to the parent of scripts/.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing manifest files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()

    output_dir = root / "data/rag/metadata/corpus_scales"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[root] {root}", flush=True)

    for scale, input_relpath in PUBMED_INPUTS.items():
        export_manifest(
            root=root,
            input_relpath=input_relpath,
            output_path=output_dir / f"pubmed_{scale}_pmids.txt.gz",
            id_getter=lambda record: record.get("PMID"),
            corpus_name=f"PubMed {scale}",
            overwrite=args.overwrite,
        )

    for scale, input_relpath in MIRIAD_INPUTS.items():
        export_manifest(
            root=root,
            input_relpath=input_relpath,
            output_path=output_dir / f"miriad_{scale}_md5_ids.txt.gz",
            id_getter=lambda record: record.get("evidence_id", record.get("id")),
            corpus_name=f"MIRIAD {scale}",
            overwrite=args.overwrite,
        )

    write_scales_yaml(output_dir / "scales.yaml")

    print("\nDone.")
    print(f"Corpus-scale metadata written to: {output_dir}")


if __name__ == "__main__":
    main()