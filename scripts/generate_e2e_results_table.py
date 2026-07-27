"""
generate_latex_table.py
-----------------------
Generates a LaTeX table and/or CSV from results.json files.

Output saved to:
    <project_root>/reports/generator/<dataset>/table_phase3.tex
    <project_root>/reports/generator/<dataset>/table_phase3.csv

Usage (place in scripts/):
    python scripts/generate_latex_table.py                        # all datasets, both formats
    python scripts/generate_latex_table.py --dataset MedAESMCQA  # single dataset
    python scripts/generate_latex_table.py --format csv           # CSV only
    python scripts/generate_latex_table.py --format latex         # LaTeX only
    python scripts/generate_latex_table.py --format both          # default
"""

import argparse
import csv
import json
from pathlib import Path

# ==========================================================
# CONFIGURATION
# ==========================================================
SCALE_ORDER = ["control", "tiny", "small", "medium", "large", "full"]
SCALE_DISPLAY = {s: s.capitalize() for s in SCALE_ORDER}

GRANULARITY_MAP = {
    "abstracts": "Abstract",
    "fulltext":  "Full-text",
    "treerag":   "TreeRAG",
}

RETRIEVER = "Qwen_Qwen3-Embedding-8B"

CSV_COLUMNS = [
    "generator",
    "scale",
    "llm_only",
    "rag_abstract",
    "rag_fulltext",
    "rag_treerag",
    "oracle",
]


# ==========================================================
# HELPERS
# ==========================================================
def read_accuracy(path: Path) -> str:
    if not path.exists():
        return "--"

    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return f"{float(data['accuracy']) * 100:.1f}"

    except Exception as e:
        print(f"    [warn] {path}: {e}")
        return "?"


def parse_corpus_dir(dirname: str):
    """
    Extracts (scale, granularity) from a corpus directory name,
    ignoring whatever prefix comes before (pubmed, miriad, etc.).

    Examples:
        pubmed_tiny_abstracts   → ('tiny',    'abstracts')
        miriad_control_treerag  → ('control', 'treerag')
        pubmed_full_fulltext    → ('full',     'fulltext')
    """
    parts = dirname.split("_")

    for i, part in enumerate(parts):
        if part in SCALE_ORDER:
            gran = "_".join(parts[i + 1:])
            if gran in GRANULARITY_MAP:
                return part, gran

    return None, None


def is_valid_oracle_corpus(dataset: str, corpus_dirname: str) -> bool:
    """
    Dataset-specific oracle/gold convention.

    MIRIAD uses fulltext as gold.
    PubMed / MedAES-style datasets use abstracts as gold.
    """
    dataset_lower = dataset.lower()
    corpus_lower = corpus_dirname.lower()

    # MIRIAD: discard abstract oracle candidates.
    if "miriad" in dataset_lower and "abstract" in corpus_lower:
        return False

    # PubMed / MedAES: discard fulltext oracle candidates.
    if (
        ("pubmed" in dataset_lower or "medaes" in dataset_lower)
        and "fulltext" in corpus_lower
    ):
        return False

    return True


def read_oracle_accuracy(model_dir: Path, dataset: str) -> str:
    """
    Reads the oracle / upper-bound accuracy using dataset-specific rules.

    Expected common structures:
        model_dir/upper_bound/<corpus_dir>/results.json
        model_dir/upper_bound/<corpus_dir>/<subfolder>/results.json

    Also supports:
        model_dir/gold/<corpus_dir>/results.json
        model_dir/gold/<corpus_dir>/<subfolder>/results.json

    For MIRIAD, abstract oracle candidates are skipped.
    For PubMed / MedAES, fulltext oracle candidates are skipped.
    """
    oracle_files: list[Path] = []

    for oracle_root_name in ["upper_bound", "gold"]:
        oracle_root = model_dir / oracle_root_name

        if not oracle_root.exists():
            continue

        for json_path in sorted(oracle_root.rglob("results.json")):
            try:
                parts = json_path.relative_to(model_dir).parts

                if len(parts) < 3:
                    print(f"    [skip] unexpected {oracle_root_name} structure: {json_path}")
                    continue

                # Example:
                #   upper_bound/miriad_full_fulltext/results.json
                #   upper_bound/pubmed_full_abstracts/results.json
                #
                # parts[0] = upper_bound / gold
                # parts[1] = corpus directory
                corpus_dirname = parts[1]

                if not is_valid_oracle_corpus(dataset, corpus_dirname):
                    print(f"    [skip] oracle corpus not valid for dataset: {corpus_dirname}")
                    continue

                oracle_files.append(json_path)

            except Exception as e:
                print(f"    [warn] could not inspect oracle path {json_path}: {e}")

    if not oracle_files:
        print(f"    [warn] no valid oracle/gold results.json found under: {model_dir}")
        return "--"

    if len(oracle_files) > 1:
        print(
            f"    [warn] multiple valid oracle/gold results.json under {model_dir}, "
            f"using: {oracle_files[0]}"
        )

    print(f"    oracle source = {oracle_files[0].relative_to(model_dir)}")
    return read_accuracy(oracle_files[0])


# ==========================================================
# DATA COLLECTION
# ==========================================================
def collect(generator_root: Path, dataset: str) -> dict:
    data = {}

    model_dirs = sorted([d for d in generator_root.iterdir() if d.is_dir()])

    if not model_dirs:
        print(f"  [skip] No model directories found under: {generator_root}")
        return data

    for model_dir in model_dirs:
        m = model_dir.name
        data[m] = {}

        data[m]["llm_only"] = read_accuracy(
            model_dir / "llm_only" / "results.json"
        )

        data[m]["oracle"] = read_oracle_accuracy(
            model_dir=model_dir,
            dataset=dataset,
        )

        rag_base = model_dir / "rag" / RETRIEVER

        if rag_base.exists():
            for corpus_dir in sorted(rag_base.iterdir()):
                if not corpus_dir.is_dir():
                    continue

                size, gran = parse_corpus_dir(corpus_dir.name)

                if size not in SCALE_ORDER or gran not in GRANULARITY_MAP:
                    print(f"    [skip] unrecognised dir: {corpus_dir.name}")
                    continue

                # results.json may be directly inside corpus_dir
                # or one level deeper inside a reranker subfolder
                candidates = sorted(corpus_dir.rglob("results.json"))

                if not candidates:
                    print(f"    [warn] no results.json found under: {corpus_dir}")
                    continue

                if len(candidates) > 1:
                    print(
                        f"    [warn] multiple results.json under {corpus_dir.name}, "
                        f"using: {candidates[0]}"
                    )

                data[m].setdefault(size, {})[gran] = read_accuracy(candidates[0])

    return data


# ==========================================================
# CSV
# ==========================================================
def generate_csv(data: dict, out_path: Path) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()

        for m, d in data.items():
            oracle = d.get("oracle", "--")
            llm = d.get("llm_only", "--")

            for scale in SCALE_ORDER:
                scale_data = d.get(scale, {})

                writer.writerow({
                    "generator":    m,
                    "scale":        SCALE_DISPLAY[scale],
                    "llm_only":     llm,
                    "rag_abstract": scale_data.get("abstracts", "--"),
                    "rag_fulltext": scale_data.get("fulltext",  "--"),
                    "rag_treerag": scale_data.get("treerag", "--"),
                    "oracle":       oracle,
                })

    print(f"  ✓ CSV   : {out_path}")


# ==========================================================
# LATEX
# ==========================================================
def bold_best(candidates: list[tuple[str, str]]) -> dict[str, str]:
    numeric = {
        k: float(v) if v not in ("--", "?") else -1.0
        for k, v in candidates
    }

    best = max(
        (k for k, v in numeric.items() if v >= 0),
        key=numeric.get,
        default=None,
    )

    return {
        k: (f"\\textbf{{{v}}}" if k == best and v not in ("--", "?") else v)
        for k, v in candidates
    }


def generate_latex(data: dict, dataset: str, out_path: Path) -> None:
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llcccc@{\hspace{1.4em}}c}",
        r"\toprule",
        r"\multirow{2}{*}{Generator} & \multirow{2}{*}{Scale}",
        r"& \multirow{2}{*}{LLM-only}",
        r"& \multicolumn{3}{c}{RAG}",
        r"& \multirow{2}{*}{Oracle} \\",
        r"\cmidrule(lr){4-6}",
        r"& & & Abstract & Full-text & TreeRAG & \\",
        r"\midrule",
    ]

    model_list = list(data.keys())

    for m_idx, m in enumerate(model_list):
        oracle = data[m].get("oracle", "--")
        llm = data[m].get("llm_only", "--")

        for s_idx, scale in enumerate(SCALE_ORDER):
            scale_data = data[m].get(scale, {})

            abs_val = scale_data.get("abstracts", "--")
            ft_val = scale_data.get("fulltext", "--")
            tr_val = scale_data.get("treerag", "--")

            rendered = bold_best([
                ("llm", llm),
                ("abs", abs_val),
                ("ft", ft_val),
                ("tr", tr_val),
            ])

            gen_cell = (
                f"\\multirow{{{len(SCALE_ORDER)}}}{{*}}{{{m}}}"
                if s_idx == 0
                else ""
            )

            oracle_cell = (
                f"\\multirow{{{len(SCALE_ORDER)}}}{{*}}{{{oracle}}}"
                if s_idx == 0
                else ""
            )

            lines.append(
                f"{gen_cell} & {SCALE_DISPLAY[scale]}"
                f" & {rendered['llm']}"
                f" & {rendered['abs']}"
                f" & {rendered['ft']}"
                f" & {rendered['tr']}"
                f" & {oracle_cell} \\\\"
            )

        if m_idx < len(model_list) - 1:
            lines.append(r"\midrule")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{End-to-end MCQA accuracy (\%) for dataset \textit{{{dataset}}}.",
        r"Bold values indicate the best result per row.}",
        rf"\label{{tab:phase3_e2e_{dataset.lower()}}}",
        r"\end{table*}",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  ✓ LaTeX : {out_path}")


# ==========================================================
# PROCESS ONE DATASET
# ==========================================================
def process_dataset(
    dataset: str,
    results_root: Path,
    reports_root: Path,
    fmt: str,
) -> None:
    generator_root = results_root / dataset / "generator"

    if not generator_root.exists():
        print(f"  [skip] generator/ not found: {generator_root}")
        return

    print(f"\n{'=' * 60}")
    print(f"  Dataset  : {dataset}")
    print(f"  Scanning : {generator_root}")

    data = collect(generator_root, dataset)

    if not data:
        return

    for m, d in data.items():
        print(f"\n    {m}")
        print(f"      llm_only = {d.get('llm_only')}")
        print(f"      oracle   = {d.get('oracle')}")

        for scale in SCALE_ORDER:
            print(f"      {scale:8s} → {d.get(scale, {})}")

    out_dir = reports_root / "generator" / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    if fmt in ("csv", "both"):
        generate_csv(data, out_dir / "table_phase3.csv")

    if fmt in ("latex", "both"):
        generate_latex(data, dataset, out_dir / "table_phase3.tex")


# ==========================================================
# MAIN
# ==========================================================
if __name__ == "__main__":
    SCRIPT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = SCRIPT_DIR.parent
    RESULTS_ROOT = PROJECT_ROOT / "results"
    REPORTS_ROOT = PROJECT_ROOT / "reports"

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset name (subfolder of results/). Omit to process all.",
    )

    parser.add_argument(
        "--format",
        choices=["csv", "latex", "both"],
        default="both",
        help="Output format (default: both).",
    )

    args = parser.parse_args()

    if not RESULTS_ROOT.exists():
        raise SystemExit(f"results/ not found at: {RESULTS_ROOT}")

    if args.dataset:
        datasets = [args.dataset]
    else:
        datasets = sorted([
            d.name
            for d in RESULTS_ROOT.iterdir()
            if d.is_dir() and (d / "generator").exists()
        ])

        if not datasets:
            raise SystemExit(
                f"No dataset folders with generator/ found under: {RESULTS_ROOT}"
            )

        print(f"Found {len(datasets)} dataset(s): {', '.join(datasets)}")

    for dataset in datasets:
        process_dataset(dataset, RESULTS_ROOT, REPORTS_ROOT, args.format)

    print("\nDone.")