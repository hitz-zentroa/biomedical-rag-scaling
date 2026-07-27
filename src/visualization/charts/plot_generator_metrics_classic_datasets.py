import argparse
import json
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

from src.config.loader import load_config
from src.visualization.styles import (
    apply_style,
    CORPUS_SIZE_ORDER,
    GRANULARITY_LABELS,
    GRANULARITY_COLORS,
    GRANULARITY_ORDER,
    BAR_EDGE_COLOR,
    BAR_LINEWIDTH,
    BAR_ALPHA,
)

# ==========================================================
# SETUP
# ==========================================================
ROOT_DIR = Path(__file__).resolve().parents[3]

METRIC       = "accuracy"
METRIC_LABEL = "Accuracy"

# Color for the LLM-only bar in multi-dataset mode
LLM_ONLY_COLOR    = "#AAAAAA"
LLM_ONLY_LABEL    = "LLM Only"

apply_style()


# ==========================================================
# HELPERS  (shared with original script)
# ==========================================================
def extract_corpus_size(corpus_dirname: str) -> str | None:
    parts = corpus_dirname.lower().split("_")
    for size in CORPUS_SIZE_ORDER:
        if size in parts:
            return size
    return None


def extract_granularity(corpus_dirname: str) -> str | None:
    parts = corpus_dirname.lower().split("_")
    for key in GRANULARITY_LABELS:
        if key in parts:
            return key
    return None


def results_to_multi_figures_path(multi_name: str, model: str | None = None) -> Path:
    base = ROOT_DIR / "reports" / "figures" / f"multi_{multi_name}" / "generator"
    return base / model if model else base


# ==========================================================
# DATA COLLECTION
# ==========================================================
def collect_data_for_dataset(model_dir: Path) -> pd.DataFrame:
    """
    Collect all results.json under a single model directory.
    Returns a DataFrame with columns:
        mode, corpus_size, granularity, accuracy
    """
    records = []

    for json_path in sorted(model_dir.rglob("results.json")):
        try:
            parts = json_path.relative_to(model_dir).parts
            if len(parts) < 2:
                continue

            mode = parts[0]

            if mode == "llm_only":
                corpus_size = "llm_only"
                granularity = "llm_only"

            elif mode == "upper_bound":
                if len(parts) < 3:
                    continue
                corpus_dirname = parts[1]
                corpus_size    = extract_corpus_size(corpus_dirname)
                granularity    = extract_granularity(corpus_dirname)
                if corpus_size is None or granularity is None:
                    continue

            elif mode == "rag":
                if len(parts) < 4:
                    continue
                corpus_dirname = parts[2]
                corpus_size    = extract_corpus_size(corpus_dirname)
                granularity    = extract_granularity(corpus_dirname)
                if corpus_size is None or granularity is None:
                    continue

            else:
                continue

        except (ValueError, IndexError):
            continue

        try:
            with open(json_path, encoding="utf-8") as f:
                result = json.load(f)
            accuracy = float(result[METRIC])
        except (KeyError, ValueError, json.JSONDecodeError):
            continue

        records.append({
            "mode":        mode,
            "corpus_size": corpus_size,
            "granularity": granularity,
            "accuracy":    accuracy,
        })

    return pd.DataFrame(records) if records else pd.DataFrame(
        columns=["mode", "corpus_size", "granularity", "accuracy"]
    )


def collect_multi_data(dataset_keys: list[str], model_dir_name: str, CONFIG: dict) -> pd.DataFrame:
    """
    Collect data from multiple datasets for a given model directory name.
    Returns a DataFrame with an extra 'dataset' column.
    """
    all_records = []

    for dataset_key in dataset_keys:
        if dataset_key not in CONFIG["datasets"]:
            print(f"  [skip] Dataset '{dataset_key}' not found in config.")
            continue

        dataset_cfg  = CONFIG["datasets"][dataset_key]
        results_root = ROOT_DIR / dataset_cfg["results"]
        model_dir    = results_root / "generator" / model_dir_name

        if not model_dir.exists():
            print(f"  [skip] Model dir not found: {model_dir.relative_to(ROOT_DIR)}")
            continue

        df = collect_data_for_dataset(model_dir)
        if df.empty:
            print(f"  [skip] No data for dataset '{dataset_key}', model '{model_dir_name}'.")
            continue

        df["dataset"] = dataset_key
        all_records.append(df)

    if not all_records:
        raise ValueError(f"No valid data found for any of the requested datasets.")

    return pd.concat(all_records, ignore_index=True)


# ==========================================================
# PLOT
# ==========================================================
def plot_multi_accuracy(
    data: pd.DataFrame,
    dataset_keys: list[str],
    corpus_size: str,
    figures_dir: Path,
) -> None:
    rag_data      = data[data["mode"] == "rag"]
    granularities = [g for g in GRANULARITY_ORDER if g in rag_data["granularity"].unique()]

    cols_per_group = 1 + len(granularities)
    n_datasets     = len(dataset_keys)

    bar_width = 0.5
    group_gap = 0.5
    left_pad  = group_gap / 2

    x_positions   = []
    group_centers = []
    cursor = left_pad
    for d_idx in range(n_datasets):
        for c in range(cols_per_group):
            x_positions.append(cursor + c * bar_width + bar_width / 2)
        group_centers.append(cursor + (cols_per_group * bar_width) / 2)
        cursor += cols_per_group * bar_width + group_gap

    x_positions = np.array(x_positions)
    x_min = 0
    x_max = cursor - group_gap + left_pad

    fig_width = max(8.0, x_max * 0.9 + 2.0)
    fig, ax   = plt.subplots(figsize=(fig_width, 5))

    for d_idx, dataset_key in enumerate(dataset_keys):
        ds_data = data[data["dataset"] == dataset_key]

        # LLM-only bar
        llm_subset = ds_data[ds_data["mode"] == "llm_only"]
        xi_llm     = x_positions[d_idx * cols_per_group]
        if not llm_subset.empty:
            ax.bar(
                xi_llm, llm_subset[METRIC].mean(),
                width=bar_width, color=LLM_ONLY_COLOR, alpha=BAR_ALPHA,
                edgecolor=BAR_EDGE_COLOR, linewidth=BAR_LINEWIDTH,
                zorder=3,
            )

        # RAG bars
        rag_ds = ds_data[
            (ds_data["mode"] == "rag") &
            (ds_data["corpus_size"] == corpus_size)
        ]
        for g_idx, gran in enumerate(granularities):
            xi     = x_positions[d_idx * cols_per_group + 1 + g_idx]
            color  = GRANULARITY_COLORS.get(gran, "#888888")
            subset = rag_ds[rag_ds["granularity"] == gran]
            if subset.empty:
                continue
            ax.bar(
                xi, subset[METRIC].mean(),
                width=bar_width, color=color, alpha=BAR_ALPHA,
                edgecolor=BAR_EDGE_COLOR, linewidth=BAR_LINEWIDTH,
                zorder=3,
            )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(METRIC_LABEL, fontsize=12)
    ax.set_title(
        f"{METRIC_LABEL} — {corpus_size.capitalize()} corpus",
        fontsize=14, fontweight="bold", pad=40,
    )

    bar_labels = []
    for _ in dataset_keys:
        bar_labels.append("LLM\nOnly")
        for gran in granularities:
            bar_labels.append(GRANULARITY_LABELS.get(gran, gran))

    ax.set_xticks(x_positions)
    ax.set_xticklabels(bar_labels, fontsize=8, rotation=40, ha="right")
    ax.tick_params(axis="x", length=0)

    transform = ax.get_xaxis_transform()
    for d_idx, dataset_key in enumerate(dataset_keys):
        ax.text(
            group_centers[d_idx], -0.22, dataset_key.upper(),
            transform=transform, ha="center", va="top",
            fontsize=10, fontweight="bold", color="#333333",
        )

    # Vertical separators in the middle of each gap between groups
    for d_idx in range(1, n_datasets):
        sep_x = x_positions[d_idx * cols_per_group] - bar_width / 2 - group_gap / 2
        ax.axvline(sep_x, color="#AAAAAA", linewidth=1.2, linestyle="--", zorder=2)

    llm_patch = mpatches.Patch(facecolor=LLM_ONLY_COLOR, label=LLM_ONLY_LABEL, alpha=0.85)
    gran_patches = [
        mpatches.Patch(facecolor=GRANULARITY_COLORS[g], label=GRANULARITY_LABELS[g], alpha=0.85)
        for g in granularities
    ]
    # Legend placed above the axes to avoid covering bars
    ax.legend(
        handles=[llm_patch] + gran_patches,
        title="Condition",
        loc="lower left",
        bbox_to_anchor=(0, 1.02, 1, 0.1),
        ncol=1 + len(granularities),
        fontsize=9, title_fontsize=9,
        framealpha=0.8,
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.28)

    out_path = figures_dir / f"{METRIC}_{corpus_size}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out_path.relative_to(ROOT_DIR)}")


# ==========================================================
# MAIN
# ==========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Generates multi-dataset accuracy bar charts (large and/or full corpus). "
            "Each dataset appears as a group of bars: LLM-only + one bar per granularity."
        )
    )
    parser.add_argument(
        "--multi-dataset", nargs="+", required=True, metavar="DATASET",
        help="Dataset directory names to include (e.g. mmlu medqa medmcqa pubmedqa bioasq).",
    )
    parser.add_argument(
        "--multi-name", type=str, required=True,
        help="Name suffix for the output folder: reports/figures/multi_<name>/",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Restrict to this generator model directory name (optional).",
    )
    args = parser.parse_args()

    CONFIG = load_config(ROOT_DIR)

    # Resolve model dirs from the first valid dataset
    model_dirs_to_process: list[str] = []
    if args.model:
        model_dirs_to_process = [args.model]
    else:
        # Find all model dirs from the union of dataset generator folders
        found_models: set[str] = set()
        for dataset_key in args.multi_dataset:
            if dataset_key not in CONFIG["datasets"]:
                continue
            generator_root = ROOT_DIR / CONFIG["datasets"][dataset_key]["results"] / "generator"
            if generator_root.exists():
                found_models.update(d.name for d in generator_root.iterdir() if d.is_dir())
        model_dirs_to_process = sorted(found_models)

    if not model_dirs_to_process:
        print("[error] No model directories found.")
        raise SystemExit(1)

    print(f"\n{'='*60}")
    print(f"Multi-dataset : {', '.join(args.multi_dataset)}")
    print(f"Output name   : multi_{args.multi_name}")

    for model_name in model_dirs_to_process:
        print(f"\n  Model: {model_name}")

        try:
            data = collect_multi_data(args.multi_dataset, model_name, CONFIG)
        except ValueError as e:
            print(f"  [error] {e}")
            continue

        figures_dir = results_to_multi_figures_path(args.multi_name, model_name)
        figures_dir.mkdir(parents=True, exist_ok=True)
        print(f"  Saving to: {figures_dir.relative_to(ROOT_DIR)}\n")

        # Always generate large
        plot_multi_accuracy(data, args.multi_dataset, "large", figures_dir)

        # Generate full only if at least one dataset has full data
        rag_full = data[(data["mode"] == "rag") & (data["corpus_size"] == "full")]
        if not rag_full.empty:
            plot_multi_accuracy(data, args.multi_dataset, "full", figures_dir)
        else:
            print("  [skip] No 'full' corpus data found across datasets — skipping accuracy_full.png")

    print(f"\nDone.")