import argparse
import json
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

from src.config.loader import load_config
from src.visualization.styles import (
    apply_style,
    CORPUS_SIZE_ORDER_BY_DATASET,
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

METRIC = "accuracy"
METRIC_LABEL = "Accuracy"

apply_style()


# ==========================================================
# HELPERS
# ==========================================================
def get_corpus_size_order(dataset_key: str) -> list[str]:
    dataset_lower = dataset_key.lower()

    for key, order in CORPUS_SIZE_ORDER_BY_DATASET.items():
        if key in dataset_lower:
            return order

    return CORPUS_SIZE_ORDER


def extract_corpus_size(corpus_dirname: str, dataset_key: str) -> str | None:
    parts = corpus_dirname.lower().split("_")
    corpus_size_order = get_corpus_size_order(dataset_key)

    for size in corpus_size_order:
        if size in parts:
            return size

    return None


def extract_granularity(corpus_dirname: str) -> str | None:
    parts = corpus_dirname.lower().split("_")
    for key in GRANULARITY_LABELS:
        if key in parts:
            return key
    return None


def results_to_figures_path(results_root: Path, model: str | None = None) -> Path:
    """Maps results/<dataset>/ -> reports/figures/<dataset>/generator/<model>/"""
    relative = results_root.relative_to(ROOT_DIR / "results")
    base = ROOT_DIR / "reports" / "figures" / relative / "generator"
    return base / model if model else base


# ==========================================================
# DATA COLLECTION
# ==========================================================
def collect_data(model_dir: Path, dataset_key: str) -> pd.DataFrame:
    records = []

    for json_path in sorted(model_dir.rglob("results.json")):
        try:
            parts = json_path.relative_to(model_dir).parts
            if len(parts) < 2:
                print(f"  [skip] Too shallow: {json_path}")
                continue

            mode = parts[0]

            if mode == "llm_only":
                corpus_size = "llm_only"
                granularity = "llm_only"

            elif mode == "upper_bound":
                if len(parts) < 3:
                    print(f"  [skip] Unexpected upper_bound structure: {json_path}")
                    continue
                corpus_dirname = parts[1]

                # Dataset-specific rules: MIRIAD uses fulltext, PubMed uses abstracts
                dataset_lower = dataset_key.lower()
                corpus_lower = corpus_dirname.lower()

                if "miriad" in dataset_lower and "abstract" in corpus_lower:
                    print(f"  [skip] MIRIAD upper_bound uses fulltext, skipping: {corpus_dirname}")
                    continue

                if "pubmed" in dataset_lower and "fulltext" in corpus_lower:
                    print(f"  [skip] PubMed upper_bound uses abstracts, skipping: {corpus_dirname}")
                    continue

                corpus_size = extract_corpus_size(corpus_dirname, dataset_key)
                granularity = extract_granularity(corpus_dirname)
                if corpus_size is None or granularity is None:
                    print(f"  [skip] Cannot parse size/granularity from: {corpus_dirname}")
                    continue

            elif mode == "rag":
                if len(parts) < 4:
                    print(f"  [skip] Unexpected rag structure: {json_path}")
                    continue
                corpus_dirname = parts[2]

                corpus_size = extract_corpus_size(corpus_dirname, dataset_key)
                granularity = extract_granularity(corpus_dirname)
                if corpus_size is None or granularity is None:
                    print(f"  [skip] Cannot parse size/granularity from: {corpus_dirname}")
                    continue

            else:
                print(f"  [skip] Unknown mode '{mode}': {json_path}")
                continue

        except (ValueError, IndexError) as exc:
            print(f"  [skip] Path parse error ({exc}): {json_path}")
            continue

        try:
            with open(json_path, encoding="utf-8") as f:
                result = json.load(f)
            accuracy = float(result[METRIC])
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            print(f"  [warn] Could not read '{METRIC}' from {json_path}: {exc}")
            continue

        records.append({
            "model": model_dir.name,
            "mode": mode,
            "corpus_size": corpus_size,
            "granularity": granularity,
            "accuracy": accuracy,
        })

    if not records:
        raise ValueError(f"No valid results.json found under: {model_dir}")

    return pd.DataFrame(records)


# ==========================================================
# PLOT
# ==========================================================
def plot_accuracy(data: pd.DataFrame, figures_dir: Path, dataset_key: str = "") -> None:
    if METRIC not in data.columns:
        print(f"  [skip] '{METRIC}' column not found in collected data.")
        return

    rag_data = data[data["mode"] == "rag"]
    corpus_size_order = get_corpus_size_order(dataset_key)
    corpus_sizes = [s for s in corpus_size_order if s in rag_data["corpus_size"].unique()]
    granularities = [g for g in GRANULARITY_ORDER if g in rag_data["granularity"].unique()]

    n_sizes = len(corpus_sizes)
    n_grans = len(granularities)

    bar_width = 0.5
    group_gap = 0.5
    left_pad = group_gap / 2

    x_positions = []
    group_centers = []
    cursor = left_pad
    for s_idx in range(n_sizes):
        for g_idx in range(n_grans):
            x_positions.append(cursor + g_idx * bar_width + bar_width / 2)
        group_centers.append(cursor + (n_grans * bar_width) / 2)
        cursor += n_grans * bar_width + group_gap

    x_min = 0
    x_max = cursor - group_gap + left_pad

    fig, ax = plt.subplots(figsize=(max(7.0, x_max * 0.9 + 1.8), 5))

    for s_idx, size in enumerate(corpus_sizes):
        for g_idx, gran in enumerate(granularities):
            xi = x_positions[s_idx * n_grans + g_idx]
            color = GRANULARITY_COLORS.get(gran, "#888888")
            subset = rag_data[
                (rag_data["corpus_size"] == size) &
                (rag_data["granularity"] == gran)
                ]
            if subset.empty:
                continue
            ax.bar(
                xi, subset[METRIC].mean(),
                width=bar_width, color=color, alpha=BAR_ALPHA,
                edgecolor=BAR_EDGE_COLOR, linewidth=BAR_LINEWIDTH,
                zorder=3,
            )

    BASELINE_STYLES = {
        "llm_only": {"color": "#888888", "linestyle": "--", "linewidth": 1.5, "label": "LLM Only"},
        "upper_bound": {"color": "#CC3311", "linestyle": "-.", "linewidth": 1.5, "label": "Upper Bound"},
    }

    baseline_handles = []
    for mode_key, style in BASELINE_STYLES.items():
        subset = data[data["mode"] == mode_key]
        if subset.empty:
            continue
        value = subset[METRIC].mean()
        ax.hlines(value, xmin=x_min, xmax=x_max,
                  colors=style["color"], linestyles=style["linestyle"],
                  linewidth=style["linewidth"], zorder=4)
        baseline_handles.append(
            mlines.Line2D([], [], color=style["color"], linestyle=style["linestyle"],
                          linewidth=style["linewidth"],
                          label=f"{style['label']} ({value:.3f})")
        )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(METRIC_LABEL, fontsize=12)
    title = f"{METRIC_LABEL} — {dataset_key}" if dataset_key else METRIC_LABEL
    ax.set_title(title, fontsize=14, fontweight="bold", pad=40)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        [GRANULARITY_LABELS.get(g, g) for _ in corpus_sizes for g in granularities],
        fontsize=8, rotation=40, ha="right",
    )
    ax.tick_params(axis="x", length=0)

    transform = ax.get_xaxis_transform()
    for s_idx, size in enumerate(corpus_sizes):
        ax.text(
            group_centers[s_idx], -0.20, size.capitalize(),
            transform=transform, ha="center", va="top",
            fontsize=10, fontweight="bold", color="#333333",
        )

    for s_idx in range(1, n_sizes):
        sep_x = x_positions[s_idx * n_grans] - bar_width / 2 - group_gap / 2
        ax.axvline(sep_x, color="#AAAAAA", linewidth=1.2, linestyle="--", zorder=2)

    gran_patches = [
        mpatches.Patch(facecolor=GRANULARITY_COLORS[g], label=GRANULARITY_LABELS[g], alpha=0.85)
        for g in granularities
    ]

    ax.legend(
        handles=gran_patches + baseline_handles,
        title="Granularity / Baselines",
        loc="lower left",
        bbox_to_anchor=(0, 1.02, 1, 0.1),
        ncol=len(gran_patches) + len(baseline_handles),
        fontsize=9, title_fontsize=9,
        framealpha=0.8,
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.24)

    out_path = figures_dir / f"{METRIC}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out_path.relative_to(ROOT_DIR)}")


# ==========================================================
# MAIN
# ==========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Generates end-to-end accuracy bar chart with baseline reference lines, "
            "broken down by corpus size and granularity (RAG results only)."
        )
    )
    parser.add_argument("--dataset", type=str, default=None,
                        help="Process only this dataset key (optional).")
    parser.add_argument("--model", type=str, default=None,
                        help="Restrict to this generator model directory name (optional).")
    args = parser.parse_args()

    CONFIG = load_config(ROOT_DIR)

    dataset_cfgs = (
        {args.dataset: CONFIG["datasets"][args.dataset]}
        if args.dataset else CONFIG["datasets"]
    )

    for dataset_key, dataset_cfg in dataset_cfgs.items():
        results_root = ROOT_DIR / dataset_cfg["results"]
        if not results_root.exists():
            print(f"[skip] Results root not found for dataset '{dataset_key}': {results_root}")
            continue

        generator_root = results_root / "generator"
        if not generator_root.exists():
            print(f"[skip] No generator/ folder under: {results_root}")
            continue

        print(f"\n{'=' * 60}")
        print(f"Dataset : {dataset_key}")

        if args.model:
            model_dirs = [generator_root / args.model]
        else:
            model_dirs = sorted([d for d in generator_root.iterdir() if d.is_dir()])

        for model_dir in model_dirs:
            if not model_dir.exists():
                print(f"[skip] Model dir not found: {model_dir}")
                continue

            print(f"\n  Model   : {model_dir.name}")
            print(f"  Scanning: {model_dir.relative_to(ROOT_DIR)}")

            try:
                data = collect_data(model_dir, dataset_key)
            except ValueError as e:
                print(f"  [error] {e}")
                continue

            figures_dir = results_to_figures_path(results_root, model_dir.name)
            figures_dir.mkdir(parents=True, exist_ok=True)

            print(f"  Saving to: {figures_dir.relative_to(ROOT_DIR)}\n")

            plot_accuracy(data, figures_dir, dataset_key=dataset_key)

        print(f"\nDone: accuracy charts generated for '{dataset_key}'.")