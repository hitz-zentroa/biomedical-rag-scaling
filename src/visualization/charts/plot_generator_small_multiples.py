import argparse
import json
import math
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba

from src.config.loader import load_config
from src.visualization.styles import (
    apply_style,
    CORPUS_SIZE_ORDER_BY_DATASET,
    CORPUS_SIZE_ORDER,
    GRANULARITY_LABELS,
    GRANULARITY_COLORS,
    GRANULARITY_ORDER,
)


# ==========================================================
# SETUP
# ==========================================================
ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_RETRIEVER = "Qwen_Qwen3-Embedding-8B"
OUTPUT_STEM = "phase3_e2e_delta_by_model"

GENERATOR_DISPLAY_NAMES = {
    "google_gemma-3-4b-it": "Gemma-3-4B",
    "google_gemma-4-E2B-it": "Gemma-4",
    "google_medgemma-1.5-4b-it": "MedGemma-1.5-4B",
    "Qwen_Qwen3.5-4B": "Qwen3.5-4B",
    "Qwen_Qwen3.5-4B_thinker": "Qwen3.5-4B-Think",
}

# Preserve the visual/model selection used in the original per-dataset figures.
# Gemma-4 is intentionally omitted from the default combined plot.
PLOT_MODEL_ORDER = [
    "google_gemma-3-4b-it",
    "google_medgemma-1.5-4b-it",
    "Qwen_Qwen3.5-4B",
    "Qwen_Qwen3.5-4B_thinker",
]

apply_style()


# ==========================================================
# HELPERS
# ==========================================================
def results_to_figures_path(results_root: Path) -> Path:
    """Maps results/<dataset>/ -> reports/figures/<dataset>/generator/"""
    relative = results_root.relative_to(ROOT_DIR / "results")
    return ROOT_DIR / "reports" / "figures" / relative / "generator"


def get_corpus_size_order(dataset_key: str) -> list[str]:
    dataset_lower = dataset_key.lower()

    for key, order in CORPUS_SIZE_ORDER_BY_DATASET.items():
        if key in dataset_lower:
            # In combined figures, showing the extra "Full" category for MIRIAD
            # helps align the x-axis visually with MedAES-style datasets. If there
            # is no data for "Full", the plotting code will naturally leave a gap.
            if "miriad" in dataset_lower and "full" not in order:
                return [*order, "full"]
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

    for granularity in GRANULARITY_ORDER:
        if granularity in parts:
            return granularity

    return None


def display_name(model_name: str) -> str:
    return GENERATOR_DISPLAY_NAMES.get(model_name, model_name)


def resolve_model_dirs(generator_root: Path, model_names: list[str] | None) -> list[Path]:
    """
    Resolve generator model directories in a stable plotting order.

    If --model is not provided, use the canonical 4-model order that matches the
    original per-dataset figures, intentionally excluding Gemma-4.
    """
    if model_names:
        candidate_names = model_names
    else:
        candidate_names = PLOT_MODEL_ORDER

    return [
        generator_root / model_name
        for model_name in candidate_names
        if (generator_root / model_name).is_dir()
    ]


def is_valid_oracle_corpus(dataset_key: str, corpus_dirname: str) -> bool:
    """
    Dataset-specific oracle/gold convention.

    MIRIAD uses fulltext as gold.
    PubMed / MedAES-style datasets use abstracts as gold.
    """
    dataset_lower = dataset_key.lower()
    corpus_lower = corpus_dirname.lower()

    if "miriad" in dataset_lower and "abstract" in corpus_lower:
        return False

    if (
        ("pubmed" in dataset_lower or "medaes" in dataset_lower)
        and "fulltext" in corpus_lower
    ):
        return False

    return True


# ==========================================================
# DATA COLLECTION
# ==========================================================
def collect_model_data(model_dir: Path, dataset_key: str, retriever: str) -> dict:
    """
    Returns:
        {
            "model": <model_dir.name>,
            "llm_only": float | np.nan,
            "oracle": float | np.nan,
            "oracle_delta": float | np.nan,
            "rag": DataFrame[corpus_size, granularity, accuracy, delta]
        }
    """
    llm_value = np.nan
    oracle_value = np.nan
    rag_records: list[dict] = []

    # ---------- LLM-only ----------
    llm_path = model_dir / "llm_only" / "results.json"

    if llm_path.exists():
        try:
            with open(llm_path, encoding="utf-8") as f:
                llm_value = float(json.load(f)["accuracy"]) * 100.0
        except Exception as exc:
            print(f"  [warn] Could not read llm_only from {llm_path}: {exc}")
    else:
        print(f"  [warn] Missing llm_only file: {llm_path}")

    # ---------- ORACLE / UPPER BOUND / GOLD ----------
    oracle_values: list[float] = []

    for oracle_root_name in ["upper_bound", "gold"]:
        oracle_root = model_dir / oracle_root_name

        if not oracle_root.exists():
            continue

        for json_path in sorted(oracle_root.rglob("results.json")):
            try:
                parts = json_path.relative_to(model_dir).parts

                if len(parts) < 3:
                    print(f"  [skip] Unexpected {oracle_root_name} structure: {json_path}")
                    continue

                corpus_dirname = parts[1]

                if not is_valid_oracle_corpus(dataset_key, corpus_dirname):
                    print(f"  [skip] Oracle corpus not valid for dataset: {corpus_dirname}")
                    continue

                with open(json_path, encoding="utf-8") as f:
                    value = float(json.load(f)["accuracy"]) * 100.0

                oracle_values.append(value)

                print(
                    f"  Oracle candidate: {value:.1f}% "
                    f"from {json_path.relative_to(model_dir)}"
                )

            except Exception as exc:
                print(f"  [warn] Could not read oracle from {json_path}: {exc}")

    if oracle_values:
        oracle_value = float(np.mean(oracle_values))
        print(f"  Oracle  : {oracle_value:.1f}%")
    else:
        print(f"  [warn] No valid oracle/gold results.json found under: {model_dir}")

    oracle_delta = (
        oracle_value - llm_value
        if not np.isnan(oracle_value) and not np.isnan(llm_value)
        else np.nan
    )

    # ---------- RAG ----------
    rag_root = model_dir / "rag" / retriever

    if not rag_root.exists():
        print(f"  [warn] RAG path not found: {rag_root}")
        return {
            "model": model_dir.name,
            "llm_only": llm_value,
            "oracle": oracle_value,
            "oracle_delta": oracle_delta,
            "rag": pd.DataFrame(
                columns=["corpus_size", "granularity", "accuracy", "delta"]
            ),
        }

    for corpus_dir in sorted(rag_root.iterdir()):
        if not corpus_dir.is_dir():
            continue

        corpus_size = extract_corpus_size(corpus_dir.name, dataset_key)
        granularity = extract_granularity(corpus_dir.name)

        if corpus_size is None or granularity is None:
            print(f"  [skip] Could not parse size/granularity from: {corpus_dir.name}")
            continue

        candidates = sorted(corpus_dir.rglob("results.json"))

        if not candidates:
            print(f"  [warn] No results.json under: {corpus_dir}")
            continue

        values = []

        for json_path in candidates:
            try:
                with open(json_path, encoding="utf-8") as f:
                    values.append(float(json.load(f)["accuracy"]) * 100.0)
            except Exception as exc:
                print(f"  [warn] Could not read accuracy from {json_path}: {exc}")

        if not values:
            continue

        accuracy = float(np.mean(values))
        delta = accuracy - llm_value if not np.isnan(llm_value) else np.nan

        rag_records.append(
            {
                "corpus_size": corpus_size,
                "granularity": granularity,
                "accuracy": accuracy,
                "delta": delta,
            }
        )

    rag_df = pd.DataFrame(rag_records)

    return {
        "model": model_dir.name,
        "llm_only": llm_value,
        "oracle": oracle_value,
        "oracle_delta": oracle_delta,
        "rag": rag_df,
    }


# ==========================================================
# PLOT
# ==========================================================
def plot_delta_by_model(
    model_payloads: list[dict],
    output_dir: Path,
    dataset_key: str,
    formats: list[str],
    ymin: float | None = None,
    ymax: float | None = None,
) -> None:
    if not model_payloads:
        print("  [skip] No model data to plot.")
        return

    n_models = len(model_payloads)
    ncols = 2 if n_models > 1 else 1
    nrows = math.ceil(n_models / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.55 * ncols, 2.65 * nrows),
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )

    axes = np.array(axes).reshape(-1)

    corpus_sizes = get_corpus_size_order(dataset_key)
    x = np.arange(len(corpus_sizes), dtype=float)

    all_y = []

    for payload in model_payloads:
        if not payload["rag"].empty:
            all_y.extend(payload["rag"]["delta"].dropna().tolist())

        if not np.isnan(payload.get("oracle_delta", np.nan)):
            all_y.append(payload["oracle_delta"])

    if not all_y:
        print("  [skip] No numeric delta values available to plot.")
        return

    auto_min = np.floor((min(all_y) - 2.0) / 5.0) * 5.0
    auto_max = np.ceil((max(all_y) + 2.0) / 5.0) * 5.0

    auto_min = min(auto_min, -5.0)
    auto_max = max(auto_max, 5.0)

    y_min = ymin if ymin is not None else auto_min
    y_max = ymax if ymax is not None else auto_max

    for ax_idx, ax in enumerate(axes):
        if ax_idx >= n_models:
            ax.axis("off")
            continue

        payload = model_payloads[ax_idx]
        model_name = payload["model"]
        rag_df = payload["rag"]

        row_idx = ax_idx // ncols
        show_bottom_labels = row_idx == (nrows - 1)

        # Subtle vertical guides for the categorical x-axis.
        for xi in x:
            ax.axvline(
                xi,
                color="#EEEEEE",
                linewidth=0.65,
                zorder=0,
            )

        # Plot granularities as lines.
        for granularity in GRANULARITY_ORDER:
            subset = (
                rag_df[rag_df["granularity"] == granularity]
                if not rag_df.empty
                else pd.DataFrame()
            )

            if subset.empty:
                continue

            y = []

            for size in corpus_sizes:
                row = subset[subset["corpus_size"] == size]
                y.append(row["delta"].iloc[0] if not row.empty else np.nan)

            y = np.array(y, dtype=float)
            color = GRANULARITY_COLORS.get(granularity)

            ax.plot(
                x,
                y,
                color=to_rgba(color, 0.92),
                linewidth=1.5,
                solid_capstyle="round",
                marker="o",
                markersize=4.6,
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=1.0,
                label=GRANULARITY_LABELS.get(granularity, granularity),
                zorder=3,
            )

        # LLM-only baseline at delta = 0.
        ax.axhline(
            0.0,
            color="#666666",
            linestyle=(0, (7, 3)),
            linewidth=1.6,
            zorder=1,
        )

        # Oracle gain for this model.
        if not np.isnan(payload.get("oracle_delta", np.nan)):
            ax.axhline(
                payload["oracle_delta"],
                color="#222222",
                linestyle=(0, (3, 2)),
                linewidth=0.75,
                zorder=2,
            )

        ax.set_title(display_name(model_name), pad=5)

        ax.set_xlim(x[0] - 0.15, x[-1] + 0.15)
        ax.set_ylim(y_min, y_max)

        ax.set_xticks(x)
        ax.set_xticklabels(
            [s.capitalize() for s in corpus_sizes],
            rotation=24,
            ha="right",
            rotation_mode="anchor",
        )

        if show_bottom_labels:
            ax.tick_params(
                axis="x",
                length=2.0,
                pad=2.0,
                labelbottom=True,
            )
        else:
            ax.tick_params(
                axis="x",
                length=2.0,
                pad=2.0,
                labelbottom=False,
            )

        ax.tick_params(axis="y", pad=2.0)

        ax.grid(
            True,
            axis="y",
            color="#D7D7D7",
            linewidth=0.5,
            alpha=0.8,
        )
        ax.grid(False, axis="x")

        ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_linewidth(0.8)

        # Small annotation with absolute LLM-only accuracy.
        if not np.isnan(payload.get("llm_only", np.nan)):
            ax.text(
                0.025,
                0.045,
                f"LLM-only {payload['llm_only']:.1f}%",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=7.2,
                color="#505050",
            )

    # Shared axis labels.
    # Vertical y-axis labels are standard in journal figures.
    fig.text(
        0.03,
        0.505,
        "Accuracy gain (pp)",
        rotation=90,
        va="center",
        ha="center",
        fontsize=9.3,
    )

    fig.text(
        0.5275,
        0.085,
        "Corpus size",
        va="center",
        ha="center",
        fontsize=9.3,
    )

    # Shared legend — top, compact, subtle frame.
    granularity_handles = [
        mlines.Line2D(
            [],
            [],
            color=to_rgba(GRANULARITY_COLORS[g], 0.92),
            marker="o",
            markersize=4.8,
            markerfacecolor="white",
            markeredgecolor=GRANULARITY_COLORS[g],
            markeredgewidth=1.0,
            linewidth=1.5,
            label=GRANULARITY_LABELS.get(g, g),
        )
        for g in GRANULARITY_ORDER
    ]

    baseline_handle = mlines.Line2D(
        [],
        [],
        color="#666666",
        linestyle=(0, (7, 3)),
        linewidth=1.6,
        label="LLM-only baseline",
    )

    oracle_handle = mlines.Line2D(
        [],
        [],
        color="#222222",
        linestyle=(0, (3, 2)),
        linewidth=0.75,
        label="Oracle gain",
    )

    abstracts_handle = mlines.Line2D(
        [],
        [],
        color=to_rgba(GRANULARITY_COLORS["abstracts"], 0.92),
        marker="o",
        markersize=4.8,
        markerfacecolor="white",
        markeredgecolor=GRANULARITY_COLORS["abstracts"],
        markeredgewidth=1.0,
        linewidth=1.5,
        label=GRANULARITY_LABELS["abstracts"],
    )

    fulltext_handle = mlines.Line2D(
        [],
        [],
        color=to_rgba(GRANULARITY_COLORS["fulltext"], 0.92),
        marker="o",
        markersize=4.8,
        markerfacecolor="white",
        markeredgecolor=GRANULARITY_COLORS["fulltext"],
        markeredgewidth=1.0,
        linewidth=1.5,
        label=GRANULARITY_LABELS["fulltext"],
    )

    treerag_handle = mlines.Line2D(
        [],
        [],
        color=to_rgba(GRANULARITY_COLORS["treerag"], 0.92),
        marker="o",
        markersize=4.8,
        markerfacecolor="white",
        markeredgecolor=GRANULARITY_COLORS["treerag"],
        markeredgewidth=1.0,
        linewidth=1.5,
        label=GRANULARITY_LABELS["treerag"],
    )

    baseline_handle = mlines.Line2D(
        [],
        [],
        color="#666666",
        linestyle=(0, (7, 3)),
        linewidth=1.6,
        label="LLM-only baseline",
    )

    oracle_handle = mlines.Line2D(
        [],
        [],
        color="#222222",
        linestyle=(0, (3, 2)),
        linewidth=0.75,
        label="Oracle gain",
    )

    # Important:
    # This order is chosen so that with ncol=3 the legend is displayed as:
    #   Abstracts | Full Text | TreeRAG
    #   LLM-only baseline | Oracle gain
    ordered_handles = [
        abstracts_handle,
        baseline_handle,
        fulltext_handle,
        oracle_handle,
        treerag_handle,
    ]

    legend = fig.legend(
        handles=ordered_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=3,
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        borderpad=0.30,
        labelspacing=0.35,
        handlelength=1.45,
        handletextpad=0.5,
        columnspacing=0.9,
    )

    legend.get_frame().set_edgecolor("#D9D9D9")
    legend.get_frame().set_linewidth(0.8)
    legend.get_frame().set_facecolor("white")

    fig.tight_layout(rect=(0.045, 0.100, 1.0, 0.890))

    fig.subplots_adjust(
        wspace=0.13,
        hspace=0.30,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    for fmt in formats:
        out_path = output_dir / f"{OUTPUT_STEM}.{fmt}"

        fig.savefig(
            out_path,
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.03,
        )

        print(f"  ✓ {out_path.relative_to(ROOT_DIR)}")

    plt.close(fig)
# ==========================================================
# COMBINED-DATASET PLOT
# ==========================================================
def build_shared_legend_handles() -> list[mlines.Line2D]:
    """Legend used once for a combined multi-dataset figure."""
    granularity_handles = {
        granularity: mlines.Line2D(
            [],
            [],
            color=to_rgba(GRANULARITY_COLORS[granularity], 0.92),
            marker="o",
            markersize=4.8,
            markerfacecolor="white",
            markeredgecolor=GRANULARITY_COLORS[granularity],
            markeredgewidth=1.0,
            linewidth=1.5,
            label=GRANULARITY_LABELS.get(granularity, granularity),
        )
        for granularity in GRANULARITY_ORDER
    }

    baseline_handle = mlines.Line2D(
        [],
        [],
        color="#666666",
        linestyle=(0, (7, 3)),
        linewidth=1.6,
        label="LLM-only baseline",
    )

    oracle_handle = mlines.Line2D(
        [],
        [],
        color="#222222",
        linestyle=(0, (3, 2)),
        linewidth=0.75,
        label="Oracle gain",
    )

    # Preserve the compact two-row arrangement used by the original figure.
    preferred_order = [
        "abstracts",
        "_baseline",
        "fulltext",
        "_oracle",
        "treerag",
    ]

    handle_lookup = {
        **granularity_handles,
        "_baseline": baseline_handle,
        "_oracle": oracle_handle,
    }

    return [handle_lookup[key] for key in preferred_order if key in handle_lookup]


def get_combined_y_limits(
    dataset_blocks: list[dict],
    ymin: float | None,
    ymax: float | None,
) -> tuple[float, float]:
    """Compute a common y-axis range across every combined dataset."""
    all_y: list[float] = []

    for block in dataset_blocks:
        for payload in block["model_payloads"]:
            rag_df = payload["rag"]

            if not rag_df.empty:
                all_y.extend(rag_df["delta"].dropna().tolist())

            oracle_delta = payload.get("oracle_delta", np.nan)

            if not np.isnan(oracle_delta):
                all_y.append(float(oracle_delta))

    if not all_y:
        raise ValueError("No numeric delta values available for the combined figure.")

    auto_min = np.floor((min(all_y) - 2.0) / 5.0) * 5.0
    auto_max = np.ceil((max(all_y) + 2.0) / 5.0) * 5.0

    auto_min = min(auto_min, -5.0)
    auto_max = max(auto_max, 5.0)

    return (
        ymin if ymin is not None else float(auto_min),
        ymax if ymax is not None else float(auto_max),
    )


def draw_model_panel(
    ax: plt.Axes,
    payload: dict,
    dataset_key: str,
    y_min: float,
    y_max: float,
    show_bottom_labels: bool,
    show_left_labels: bool,
) -> None:
    """Draw one generator-model panel inside a dataset block."""
    corpus_sizes = get_corpus_size_order(dataset_key)
    x = np.arange(len(corpus_sizes), dtype=float)
    rag_df = payload["rag"]

    # Subtle vertical guides for the categorical x-axis.
    for xi in x:
        ax.axvline(
            xi,
            color="#EEEEEE",
            linewidth=0.65,
            zorder=0,
        )

    # Plot granularities as lines.
    for granularity in GRANULARITY_ORDER:
        subset = (
            rag_df[rag_df["granularity"] == granularity]
            if not rag_df.empty
            else pd.DataFrame()
        )

        if subset.empty:
            continue

        y = []

        for size in corpus_sizes:
            row = subset[subset["corpus_size"] == size]
            y.append(row["delta"].iloc[0] if not row.empty else np.nan)

        y = np.array(y, dtype=float)
        color = GRANULARITY_COLORS.get(granularity)

        ax.plot(
            x,
            y,
            color=to_rgba(color, 0.92),
            linewidth=1.5,
            solid_capstyle="round",
            marker="o",
            markersize=4.6,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.0,
            label=GRANULARITY_LABELS.get(granularity, granularity),
            zorder=3,
        )

    # LLM-only baseline at delta = 0.
    ax.axhline(
        0.0,
        color="#666666",
        linestyle=(0, (7, 3)),
        linewidth=1.6,
        zorder=1,
    )

    # Oracle gain for this model.
    oracle_delta = payload.get("oracle_delta", np.nan)

    if not np.isnan(oracle_delta):
        ax.axhline(
            oracle_delta,
            color="#222222",
            linestyle=(0, (3, 2)),
            linewidth=0.75,
            zorder=2,
        )

    ax.set_title(display_name(payload["model"]), pad=4)

    if len(x) == 1:
        ax.set_xlim(-0.15, 0.15)
    else:
        ax.set_xlim(x[0] - 0.15, x[-1] + 0.15)

    ax.set_ylim(y_min, y_max)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [size.capitalize() for size in corpus_sizes],
        rotation=24,
        ha="right",
        rotation_mode="anchor",
    )

    ax.tick_params(
        axis="x",
        length=2.0,
        pad=2.0,
        labelbottom=show_bottom_labels,
    )
    ax.tick_params(
        axis="y",
        pad=2.0,
        labelleft=show_left_labels,
    )

    ax.grid(
        True,
        axis="y",
        color="#D7D7D7",
        linewidth=0.5,
        alpha=0.8,
    )
    ax.grid(False, axis="x")

    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    # Small annotation with absolute LLM-only accuracy.
    if not np.isnan(payload.get("llm_only", np.nan)):
        ax.text(
            0.025,
            0.045,
            f"LLM-only {payload['llm_only']:.1f}%",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.2,
            color="#505050",
        )


def plot_combined_datasets(
    dataset_blocks: list[dict],
    output_dir: Path,
    formats: list[str],
    ymin: float | None = None,
    ymax: float | None = None,
) -> None:
    """
    Stack the original per-dataset layouts vertically.

    Each dataset block keeps its own y-axis label, while the legend is shown
    only once in the MedAES block. The vertical spacing is intentionally tight
    so the result looks like two individual figures joined together.
    """
    dataset_blocks = [
        block for block in dataset_blocks if block.get("model_payloads")
    ]

    if not dataset_blocks:
        print("  [skip] No dataset blocks with usable data.")
        return

    try:
        y_min, y_max = get_combined_y_limits(dataset_blocks, ymin, ymax)
    except ValueError as exc:
        print(f"  [skip] {exc}")
        return

    block_layouts: list[tuple[int, int]] = []

    for block in dataset_blocks:
        n_models = len(block["model_payloads"])
        ncols = 2 if n_models > 1 else 1
        nrows = math.ceil(n_models / ncols)
        block_layouts.append((nrows, ncols))

    max_ncols = max(ncols for _, ncols in block_layouts)

    legend_block_idx = next(
        (
            idx
            for idx, block in enumerate(dataset_blocks)
            if "medaes" in block["dataset_key"].lower()
        ),
        0,
    )

    # Height in inches per block. This is deliberately close to the original
    # single-dataset figure and much tighter than the previous combined layout.
    block_heights_inches = [
        (2.10 * nrows) + (0.58 if idx == legend_block_idx else 0.22) + 0.22
        for idx, (nrows, _) in enumerate(block_layouts)
    ]

    figure_height = sum(block_heights_inches) + 0.04 * (len(dataset_blocks) - 1)

    fig = plt.figure(
        figsize=(3.55 * max_ncols, figure_height),
        constrained_layout=False,
    )

    outer_grid = fig.add_gridspec(
        nrows=len(dataset_blocks),
        ncols=1,
        height_ratios=block_heights_inches,
        hspace=0.06,
        left=0.105,
        right=0.995,
        bottom=0.040,
        top=0.990,
    )

    shared_handles = build_shared_legend_handles()

    for block_idx, (block, (nrows, ncols)) in enumerate(
        zip(dataset_blocks, block_layouts)
    ):
        show_legend = block_idx == legend_block_idx
        header_ratio = 0.42 if show_legend else 0.14
        footer_ratio = 0.20

        inner_grid = outer_grid[block_idx].subgridspec(
            nrows=nrows + 2,
            ncols=ncols,
            height_ratios=[header_ratio, *([1.0] * nrows), footer_ratio],
            hspace=0.27,
            wspace=0.13,
        )

        header_ax = fig.add_subplot(inner_grid[0, :])
        header_ax.axis("off")
        title_y = 0.26 if show_legend else 0.78
        header_ax.text(
            0.0,
            title_y,
            block["label"],
            transform=header_ax.transAxes,
            ha="left",
            va="center",
            fontsize=12.2,
            fontweight="bold",
        )

        if show_legend:
            legend = header_ax.legend(
                handles=shared_handles,
                loc="center right",
                bbox_to_anchor=(0.995, 0.62),
                ncol=3,
                frameon=True,
                fancybox=False,
                framealpha=1.0,
                borderpad=0.30,
                labelspacing=0.35,
                handlelength=1.45,
                handletextpad=0.5,
                columnspacing=0.9,
            )
            legend.get_frame().set_edgecolor("#D9D9D9")
            legend.get_frame().set_linewidth(0.8)
            legend.get_frame().set_facecolor("white")

        model_payloads = block["model_payloads"]
        first_axis = None
        visible_axes: list[plt.Axes] = []

        for panel_idx in range(nrows * ncols):
            row_idx = panel_idx // ncols
            col_idx = panel_idx % ncols

            if first_axis is None:
                ax = fig.add_subplot(inner_grid[row_idx + 1, col_idx])
                first_axis = ax
            else:
                ax = fig.add_subplot(
                    inner_grid[row_idx + 1, col_idx],
                    sharex=first_axis,
                    sharey=first_axis,
                )

            if panel_idx >= len(model_payloads):
                ax.axis("off")
                continue

            draw_model_panel(
                ax=ax,
                payload=model_payloads[panel_idx],
                dataset_key=block["dataset_key"],
                y_min=y_min,
                y_max=y_max,
                show_bottom_labels=row_idx == (nrows - 1),
                show_left_labels=col_idx == 0,
            )
            visible_axes.append(ax)

        footer_ax = fig.add_subplot(inner_grid[-1, :])
        footer_ax.axis("off")
        footer_ax.text(
            0.5,
            -0.10,
            "Corpus size",
            transform=footer_ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=9.3,
        )

        # One y-axis label per dataset block, centered on the actual panel area
        # so both blocks are visually aligned even when header sizes differ.
        if visible_axes:
            panel_bottom = min(ax.get_position().y0 for ax in visible_axes)
            panel_top = max(ax.get_position().y1 for ax in visible_axes)
            panel_center_y = 0.5 * (panel_bottom + panel_top)
        else:
            block_bbox = outer_grid[block_idx].get_position(fig)
            panel_center_y = block_bbox.y0 + 0.50 * block_bbox.height

        fig.text(
            0.050,
            panel_center_y,
            "Accuracy gain (pp)",
            rotation=90,
            va="center",
            ha="center",
            fontsize=9.3,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_suffix = "__".join(block["dataset_key"] for block in dataset_blocks)
    output_stem = f"{OUTPUT_STEM}__{dataset_suffix}"

    for fmt in formats:
        out_path = output_dir / f"{output_stem}.{fmt}"

        fig.savefig(
            out_path,
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.03,
        )

        print(f"  ✓ {out_path.relative_to(ROOT_DIR)}")

    plt.close(fig)



def collect_dataset_payloads(
    config: dict,
    dataset_key: str,
    retriever: str,
    model_names: list[str] | None,
) -> dict | None:
    """Collect all usable generator-model payloads for one dataset."""
    if dataset_key not in config["datasets"]:
        print(f"[skip] Unknown dataset key: {dataset_key}")
        return None

    dataset_cfg = config["datasets"][dataset_key]
    results_root = ROOT_DIR / dataset_cfg["results"]

    if not results_root.exists():
        print(f"[skip] Results root not found for dataset '{dataset_key}': {results_root}")
        return None

    generator_root = results_root / "generator"

    if not generator_root.exists():
        print(f"[skip] No generator/ folder under: {results_root}")
        return None

    print(f"\n{'=' * 60}")
    print(f"Dataset  : {dataset_key}")
    print(f"Retriever: {retriever}")

    model_dirs = resolve_model_dirs(generator_root, model_names)

    model_payloads = []

    for model_dir in model_dirs:
        if not model_dir.exists():
            print(f"  [skip] Model dir not found: {model_dir}")
            continue

        print(f"  Model   : {model_dir.name}")

        payload = collect_model_data(
            model_dir=model_dir,
            dataset_key=dataset_key,
            retriever=retriever,
        )

        if payload["rag"].empty:
            print(f"  [skip] No usable RAG data for: {model_dir.name}")
            continue

        model_payloads.append(payload)

    if not model_payloads:
        print("  [skip] No models with usable data.")
        return None

    return {
        "dataset_key": dataset_key,
        "results_root": results_root,
        "model_payloads": model_payloads,
    }


# ==========================================================
# MAIN
# ==========================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Plot end-to-end MCQA gain over LLM-only as small multiples split by "
            "generator model. Lines correspond to document representations, and a "
            "single oracle-gain reference line is added to each panel."
        )
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Process only this dataset key (optional).",
    )

    parser.add_argument(
        "--combine-datasets",
        nargs="+",
        default=None,
        metavar="DATASET",
        help=(
            "Combine two or more dataset keys in one figure. "
            "The datasets are drawn as visually separated blocks."
        ),
    )

    parser.add_argument(
        "--combined-labels",
        nargs="+",
        default=None,
        metavar="LABEL",
        help=(
            "Display labels for --combine-datasets, in the same order. "
            "When omitted, dataset keys are used."
        ),
    )

    parser.add_argument(
        "--model",
        nargs="+",
        default=None,
        help="Restrict to these generator model directory names (optional).",
    )

    parser.add_argument(
        "--retriever",
        type=str,
        default=DEFAULT_RETRIEVER,
        help=f"Retriever subfolder to use under rag/ (default: {DEFAULT_RETRIEVER}).",
    )

    parser.add_argument(
        "--format",
        nargs="+",
        default=["png", "pdf"],
        choices=["png", "pdf", "svg"],
        help="Output format(s).",
    )

    parser.add_argument(
        "--ymin",
        type=float,
        default=None,
        help="Optional lower bound for y-axis.",
    )

    parser.add_argument(
        "--ymax",
        type=float,
        default=None,
        help="Optional upper bound for y-axis.",
    )

    args = parser.parse_args()

    if args.dataset and args.combine_datasets:
        parser.error("--dataset and --combine-datasets cannot be used together.")

    if args.combined_labels and not args.combine_datasets:
        parser.error("--combined-labels requires --combine-datasets.")

    if args.combine_datasets and len(args.combine_datasets) < 2:
        parser.error("--combine-datasets requires at least two dataset keys.")

    if (
        args.combine_datasets
        and args.combined_labels
        and len(args.combine_datasets) != len(args.combined_labels)
    ):
        parser.error(
            "--combined-labels must contain exactly one label per combined dataset."
        )

    config = load_config(ROOT_DIR)

    # ---------- Combined mode ----------
    if args.combine_datasets:
        labels = args.combined_labels or args.combine_datasets
        dataset_blocks = []

        for dataset_key, label in zip(args.combine_datasets, labels):
            collected = collect_dataset_payloads(
                config=config,
                dataset_key=dataset_key,
                retriever=args.retriever,
                model_names=args.model,
            )

            if collected is None:
                continue

            collected["label"] = label
            dataset_blocks.append(collected)

        if len(dataset_blocks) < 2:
            print("  [skip] Fewer than two combined datasets have usable data.")
            return

        combined_output_dir = (
            ROOT_DIR
            / "reports"
            / "figures"
            / "combined"
            / "generator"
        )

        plot_combined_datasets(
            dataset_blocks=dataset_blocks,
            output_dir=combined_output_dir,
            formats=args.format,
            ymin=args.ymin,
            ymax=args.ymax,
        )

        print(
            "\nDone: combined delta-by-model chart generated for "
            f"{', '.join(block['dataset_key'] for block in dataset_blocks)}."
        )
        return

    # ---------- Existing single-dataset mode ----------
    dataset_cfgs = (
        {args.dataset: config["datasets"][args.dataset]}
        if args.dataset
        else config["datasets"]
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
        print(f"Dataset  : {dataset_key}")
        print(f"Retriever: {args.retriever}")

        model_dirs = resolve_model_dirs(generator_root, args.model)

        model_payloads = []

        for model_dir in model_dirs:
            if not model_dir.exists():
                print(f"  [skip] Model dir not found: {model_dir}")
                continue

            print(f"  Model   : {model_dir.name}")

            payload = collect_model_data(
                model_dir=model_dir,
                dataset_key=dataset_key,
                retriever=args.retriever,
            )

            if payload["rag"].empty:
                print(f"  [skip] No usable RAG data for: {model_dir.name}")
                continue

            model_payloads.append(payload)

        if not model_payloads:
            print("  [skip] No models with usable data.")
            continue

        figures_dir = results_to_figures_path(results_root)

        plot_delta_by_model(
            model_payloads=model_payloads,
            output_dir=figures_dir,
            dataset_key=dataset_key,
            formats=args.format,
            ymin=args.ymin,
            ymax=args.ymax,
        )

        print(f"\nDone: delta-by-model chart generated for '{dataset_key}'.")


if __name__ == "__main__":
    main()
