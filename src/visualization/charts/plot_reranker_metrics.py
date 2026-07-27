import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb

from src.config.loader import load_config
from src.visualization.styles import (
    apply_style,
    METRIC_LABELS,
    MAIN_METRICS,
    APPENDIX_METRICS,
    LOG_SCALE_METRICS,
    CORPUS_SIZE_ORDER,
    CORPUS_SIZE_ORDER_BY_DATASET,
    GRANULARITY_LABELS,
    GRANULARITY_COLORS,
    GRANULARITY_ORDER,
    RERANKER_ORDER,
    RERANKER_DISPLAY_LABELS,
    BAR_GROUP_WIDTH,
    apply_hatch,
)

ROOT_DIR = Path(__file__).resolve().parents[3]

NON_METRIC_COLS = {"k", "k_context", "k_retrieval"}
TARGET_K = 5

apply_style()

# -----------------------------------------------------------------------------
# Figure typography tuned to match the retriever combined figure.
# These values make the text noticeably larger once the PDF is included in LaTeX.
# -----------------------------------------------------------------------------
RERANKER_TICK_FONTSIZE = 9.8
Y_TICK_FONTSIZE = 10.2
GROUP_LABEL_FONTSIZE = 10.5
AXIS_LABEL_FONTSIZE = 11.5
PANEL_TITLE_FONTSIZE = 13.0
LEGEND_FONTSIZE = 12.0
LEGEND_TITLE_FONTSIZE = 13.0


def lighten_color(color: str, amount: float = 0.56) -> tuple[float, float, float]:
    """
    Lighten a color by blending it with white.

    amount=0.0 -> original color
    amount=1.0 -> white
    """
    rgb = np.array(to_rgb(color))
    white = np.array([1.0, 1.0, 1.0])
    return tuple(rgb * (1.0 - amount) + white * amount)


def extract_corpus_size(corpus_dirname: str) -> str | None:
    parts = corpus_dirname.lower().split("_")

    for size in CORPUS_SIZE_ORDER:
        if size in parts:
            return size

    return None


def extract_granularity(corpus_dirname: str) -> str | None:
    parts = corpus_dirname.lower().split("_")

    for key in GRANULARITY_ORDER:
        if key in parts:
            return key

    return None


def short_model_name(model_dirname: str) -> str:
    lower = model_dirname.lower()

    if "bm25" in lower:
        return "bm25"

    if "qwen3" in lower or "qwen-3" in lower:
        return "qwen3"

    if "bge" in lower:
        return "bge"

    return model_dirname.split("_")[-1].split("/")[-1]


def short_reranker_name(reranker_dirname: str) -> str:
    lower = reranker_dirname.lower()

    if "qwen3" in lower or "qwen-3" in lower:
        return "qwen3-reranker"

    if "bge-reranker" in lower or ("bge" in lower and "reranker" in lower):
        return "bge-reranker"

    if "cross-encoder" in lower or "crossencoder" in lower:
        return "cross-encoder"

    if "jina" in lower:
        return "jina-reranker"

    return reranker_dirname.replace("/", "_").split("_")[-1].lower()


def retriever_model_dirname(config: dict, retriever_key: str) -> str:
    return config["models"][retriever_key]["retriever"]["model"].replace("/", "_")


def read_k_from_metadata(results_csv: Path) -> int | None:
    metadata_path = results_csv.parent / "metadata.json"

    if not metadata_path.exists():
        return None

    try:
        with open(metadata_path, encoding="utf-8") as f:
            meta = json.load(f)

        for key in ("k", "top_k", "k_context", "k_retrieval"):
            if key in meta:
                return int(meta[key])

    except Exception as exc:
        print(f"  [warn] Could not read metadata from {metadata_path}: {exc}")

    return None


def results_to_figures_path(
    results_root: Path,
    retriever_root: Path,
    retriever: str,
) -> Path:
    relative = retriever_root.relative_to(ROOT_DIR / "results")
    return ROOT_DIR / "reports" / "figures" / relative / "reranker" / retriever


def ordered_corpus_sizes(
    data: pd.DataFrame,
    dataset_key: str,
    keep_missing_slots: bool = False,
) -> list[str]:
    dataset_order = CORPUS_SIZE_ORDER_BY_DATASET.get(dataset_key, CORPUS_SIZE_ORDER)
    present_sizes = set(data["corpus_size"].unique())

    if keep_missing_slots:
        # Keep empty corpus-size slots, e.g. "full", so charts remain
        # vertically aligned when stacked even if that size has no data.
        extras = sorted(present_sizes - set(dataset_order))
        return list(dataset_order) + extras

    ordered = [s for s in dataset_order if s in present_sizes]
    extras = sorted(present_sizes - set(dataset_order))

    return ordered + extras


def ordered_rerankers(data: pd.DataFrame) -> list[str]:
    present_rerankers = set(data["reranker"].unique())

    panel_order = [
        "no-reranker",
        "bge-reranker",
        "jina-reranker",
        "qwen3-reranker",
        "cross-encoder",
    ]

    combined_order = []
    for r in panel_order + list(RERANKER_ORDER):
        if r not in combined_order:
            combined_order.append(r)

    return [r for r in combined_order if r in present_rerankers] + sorted(
        present_rerankers - set(combined_order)
    )


def collect_data(
    retriever_root: Path,
    forced_retriever_dirname: str | None = None,
) -> tuple[pd.DataFrame, int]:
    records = []
    k_value: int | None = None

    for csv_path in sorted(retriever_root.rglob("results.csv")):
        try:
            parts = csv_path.relative_to(retriever_root).parts

            if forced_retriever_dirname is not None:
                # Root is already a specific retriever directory:
                # query / corpus / results.csv
                # query / corpus / reranker / results.csv
                retriever_dirname = forced_retriever_dirname

                if len(parts) == 3:
                    corpus_dirname = parts[1]
                    reranker_dirname = None

                elif len(parts) >= 4:
                    corpus_dirname = parts[1]
                    reranker_dirname = parts[2]

                else:
                    print(f"  [skip] Unexpected path structure: {csv_path}")
                    continue

            else:
                # Root is the dataset-level retriever directory:
                # retriever / query / corpus / results.csv
                # retriever / query / corpus / reranker / results.csv
                if len(parts) == 4:
                    retriever_dirname = parts[0]
                    corpus_dirname = parts[2]
                    reranker_dirname = None

                elif len(parts) >= 5:
                    retriever_dirname = parts[0]
                    corpus_dirname = parts[2]
                    reranker_dirname = parts[3]

                else:
                    print(f"  [skip] Unexpected path structure: {csv_path}")
                    continue

        except (ValueError, IndexError):
            print(f"  [skip] Unexpected path structure: {csv_path}")
            continue

        corpus_size = extract_corpus_size(corpus_dirname)
        granularity = extract_granularity(corpus_dirname)
        retriever = short_model_name(retriever_dirname)
        reranker = (
            "no-reranker"
            if reranker_dirname is None
            else short_reranker_name(reranker_dirname)
        )

        if corpus_size is None or granularity is None:
            print(f"  [skip] Cannot parse size/granularity from: {corpus_dirname}")
            continue

        if k_value is None:
            k_value = read_k_from_metadata(csv_path)

        df = pd.read_csv(csv_path)
        target_k = k_value if k_value is not None else TARGET_K

        if "k" in df.columns and target_k in df["k"].values:
            row = df[df["k"] == target_k].iloc[0]

        elif "k_context" in df.columns and target_k in df["k_context"].values:
            row = df[df["k_context"] == target_k].iloc[0]

        else:
            print(f"  [warn] k={target_k} not found in {csv_path}, using last row")
            row = df.iloc[-1]

        record = {
            "retriever": retriever,
            "reranker": reranker,
            "corpus_size": corpus_size,
            "granularity": granularity,
        }

        for col in df.columns:
            if col not in NON_METRIC_COLS and pd.api.types.is_numeric_dtype(df[col]):
                record[col] = row[col]

        records.append(record)

    if not records:
        raise ValueError(
            f"No valid results.csv found under: {retriever_root}. "
            "Expected retriever-only and/or reranker result directories."
        )

    return pd.DataFrame(records), (k_value if k_value is not None else TARGET_K)


def select_metrics(available: list[str], mode: str) -> list[str]:
    if mode == "all":
        return available

    pool = MAIN_METRICS if mode == "main" else APPENDIX_METRICS
    selected = [m for m in available if m in pool]

    if not selected:
        raise ValueError(f"No metrics matched mode='{mode}'. Available: {available}")

    return selected


class TieLegendHandle:
    """Dummy handle used to draw a generic tie symbol in the legend."""


class HandlerTieLegend(HandlerBase):
    """Legend handler: black upper-left triangle, white lower-right triangle."""

    def create_artists(
        self,
        legend,
        orig_handle,
        xdescent,
        ydescent,
        width,
        height,
        fontsize,
        trans,
    ):
        x0 = xdescent
        y0 = ydescent
        x1 = xdescent + width
        y1 = ydescent + height

        upper_left = Polygon(
            [(x0, y0), (x0, y1), (x1, y1)],
            closed=True,
            facecolor="black",
            edgecolor="none",
            transform=trans,
        )
        lower_right = Polygon(
            [(x0, y0), (x1, y0), (x1, y1)],
            closed=True,
            facecolor="white",
            edgecolor="none",
            transform=trans,
        )
        border = Rectangle(
            (x0, y0),
            width,
            height,
            facecolor="none",
            edgecolor="black",
            linewidth=1.25,
            transform=trans,
        )

        return [lower_right, upper_left, border]


def build_legend_handles(
    granularities: list[str],
    bar_edge_width: float = 1.25,
) -> tuple[list[object], list[str], dict]:
    gran_handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=lighten_color(GRANULARITY_COLORS[g], amount=0.56),
            edgecolor=GRANULARITY_COLORS[g],
            linewidth=bar_edge_width,
            label=GRANULARITY_LABELS.get(g, g),
        )
        for g in granularities
    ]

    tie_handle = TieLegendHandle()
    legend_handles = gran_handles + [tie_handle]
    legend_labels = [handle.get_label() for handle in gran_handles] + [
        "Tied granularities"
    ]
    handler_map = {TieLegendHandle: HandlerTieLegend()}

    return legend_handles, legend_labels, handler_map


def available_metric_columns(data: pd.DataFrame) -> list[str]:
    return [
        c
        for c in data.columns
        if c
        not in {"retriever", "reranker", "corpus_size", "granularity"}
        | NON_METRIC_COLS
    ]


def common_ordered_corpus_sizes(
    datasets: list[tuple[str, pd.DataFrame]],
) -> list[str]:
    """
    Return a common corpus-size axis for combined figures.

    This keeps slots such as "full" even if one dataset does not have data
    for that scale, which makes the two vertical panels align exactly.
    """
    present_sizes: set[str] = set()
    dataset_orders: list[str] = []

    for dataset_key, data in datasets:
        present_sizes.update(data["corpus_size"].unique())
        for size in CORPUS_SIZE_ORDER_BY_DATASET.get(dataset_key, CORPUS_SIZE_ORDER):
            if size not in dataset_orders:
                dataset_orders.append(size)

    global_order = [s for s in CORPUS_SIZE_ORDER if s not in dataset_orders]
    canonical_order = dataset_orders + global_order
    extras = sorted(present_sizes - set(canonical_order))

    # Keep the canonical slots to preserve alignment, plus any unexpected size.
    return canonical_order + extras


def common_ordered_rerankers(datasets: list[pd.DataFrame]) -> list[str]:
    combined = pd.concat(datasets, ignore_index=True)
    return ordered_rerankers(combined)


def common_ordered_granularities(
    datasets: list[pd.DataFrame],
    metric: str,
) -> list[str]:
    present_granularities: set[str] = set()

    for data in datasets:
        if metric not in data.columns:
            continue

        for granularity in GRANULARITY_ORDER:
            if granularity not in data["granularity"].unique():
                continue

            values = (
                data.loc[data["granularity"] == granularity, metric]
                .replace(0.0, np.nan)
                .dropna()
            )

            if values.shape[0] > 0:
                present_granularities.add(granularity)

    return [g for g in GRANULARITY_ORDER if g in present_granularities] + sorted(
        present_granularities - set(GRANULARITY_ORDER)
    )


def compute_y_limits(
    datasets: list[pd.DataFrame],
    metric: str,
    ymin: float | None = None,
    ymax: float | None = None,
    add_star_headroom: bool = True,
) -> tuple[float, float] | None:
    use_log = metric in LOG_SCALE_METRICS
    all_y: list[float] = []

    for data in datasets:
        if metric not in data.columns:
            continue

        all_y.extend(
            data[metric]
            .replace(0.0, np.nan)
            .dropna()
            .astype(float)
            .tolist()
        )

    if not all_y:
        return None

    if use_log:
        auto_min = 10 ** np.floor(np.log10(max(min(all_y), 1e-9)))
        auto_max = 10 ** np.ceil(np.log10(max(all_y) * 1.2))

        if add_star_headroom:
            auto_max = auto_max * 1.08
    else:
        span = max(all_y) - min(all_y)
        pad = max(span * 0.12, 0.03)
        auto_min = max(0.0, min(all_y) - pad)
        auto_max = min(1.05, max(all_y) + pad)

        if add_star_headroom:
            auto_max = min(1.08, auto_max + 0.035)

    y_min = ymin if ymin is not None else auto_min
    y_max = ymax if ymax is not None else auto_max

    return y_min, y_max


def draw_metric_by_reranker_panel(
    ax,
    data: pd.DataFrame,
    metric: str,
    dataset_key: str,
    k: int = TARGET_K,
    ymin: float | None = None,
    ymax: float | None = None,
    panel_title: str | None = None,
    rerankers: list[str] | None = None,
    corpus_sizes: list[str] | None = None,
    granularities: list[str] | None = None,
    show_xlabel: bool = True,
) -> tuple[list[object], list[str], dict] | None:
    if metric not in data.columns:
        print(f"  [skip] Metric '{metric}' not found in collected data.")
        return None

    label = METRIC_LABELS.get(metric, metric)
    use_log = metric in LOG_SCALE_METRICS
    k_suffix = f"@{k}" if "recall" in metric.lower() else ""
    metric_title = f"{label}{k_suffix}"

    if rerankers is None:
        rerankers = ordered_rerankers(data)

    if granularities is None:
        granularities = [
            g
            for g in GRANULARITY_ORDER
            if g in data["granularity"].unique()
            and data.loc[data["granularity"] == g, metric]
            .replace(0.0, np.nan)
            .dropna()
            .shape[0]
            > 0
        ]

    present_corpus_sizes = set(data["corpus_size"].unique())

    if corpus_sizes is None:
        corpus_sizes = ordered_corpus_sizes(
            data,
            dataset_key,
            keep_missing_slots=True,
        )

    present_ordered_corpus_sizes = [
        s for s in corpus_sizes if s in present_corpus_sizes
    ]

    n_sizes = len(corpus_sizes)
    n_rerankers = len(rerankers)

    if n_sizes == 0 or n_rerankers == 0 or not granularities:
        print(f"  [skip] No data to plot for metric '{metric}'.")
        return None

    y_limits = compute_y_limits(
        [data],
        metric=metric,
        ymin=ymin,
        ymax=ymax,
        add_star_headroom=True,
    )

    if y_limits is None:
        print(f"  [skip] No numeric values for metric '{metric}'.")
        return None

    y_min, y_max = y_limits

    # ------------------------------------------------------------------
    # Identify best reranker(s) on the largest corpus size that exists in
    # this specific dataset. Missing common slots, e.g. "full", are ignored.
    # ------------------------------------------------------------------
    final_corpus_size = present_ordered_corpus_sizes[-1]
    reranker_best_at_final_size = {}
    winner_eps = 1e-9

    for reranker in rerankers:
        subset = data[
            (data["reranker"] == reranker)
            & (data["corpus_size"] == final_corpus_size)
        ]

        if subset.empty:
            continue

        values = (
            subset[metric]
            .replace(0.0, np.nan)
            .dropna()
            .astype(float)
            .tolist()
        )

        if not values:
            continue

        reranker_best_at_final_size[reranker] = max(values)

    winning_rerankers = set()

    if reranker_best_at_final_size:
        best_value = max(reranker_best_at_final_size.values())
        winning_rerankers = {
            r
            for r, v in reranker_best_at_final_size.items()
            if abs(v - best_value) <= winner_eps
        }

    # ------------------------------------------------------------------
    # Compact horizontal layout
    # ------------------------------------------------------------------
    group_width = BAR_GROUP_WIDTH * 0.86
    reranker_slot_width = group_width / n_rerankers
    bar_width = reranker_slot_width * 0.76

    group_spacing = 0.82
    x_centers = np.arange(n_sizes, dtype=float) * group_spacing

    reranker_offsets = np.linspace(
        -(group_width / 2) + reranker_slot_width / 2,
        (group_width / 2) - reranker_slot_width / 2,
        n_rerankers,
    )

    if use_log:
        ax.set_yscale("log")

    # ------------------------------------------------------------------
    # Bar and marker style
    # ------------------------------------------------------------------
    bar_edge_width = 1.25
    tie_eps = 1e-6

    # ------------------------------------------------------------------
    # Helper functions for diagonal tie fills
    # ------------------------------------------------------------------
    def _clip_polygon_by_q(poly, threshold, keep_greater=True):
        """
        Clip a polygon in normalized rectangle coordinates by q = v - u.
        """
        if not poly:
            return []

        def q(point):
            u, v = point
            return v - u

        def inside(point):
            value = q(point)
            return value >= threshold if keep_greater else value <= threshold

        def intersection(p1, p2):
            q1 = q(p1)
            q2 = q(p2)

            if abs(q2 - q1) < 1e-12:
                return p2

            t = (threshold - q1) / (q2 - q1)
            return (
                p1[0] + t * (p2[0] - p1[0]),
                p1[1] + t * (p2[1] - p1[1]),
            )

        output = []
        previous = poly[-1]
        previous_inside = inside(previous)

        for current in poly:
            current_inside = inside(current)

            if current_inside:
                if not previous_inside:
                    output.append(intersection(previous, current))
                output.append(current)

            elif previous_inside:
                output.append(intersection(previous, current))

            previous = current
            previous_inside = current_inside

        return output

    def _draw_diagonal_tie_layer(
        x_center: float,
        bottom: float,
        top: float,
        tied_granularities: list[str],
        zorder: float,
    ) -> None:
        """
        Draw one visible bar layer split into diagonal colored regions.
        """
        if top <= bottom:
            return

        left = x_center - bar_width / 2.0
        right = x_center + bar_width / 2.0
        width = right - left
        height = top - bottom

        n_tied = len(tied_granularities)

        base_square = [
            (0.0, 0.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (0.0, 1.0),
        ]

        q_edges = np.linspace(-1.0, 1.0, n_tied + 1)

        for band_idx, granularity in enumerate(tied_granularities):
            q_low = q_edges[band_idx]
            q_high = q_edges[band_idx + 1]

            poly = base_square
            poly = _clip_polygon_by_q(poly, q_low, keep_greater=True)
            poly = _clip_polygon_by_q(poly, q_high, keep_greater=False)

            if len(poly) < 3:
                continue

            color = GRANULARITY_COLORS.get(granularity, "#888888")
            fill_color = lighten_color(color, amount=0.56)

            data_poly = [
                (
                    left + u * width,
                    bottom + v * height,
                )
                for u, v in poly
            ]

            patch = Polygon(
                data_poly,
                closed=True,
                facecolor=fill_color,
                edgecolor="none",
                linewidth=0.0,
                zorder=zorder + band_idx * 0.1,
            )
            ax.add_patch(patch)

        border = Rectangle(
            (left, bottom),
            width,
            height,
            facecolor="none",
            edgecolor="#333333",
            linewidth=bar_edge_width,
            zorder=zorder + 1.0,
        )
        ax.add_patch(border)

    def _draw_solid_layer(
        x_center: float,
        bottom: float,
        top: float,
        granularity: str,
        zorder: float,
    ) -> None:
        """
        Draw a normal solid visible layer for a single granularity.
        """
        if top <= bottom:
            return

        color = GRANULARITY_COLORS.get(granularity, "#888888")
        fill_color = lighten_color(color, amount=0.56)

        bars = ax.bar(
            x_center,
            top - bottom,
            bottom=bottom,
            width=bar_width,
            color=fill_color,
            alpha=1.0,
            edgecolor=color,
            linewidth=bar_edge_width,
            label="_nolegend_",
            zorder=zorder,
        )

        apply_hatch(bars, granularity)

    # ------------------------------------------------------------------
    # Separators centered between the real bars of adjacent corpus groups
    # ------------------------------------------------------------------
    for s_idx in range(n_sizes - 1):
        last_bar_current_group = x_centers[s_idx] + reranker_offsets[-1]
        first_bar_next_group = x_centers[s_idx + 1] + reranker_offsets[0]

        separator_x = (last_bar_current_group + first_bar_next_group) / 2.0

        ax.axvline(
            separator_x,
            color="#D9D9D9",
            linewidth=0.8,
            linestyle="--",
            zorder=1,
        )

    # ------------------------------------------------------------------
    # Draw bars as visible vertical layers
    # ------------------------------------------------------------------
    for r_idx, reranker in enumerate(rerankers):
        reranker_subset = data[data["reranker"] == reranker]
        x_pos = x_centers + reranker_offsets[r_idx]

        for s_idx, size in enumerate(corpus_sizes):
            slot_values = []

            for granularity in granularities:
                match = reranker_subset[
                    (reranker_subset["corpus_size"] == size)
                    & (reranker_subset["granularity"] == granularity)
                ]

                if match.empty:
                    continue

                val = float(match[metric].iloc[0])

                if np.isnan(val) or val == 0.0:
                    continue

                slot_values.append((granularity, val))

            if not slot_values:
                continue

            slot_values.sort(key=lambda item: item[1], reverse=True)

            grouped_values = []
            for granularity, val in slot_values:
                if (
                    grouped_values
                    and abs(grouped_values[-1]["value"] - val) <= tie_eps
                ):
                    grouped_values[-1]["granularities"].append(granularity)
                else:
                    grouped_values.append(
                        {
                            "value": val,
                            "granularities": [granularity],
                        }
                    )

            x_i = x_pos[s_idx]

            for layer_idx, group in enumerate(grouped_values):
                top = float(group["value"])
                layer_granularities = group["granularities"]

                if layer_idx + 1 < len(grouped_values):
                    next_value = float(grouped_values[layer_idx + 1]["value"])
                else:
                    next_value = y_min

                bottom = max(next_value, y_min)

                if top <= bottom:
                    continue

                zorder = 3 + layer_idx * 10

                if len(layer_granularities) == 1:
                    _draw_solid_layer(
                        x_center=x_i,
                        bottom=bottom,
                        top=top,
                        granularity=layer_granularities[0],
                        zorder=zorder,
                    )
                else:
                    _draw_diagonal_tie_layer(
                        x_center=x_i,
                        bottom=bottom,
                        top=top,
                        tied_granularities=layer_granularities,
                        zorder=zorder,
                    )

    short_reranker_labels = {
        "no-reranker": "None",
        "bge-reranker": "BGE",
        "jina-reranker": "Jina",
        "qwen3-reranker": "Qwen3",
        "cross-encoder": "CE",
    }

    tick_positions = []
    tick_labels = []
    tick_meta = []

    for s_idx, size in enumerate(corpus_sizes):
        for r_idx, reranker in enumerate(rerankers):
            tick_positions.append(x_centers[s_idx] + reranker_offsets[r_idx])
            if size in present_corpus_sizes:
                tick_labels.append(
                    short_reranker_labels.get(
                        reranker,
                        RERANKER_DISPLAY_LABELS.get(reranker, reranker),
                    )
                )
            else:
                tick_labels.append("")
            tick_meta.append((size, reranker))

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(
        tick_labels,
        rotation=0,
        ha="center",
        fontsize=RERANKER_TICK_FONTSIZE,
    )

    # Bold only the winner(s) in the final corpus-size group.
    for txt, (size, reranker) in zip(ax.get_xticklabels(), tick_meta):
        if size == final_corpus_size and reranker in winning_rerankers:
            txt.set_fontweight("bold")

    ax.tick_params(axis="x", length=2.0, pad=4.5)
    ax.tick_params(axis="y", pad=2.5, labelsize=Y_TICK_FONTSIZE)

    # Hide x-axis tick marks for empty slots such as missing "full".
    for tick, (size, _) in zip(ax.xaxis.get_major_ticks(), tick_meta):
        if size not in present_corpus_sizes:
            tick.tick1line.set_visible(False)
            tick.tick2line.set_visible(False)

    # ------------------------------------------------------------------
    # Symmetric margins based on real bar positions and separator logic
    # ------------------------------------------------------------------
    first_bar_x = x_centers[0] + reranker_offsets[0]
    last_bar_x = x_centers[-1] + reranker_offsets[-1]

    if n_sizes > 1:
        last_bar_first_group = x_centers[0] + reranker_offsets[-1]
        first_bar_second_group = x_centers[1] + reranker_offsets[0]

        inter_group_gap = first_bar_second_group - last_bar_first_group
        side_margin = inter_group_gap / 2.0
    else:
        side_margin = bar_width

    ax.set_xlim(
        first_bar_x - side_margin,
        last_bar_x + side_margin,
    )

    ax.set_ylim(y_min, y_max)

    # Corpus-size group labels. Empty slots are kept but left unlabelled.
    for s_idx, size in enumerate(corpus_sizes):
        if size not in present_corpus_sizes:
            continue

        ax.text(
            x_centers[s_idx],
            -0.115,
            size.capitalize(),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=GROUP_LABEL_FONTSIZE,
            fontweight="bold",
        )

    if show_xlabel:
        ax.set_xlabel("Corpus scale", fontsize=AXIS_LABEL_FONTSIZE, labelpad=28)
    else:
        ax.set_xlabel("")

    ax.set_ylabel(
        f"{metric_title} (log)" if use_log else metric_title,
        fontsize=AXIS_LABEL_FONTSIZE,
        labelpad=7,
    )

    if panel_title:
        ax.set_title(
            panel_title,
            loc="left",
            fontsize=PANEL_TITLE_FONTSIZE,
            fontweight="bold",
            pad=8,
        )

    ax.grid(
        True,
        axis="y",
        color="#D7D7D7",
        linewidth=0.45,
        alpha=0.45,
    )
    ax.grid(False, axis="x")

    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    # ------------------------------------------------------------------
    # Star above the winning bar(s) in the final corpus-size group
    # ------------------------------------------------------------------
    if winning_rerankers:
        final_size_idx = corpus_sizes.index(final_corpus_size)

        for r_idx, reranker in enumerate(rerankers):
            if reranker not in winning_rerankers:
                continue

            winner_height = reranker_best_at_final_size[reranker]
            x_star = x_centers[final_size_idx] + reranker_offsets[r_idx]

            if use_log:
                y_star = winner_height * 1.25
            else:
                y_star = winner_height + (y_max - y_min) * 0.08

            ax.scatter(
                [x_star],
                [y_star],
                marker="*",
                s=250,
                color="black",
                linewidth=0.5,
                zorder=2000,
                clip_on=False,
            )

    return build_legend_handles(granularities, bar_edge_width=bar_edge_width)


def plot_metric_by_reranker(
    data: pd.DataFrame,
    metric: str,
    figures_dir: Path,
    dataset_key: str,
    formats: list[str],
    k: int = TARGET_K,
    ymin: float | None = None,
    ymax: float | None = None,
    show_legend: bool = True,
    legend_fontsize: float = LEGEND_FONTSIZE,
    legend_title_fontsize: float = LEGEND_TITLE_FONTSIZE,
) -> None:
    fig_width = 12.4

    fig, ax = plt.subplots(
        figsize=(fig_width, 4.45),
        constrained_layout=False,
    )

    legend_info = draw_metric_by_reranker_panel(
        ax=ax,
        data=data,
        metric=metric,
        dataset_key=dataset_key,
        k=k,
        ymin=ymin,
        ymax=ymax,
        panel_title=None,
        show_xlabel=True,
    )

    if legend_info is None:
        plt.close(fig)
        return

    if show_legend:
        legend_handles, legend_labels, handler_map = legend_info
        legend = ax.legend(
            handles=legend_handles,
            labels=legend_labels,
            title="Granularity",
            loc="lower right",
            bbox_to_anchor=(1.0, 1.005),
            ncol=len(legend_handles),
            frameon=True,
            fancybox=False,
            framealpha=1.0,
            fontsize=legend_fontsize,
            title_fontsize=legend_title_fontsize,
            borderpad=0.35,
            handlelength=1.35,
            handletextpad=0.45,
            columnspacing=0.85,
            labelspacing=0.25,
            handler_map=handler_map,
        )

        legend.get_frame().set_edgecolor("#D9D9D9")
        legend.get_frame().set_linewidth(0.8)
        legend.get_frame().set_facecolor("white")

        fig.tight_layout(rect=(0.015, 0.075, 0.995, 0.895))
    else:
        fig.tight_layout(rect=(0.015, 0.075, 0.995, 0.98))

    figures_dir.mkdir(parents=True, exist_ok=True)

    for fmt in formats:
        out_path = figures_dir / f"{metric}.{fmt}"

        fig.savefig(
            out_path,
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.03,
        )

        print(f"  ✓ {out_path.relative_to(ROOT_DIR)}")

    plt.close(fig)


def dataset_retriever_root(
    config: dict,
    dataset_key: str,
    retriever_key: str | None = None,
) -> tuple[Path, Path, str | None] | None:
    if dataset_key not in config["datasets"]:
        print(f"[skip] Unknown dataset key: {dataset_key}")
        return None

    dataset_cfg = config["datasets"][dataset_key]
    results_root = ROOT_DIR / dataset_cfg["results"]

    if not results_root.exists():
        print(f"[skip] Results root not found for dataset '{dataset_key}': {results_root}")
        return None

    retriever_root = results_root / "retriever"

    if not retriever_root.exists():
        print(f"[skip] No retriever/ folder under: {results_root}")
        return None

    forced_retriever_dirname = None

    if retriever_key:
        forced_retriever_dirname = retriever_model_dirname(config, retriever_key)
        retriever_root = retriever_root / forced_retriever_dirname

        if not retriever_root.exists():
            print(f"[skip] Retriever root not found: {retriever_root}")
            return None

    return results_root, retriever_root, forced_retriever_dirname


def plot_metric_combined_datasets(
    dataset_payloads: list[dict],
    metric: str,
    figures_dir: Path,
    formats: list[str],
    output_prefix: str = "combined_reranker",
    ymin: float | None = None,
    ymax: float | None = None,
    share_y_axis: bool = True,
    show_legend: bool = True,
    legend_fontsize: float = LEGEND_FONTSIZE,
    legend_title_fontsize: float = LEGEND_TITLE_FONTSIZE,
) -> None:
    if len(dataset_payloads) < 2:
        raise ValueError("Combined figures require at least two datasets.")

    datasets_for_order = [
        (payload["dataset_key"], payload["data"])
        for payload in dataset_payloads
    ]
    dataframes = [payload["data"] for payload in dataset_payloads]

    rerankers = common_ordered_rerankers(dataframes)
    corpus_sizes = common_ordered_corpus_sizes(datasets_for_order)
    granularities = common_ordered_granularities(dataframes, metric)

    if not granularities:
        print(f"  [skip] No granularities with data for metric '{metric}'.")
        return

    if share_y_axis:
        y_limits = compute_y_limits(
            dataframes,
            metric=metric,
            ymin=ymin,
            ymax=ymax,
            add_star_headroom=True,
        )
    else:
        y_limits = None

    if share_y_axis and y_limits is None:
        print(f"  [skip] No numeric values for metric '{metric}'.")
        return

    fig_width = 12.4
    fig_height = 4.65 * len(dataset_payloads) + (0.35 if show_legend else 0.1)

    fig, axes = plt.subplots(
        len(dataset_payloads),
        1,
        figsize=(fig_width, fig_height),
        constrained_layout=False,
        squeeze=False,
    )
    axes = axes[:, 0]

    legend_info = None

    for idx, (ax, payload) in enumerate(zip(axes, dataset_payloads)):
        panel_ymin = y_limits[0] if y_limits is not None else ymin
        panel_ymax = y_limits[1] if y_limits is not None else ymax

        legend_info = draw_metric_by_reranker_panel(
            ax=ax,
            data=payload["data"],
            metric=metric,
            dataset_key=payload["dataset_key"],
            k=payload["k"],
            ymin=panel_ymin,
            ymax=panel_ymax,
            panel_title=payload["label"],
            rerankers=rerankers,
            corpus_sizes=corpus_sizes,
            granularities=granularities,
            show_xlabel=(idx == len(dataset_payloads) - 1),
        )

    fig.align_ylabels(axes)

    if show_legend and legend_info is not None:
        legend_handles, legend_labels, handler_map = legend_info
        legend = fig.legend(
            handles=legend_handles,
            labels=legend_labels,
            title="Granularity",
            loc="upper right",
            bbox_to_anchor=(0.99, 0.965),
            ncol=len(legend_handles),
            frameon=True,
            fancybox=False,
            framealpha=1.0,
            fontsize=legend_fontsize,
            title_fontsize=legend_title_fontsize,
            borderpad=0.35,
            handlelength=1.35,
            handletextpad=0.45,
            columnspacing=0.85,
            labelspacing=0.25,
            handler_map=handler_map,
        )

        legend.get_frame().set_edgecolor("#D9D9D9")
        legend.get_frame().set_linewidth(0.8)
        legend.get_frame().set_facecolor("white")

        fig.tight_layout(rect=(0.015, 0.055, 0.995, 0.895), h_pad=2.15)
    else:
        fig.tight_layout(rect=(0.015, 0.055, 0.995, 0.98), h_pad=2.15)

    figures_dir.mkdir(parents=True, exist_ok=True)

    for fmt in formats:
        out_path = figures_dir / f"{output_prefix}_{metric}.{fmt}"

        fig.savefig(
            out_path,
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.03,
        )

        print(f"  ✓ {out_path.relative_to(ROOT_DIR)}")

    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generates grouped bar charts per reranking metric, "
            "with corpus size on the x-axis, one bar position per reranker, "
            "and superposed bars for document granularities."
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
        nargs=2,
        metavar=("DATASET_A", "DATASET_B"),
        default=None,
        help=(
            "Generate one combined figure per metric with two vertical panels. "
            "Example: --combine-datasets medaesqa miriad_dev"
        ),
    )

    parser.add_argument(
        "--combined-labels",
        nargs=2,
        default=["(a) MedAESQA", "(b) MIRIAD DEV"],
        help=(
            "Panel titles for --combine-datasets. "
            "Example: --combined-labels '(a) MedAESQA' '(b) MIRIAD DEV'"
        ),
    )

    parser.add_argument(
        "--combined-output-dir",
        type=str,
        default="reports/figures/reranker_combined",
        help="Output directory for combined figures, relative to the project root.",
    )

    parser.add_argument(
        "--independent-y-axis",
        action="store_true",
        help=(
            "In combined mode, let each panel compute its own y-axis limits. "
            "By default, the y-axis is shared across panels."
        ),
    )

    parser.add_argument(
        "--retriever",
        type=str,
        default=None,
        help="Restrict to this retriever model key (optional).",
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["main", "appendix", "all"],
        default="main",
        help="Metric preset: 'main', 'appendix' or 'all'.",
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

    parser.add_argument(
        "--no-legend",
        action="store_true",
        help="Do not show the legend in any generated figure.",
    )

    parser.add_argument(
        "--no-legend-metrics",
        nargs="+",
        default=[],
        help=(
            "Metric names for which the legend should be hidden. "
            "Example: --no-legend-metrics recall ndcg"
        ),
    )

    parser.add_argument(
        "--legend-fontsize",
        type=float,
        default=LEGEND_FONTSIZE,
        help="Font size for legend labels.",
    )

    parser.add_argument(
        "--legend-title-fontsize",
        type=float,
        default=LEGEND_TITLE_FONTSIZE,
        help="Font size for the legend title.",
    )

    args = parser.parse_args()

    config = load_config(ROOT_DIR)
    no_legend_metrics = set(args.no_legend_metrics)

    if args.combine_datasets:
        if args.dataset:
            raise ValueError("Use either --dataset or --combine-datasets, not both.")

        raw_dataset_payloads = []

        for dataset_key, panel_label in zip(args.combine_datasets, args.combined_labels):
            roots = dataset_retriever_root(
                config=config,
                dataset_key=dataset_key,
                retriever_key=args.retriever,
            )

            if roots is None:
                continue

            results_root, retriever_root, forced_retriever_dirname = roots

            print(f"\n{'=' * 60}")
            print(f"Dataset : {dataset_key}")
            print(f"Scanning: {retriever_root.relative_to(ROOT_DIR)}")

            try:
                data, k = collect_data(
                    retriever_root,
                    forced_retriever_dirname=forced_retriever_dirname,
                )
            except ValueError as exc:
                print(f"  [error] {exc}")
                continue

            raw_dataset_payloads.append(
                {
                    "dataset_key": dataset_key,
                    "label": panel_label,
                    "data": data,
                    "k": k,
                    "results_root": results_root,
                    "retriever_root": retriever_root,
                }
            )

        if len(raw_dataset_payloads) != len(args.combine_datasets):
            print("[error] Could not collect all datasets requested for combined plotting.")
            return

        common_metrics = set(available_metric_columns(raw_dataset_payloads[0]["data"]))
        for payload in raw_dataset_payloads[1:]:
            common_metrics &= set(available_metric_columns(payload["data"]))

        available_order = [
            c
            for c in available_metric_columns(raw_dataset_payloads[0]["data"])
            if c in common_metrics
        ]
        metrics = select_metrics(available_order, args.mode)

        common_retrievers = set(raw_dataset_payloads[0]["data"]["retriever"].unique())
        for payload in raw_dataset_payloads[1:]:
            common_retrievers &= set(payload["data"]["retriever"].unique())

        if not common_retrievers:
            print("[error] No common retriever keys found across the combined datasets.")
            return

        ordered_retrievers = [
            r
            for r in ["bm25", "bge", "qwen3"]
            if r in common_retrievers
        ] + sorted(common_retrievers - {"bm25", "bge", "qwen3"})

        figures_dir = ROOT_DIR / args.combined_output_dir

        print(f"\nCombined datasets: {args.combine_datasets}")
        print(f"Retrievers to plot: {ordered_retrievers}")
        print(f"Metrics to plot ({args.mode}): {metrics}")
        print(f"Saving to: {figures_dir.relative_to(ROOT_DIR)}\n")

        for retriever_key in ordered_retrievers:
            dataset_payloads = []

            for payload in raw_dataset_payloads:
                retriever_data = payload["data"][
                    payload["data"]["retriever"] == retriever_key
                ]

                dataset_payloads.append(
                    {
                        "dataset_key": payload["dataset_key"],
                        "label": payload["label"],
                        "data": retriever_data,
                        "k": payload["k"],
                    }
                )

            # If the user selected exactly one retriever with --retriever, keep
            # the clean paper-friendly filename: combined_reranker_<metric>.pdf.
            # Otherwise include the retriever key to avoid overwriting files.
            if args.retriever:
                output_prefix = "combined_reranker"
            else:
                output_prefix = f"combined_reranker_{retriever_key}"

            print(f"Retriever : {retriever_key}")

            for metric in metrics:
                show_legend = not args.no_legend and metric not in no_legend_metrics

                plot_metric_combined_datasets(
                    dataset_payloads=dataset_payloads,
                    metric=metric,
                    figures_dir=figures_dir,
                    formats=args.format,
                    output_prefix=output_prefix,
                    ymin=args.ymin,
                    ymax=args.ymax,
                    share_y_axis=not args.independent_y_axis,
                    show_legend=show_legend,
                    legend_fontsize=args.legend_fontsize,
                    legend_title_fontsize=args.legend_title_fontsize,
                )

        print(
            f"\nDone: combined reranker charts generated for "
            f"{', '.join(args.combine_datasets)}."
        )
        return

    dataset_cfgs = (
        {args.dataset: config["datasets"][args.dataset]}
        if args.dataset
        else config["datasets"]
    )

    for dataset_key in dataset_cfgs:
        roots = dataset_retriever_root(
            config=config,
            dataset_key=dataset_key,
            retriever_key=args.retriever,
        )

        if roots is None:
            continue

        results_root, retriever_root, forced_retriever_dirname = roots

        print(f"\n{'=' * 60}")
        print(f"Dataset : {dataset_key}")
        print(f"Scanning: {retriever_root.relative_to(ROOT_DIR)}")

        try:
            data, k = collect_data(
                retriever_root,
                forced_retriever_dirname=forced_retriever_dirname,
            )

        except ValueError as exc:
            print(f"  [error] {exc}")
            continue

        available_metrics = available_metric_columns(data)
        metrics = select_metrics(available_metrics, args.mode)

        for retriever_key in sorted(data["retriever"].unique()):
            retriever_data = data[data["retriever"] == retriever_key]

            figures_dir = results_to_figures_path(
                results_root,
                retriever_root,
                retriever_key,
            )

            print(f"Retriever : {retriever_key}")
            print(f"Metrics to plot ({args.mode}): {metrics}")
            print(f"Saving to: {figures_dir.relative_to(ROOT_DIR)}\n")

            for metric in metrics:
                show_legend = not args.no_legend and metric not in no_legend_metrics

                plot_metric_by_reranker(
                    data=retriever_data,
                    metric=metric,
                    figures_dir=figures_dir,
                    dataset_key=dataset_key,
                    formats=args.format,
                    k=k,
                    ymin=args.ymin,
                    ymax=args.ymax,
                    show_legend=show_legend,
                    legend_fontsize=args.legend_fontsize,
                    legend_title_fontsize=args.legend_title_fontsize,
                )

            print(
                f"\nDone: {len(metrics)} charts generated for "
                f"'{dataset_key}' / '{retriever_key}'."
            )


if __name__ == "__main__":
    main()
