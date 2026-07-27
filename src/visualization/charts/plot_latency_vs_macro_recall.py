import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter

from src.config.loader import load_config
from src.visualization.styles import (
    apply_style,
    MODEL_ORDER,
    MODEL_DISPLAY_LABELS,
    MODEL_EDGE_COLORS,
    RERANKER_ORDER,
    RERANKER_DISPLAY_LABELS,
)

ROOT_DIR = Path(__file__).resolve().parents[3]
TARGET_K = 5

apply_style()


RERANKER_MARKERS = {
    "bge-reranker": "^",
    "jina-reranker": "s",
    "qwen3-reranker": "D",
    "cross-encoder": "P",
}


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


def display_retriever_name(retriever_key: str, retriever_full_name: str) -> str:
    return MODEL_DISPLAY_LABELS.get(retriever_key, retriever_full_name)


def display_reranker_name(reranker_key: str, reranker_full_name: str) -> str:
    return RERANKER_DISPLAY_LABELS.get(reranker_key, reranker_full_name)


def ordered_retriever_keys(records: list[dict]) -> list[str]:
    present = {record["retriever"] for record in records}

    ordered = [r for r in MODEL_ORDER if r in present]
    extras = sorted(present - set(ordered))

    return ordered + extras


def ordered_reranker_keys(records: list[dict]) -> list[str]:
    present = {
        rr["reranker"]
        for record in records
        for rr in record["rerankers"]
    }

    preferred_order = [
        "bge-reranker",
        "jina-reranker",
        "qwen3-reranker",
        "cross-encoder",
    ]

    combined_order = []

    for r in preferred_order + list(RERANKER_ORDER):
        if r not in combined_order:
            combined_order.append(r)

    ordered = [r for r in combined_order if r in present]
    extras = sorted(present - set(ordered))

    return ordered + extras


def select_row_for_k(df: pd.DataFrame, target_k: int, csv_path: Path) -> pd.Series:
    for k_col in ("k", "k_context", "k_retrieval"):
        if k_col not in df.columns:
            continue

        numeric_k = pd.to_numeric(df[k_col], errors="coerce")
        match = df[numeric_k == target_k]

        if not match.empty:
            return match.iloc[0]

    print(f"  [warn] k={target_k} not found in {csv_path}, using last row instead.")
    return df.iloc[-1]


def get_required_float(row: pd.Series, col: str, csv_path: Path) -> float:
    if col not in row.index:
        raise KeyError(f"Missing required column '{col}' in {csv_path}")

    return float(row[col])


def get_latency_total(row: pd.Series, csv_path: Path) -> float:
    """
    For retriever-only results, latency_ms_per_query_mean and
    latency_retrieval_ms_per_query_mean should normally be equivalent.

    We prefer latency_ms_per_query_mean and fall back to retrieval latency
    for older CSVs.
    """
    if "latency_ms_per_query_mean" in row.index:
        return float(row["latency_ms_per_query_mean"])

    if "latency_retrieval_ms_per_query_mean" in row.index:
        return float(row["latency_retrieval_ms_per_query_mean"])

    raise KeyError(
        f"Missing latency column in {csv_path}. Expected either "
        "'latency_ms_per_query_mean' or "
        "'latency_retrieval_ms_per_query_mean'."
    )


def get_latency_rerank(row: pd.Series, csv_path: Path) -> float:
    """
    For reranker results, we want only the reranking latency.

    Preferred:
        latency_rerank_ms_per_query_mean

    Fallback:
        latency_ms_per_query_mean - latency_retrieval_ms_per_query_mean
    """
    if "latency_rerank_ms_per_query_mean" in row.index:
        return float(row["latency_rerank_ms_per_query_mean"])

    if (
        "latency_ms_per_query_mean" in row.index
        and "latency_retrieval_ms_per_query_mean" in row.index
    ):
        return float(
            row["latency_ms_per_query_mean"]
            - row["latency_retrieval_ms_per_query_mean"]
        )

    raise KeyError(
        f"Missing rerank latency column in {csv_path}. Expected "
        "'latency_rerank_ms_per_query_mean', or total + retrieval latency."
    )


def read_base_metrics(csv_path: Path, target_k: int) -> dict:
    df = pd.read_csv(csv_path)
    row = select_row_for_k(df, target_k, csv_path)

    return {
        "macro_recall": get_required_float(row, "macro_recall", csv_path),
        "latency_total": get_latency_total(row, csv_path),
    }


def read_reranker_metrics(csv_path: Path, target_k: int) -> dict:
    df = pd.read_csv(csv_path)
    row = select_row_for_k(df, target_k, csv_path)

    return {
        "macro_recall": get_required_float(row, "macro_recall", csv_path),
        "latency_rerank": get_latency_rerank(row, csv_path),
    }


def extract_corpus_size(corpus_name: str) -> str | None:
    parts = corpus_name.lower().split("_")

    for size in ("control", "tiny", "small", "medium", "large", "full"):
        if size in parts:
            return size

    return None


def extract_granularity(corpus_name: str) -> str | None:
    parts = corpus_name.lower().split("_")

    for granularity in ("abstracts", "fulltext", "treerag"):
        if granularity in parts:
            return granularity

    return None


def is_selected_corpus(
    corpus_name: str,
    corpus_name_exact: str | None,
    corpus_size: str | None,
    granularity: str | None,
) -> bool:
    if corpus_name_exact is not None:
        return corpus_name == corpus_name_exact

    parsed_size = extract_corpus_size(corpus_name)
    parsed_granularity = extract_granularity(corpus_name)

    if corpus_size is not None and parsed_size != corpus_size:
        return False

    if granularity is not None and parsed_granularity != granularity:
        return False

    return True


def results_to_figures_path(results_root: Path) -> Path:
    relative = results_root.relative_to(ROOT_DIR / "results")
    return ROOT_DIR / "reports" / "figures" / relative / "latency_vs_macro_recall"


def keep_retriever(
    retriever_key: str,
    retriever_full_name: str,
    allowed_retrievers: set[str] | None,
) -> bool:
    if allowed_retrievers is None:
        return True

    return (
        retriever_key in allowed_retrievers
        or retriever_full_name in allowed_retrievers
    )


def keep_reranker(
    reranker_key: str,
    reranker_full_name: str,
    allowed_rerankers: set[str] | None,
) -> bool:
    if allowed_rerankers is None:
        return True

    return (
        reranker_key in allowed_rerankers
        or reranker_full_name in allowed_rerankers
    )


def collect_data(
    retriever_root: Path,
    query_backend: str | None,
    corpus_name_exact: str | None,
    corpus_size: str | None,
    granularity: str | None,
    target_k: int,
    allowed_retrievers: set[str] | None = None,
    allowed_rerankers: set[str] | None = None,
) -> dict[str, list[dict]]:
    """
    Expected structure:

    results/medaesmcqa/retriever/
      <retriever>/
        elasticsearch/
          <corpus>/
            results.csv
            <reranker>/
              results.csv

    Base retriever point:
        <corpus>/results.csv

    Reranker destination point:
        <corpus>/<reranker>/results.csv

    Reranker adjusted x:
        base_retriever_latency + reranker_only_latency
    """
    grouped_data: dict[str, list[dict]] = {}

    for model_dir in sorted(p for p in retriever_root.iterdir() if p.is_dir()):
        retriever_key = short_model_name(model_dir.name)
        retriever_full_name = model_dir.name

        if not keep_retriever(
            retriever_key=retriever_key,
            retriever_full_name=retriever_full_name,
            allowed_retrievers=allowed_retrievers,
        ):
            continue

        if query_backend is not None:
            query_dirs = [model_dir / query_backend]
        else:
            query_dirs = [p for p in model_dir.iterdir() if p.is_dir()]

        for query_dir in query_dirs:
            if not query_dir.exists() or not query_dir.is_dir():
                continue

            for corpus_dir in sorted(p for p in query_dir.iterdir() if p.is_dir()):
                corpus_name = corpus_dir.name

                if not is_selected_corpus(
                    corpus_name=corpus_name,
                    corpus_name_exact=corpus_name_exact,
                    corpus_size=corpus_size,
                    granularity=granularity,
                ):
                    continue

                base_csv = corpus_dir / "results.csv"

                if not base_csv.exists():
                    print(f"  [skip] Missing base results: {base_csv}")
                    continue

                try:
                    base_metrics = read_base_metrics(base_csv, target_k)

                except Exception as exc:
                    print(f"  [skip] Could not read base results from {base_csv}: {exc}")
                    continue

                record = {
                    "retriever": retriever_key,
                    "retriever_full_name": retriever_full_name,
                    "retriever_label": display_retriever_name(
                        retriever_key,
                        retriever_full_name,
                    ),
                    "query_backend": query_dir.name,
                    "corpus_name": corpus_name,
                    "base_latency": base_metrics["latency_total"],
                    "base_macro_recall": base_metrics["macro_recall"],
                    "base_path": base_csv,
                    "rerankers": [],
                }

                for reranker_dir in sorted(p for p in corpus_dir.iterdir() if p.is_dir()):
                    reranker_csv = reranker_dir / "results.csv"

                    if not reranker_csv.exists():
                        continue

                    reranker_key = short_reranker_name(reranker_dir.name)
                    reranker_full_name = reranker_dir.name

                    if not keep_reranker(
                        reranker_key=reranker_key,
                        reranker_full_name=reranker_full_name,
                        allowed_rerankers=allowed_rerankers,
                    ):
                        continue

                    try:
                        reranker_metrics = read_reranker_metrics(
                            reranker_csv,
                            target_k,
                        )

                    except Exception as exc:
                        print(
                            f"  [skip] Could not read reranker results "
                            f"from {reranker_csv}: {exc}"
                        )
                        continue

                    adjusted_total_latency = (
                        base_metrics["latency_total"]
                        + reranker_metrics["latency_rerank"]
                    )

                    record["rerankers"].append(
                        {
                            "reranker": reranker_key,
                            "reranker_full_name": reranker_full_name,
                            "reranker_label": display_reranker_name(
                                reranker_key,
                                reranker_full_name,
                            ),
                            "macro_recall": reranker_metrics["macro_recall"],
                            "latency_total_adjusted": adjusted_total_latency,
                            "latency_rerank_only": reranker_metrics["latency_rerank"],
                            "path": reranker_csv,
                        }
                    )

                grouped_data.setdefault(corpus_name, []).append(record)

    if not grouped_data:
        raise ValueError(
            f"No valid results found under {retriever_root}. "
            f"corpus_name_exact={corpus_name_exact}, "
            f"corpus_size={corpus_size}, granularity={granularity}"
        )

    return grouped_data


def plot_latency_vs_macro_recall(
    records: list[dict],
    corpus_name: str,
    figures_dir: Path,
    dataset_key: str,
    formats: list[str],
    k: int,
    xscale: str = "log",
) -> None:
    if not records:
        print(f"  [skip] No records to plot for corpus: {corpus_name}")
        return

    ordered_retrievers = ordered_retriever_keys(records)
    ordered_rerankers = ordered_reranker_keys(records)

    retriever_color_by_key = {
        retriever_key: MODEL_EDGE_COLORS.get(retriever_key, "#666666")
        for retriever_key in ordered_retrievers
    }

    fig, ax = plt.subplots(figsize=(9.2, 5.25), constrained_layout=False)

    all_x = []
    all_y = []

    records_sorted = sorted(
        records,
        key=lambda r: ordered_retrievers.index(r["retriever"])
        if r["retriever"] in ordered_retrievers
        else 999,
    )

    for record in records_sorted:
        retriever_key = record["retriever"]
        color = retriever_color_by_key.get(retriever_key, "#666666")

        x_base = record["base_latency"]
        y_base = record["base_macro_recall"]

        all_x.append(x_base)
        all_y.append(y_base)

        # Base retriever point: hollow circle.
        ax.scatter(
            [x_base],
            [y_base],
            s=145,
            marker="o",
            facecolors="white",
            edgecolors=color,
            linewidths=2.2,
            zorder=7,
        )

        # Keep only retriever labels in the plot.
        ax.annotate(
            record["retriever_label"],
            (x_base, y_base),
            xytext=(-8, 6),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=9.0,
            color=color,
            fontweight="bold",
            zorder=10,
        )

        rerankers_sorted = sorted(
            record["rerankers"],
            key=lambda rr: ordered_rerankers.index(rr["reranker"])
            if rr["reranker"] in ordered_rerankers
            else 999,
        )

        for rr in rerankers_sorted:
            x_rr = rr["latency_total_adjusted"]
            y_rr = rr["macro_recall"]

            all_x.append(x_rr)
            all_y.append(y_rr)

            marker = RERANKER_MARKERS.get(rr["reranker"], "o")

            # Softer arrows to reduce visual clutter.
            ax.annotate(
                "",
                xy=(x_rr, y_rr),
                xytext=(x_base, y_base),
                arrowprops=dict(
                    arrowstyle="->",
                    color=color,
                    lw=1.15,
                    alpha=0.62,
                    shrinkA=5,
                    shrinkB=5,
                ),
                zorder=2,
            )

            # Reranker point: filled marker, same color as retriever trajectory.
            ax.scatter(
                [x_rr],
                [y_rr],
                s=82,
                marker=marker,
                color=color,
                edgecolors="white",
                linewidths=0.8,
                zorder=8,
            )

    if not all_x or not all_y:
        print(f"  [skip] Plot has no points for corpus: {corpus_name}")
        plt.close(fig)
        return

    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)

    x_span = max(max_x - min_x, 1.0)
    y_span = max(max_y - min_y, 0.03)

    using_log_scale = xscale == "log"

    if using_log_scale:
        positive_x = [x for x in all_x if x > 0]

        if not positive_x:
            print(
                "  [warn] Cannot use log x-scale because all x values are <= 0. "
                "Falling back to linear."
            )
            using_log_scale = False
            xscale = "linear"

        else:
            ax.set_xscale("log")

            log_min_x = min(positive_x)
            log_max_x = max(positive_x)

            ax.set_xlim(
                max(log_min_x * 0.55, 1e-3),
                log_max_x * 1.35,
            )

            # Readable tick labels, not scientific notation.
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.ticklabel_format(axis="x", style="plain")

    if not using_log_scale:
        ax.set_xlim(
            max(0.0, min_x - 0.08 * x_span),
            max_x + 0.18 * x_span,
        )

    ax.set_ylim(
        max(0.0, min_y - 0.12 * y_span),
        min(1.02, max_y + 0.18 * y_span),
    )

    ax.set_xlabel("Latency (ms/query)", fontsize=9.8)
    ax.set_ylabel("Macro Recall@5", fontsize=9.8)

    # No title: cleaner paper-style figure.
    ax.grid(
        True,
        axis="both",
        color="#D7D7D7",
        linewidth=0.5,
        alpha=0.45,
    )

    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    # ------------------------------------------------------------
    # Top legend: rerankers only. Retriever names are labeled
    # directly next to their hollow-circle baseline points.
    # ------------------------------------------------------------
    reranker_handles = []

    for reranker_key in ordered_rerankers:
        label = RERANKER_DISPLAY_LABELS.get(reranker_key, reranker_key)

        reranker_handles.append(
            Line2D(
                [0],
                [0],
                marker=RERANKER_MARKERS.get(reranker_key, "o"),
                linestyle="None",
                color="black",
                markerfacecolor="black",
                markeredgecolor="black",
                markersize=7,
                label=label,
            )
        )

    if reranker_handles:
        legend_rerankers = fig.legend(
            handles=reranker_handles,
            title="Reranker",
            loc="upper right",
            bbox_to_anchor=(0.98, 0.955),
            ncol=max(1, len(reranker_handles)),
            frameon=True,
            fancybox=False,
            framealpha=1.0,
            fontsize=9.0,
            title_fontsize=9.6,
            columnspacing=1.15,
            handletextpad=0.55,
            borderpad=0.35,
        )

        legend_rerankers.get_frame().set_edgecolor("#D9D9D9")
        legend_rerankers.get_frame().set_linewidth(0.8)
        legend_rerankers.get_frame().set_facecolor("white")

    # Leave room at the top for the single reranker legend.
    fig.tight_layout(rect=(0.02, 0.03, 0.98, 0.87))

    figures_dir.mkdir(parents=True, exist_ok=True)

    safe_corpus_name = corpus_name.replace("/", "_").replace(" ", "_")
    scale_suffix = f"_{xscale}"

    for fmt in formats:
        out_path = (
            figures_dir
            / f"latency_vs_macro_recall__{safe_corpus_name}{scale_suffix}.{fmt}"
        )

        fig.savefig(
            out_path,
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.04,
        )

        print(f"  ✓ {out_path.relative_to(ROOT_DIR)}")

    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generates scatter plots of latency vs macro recall for retrievers "
            "and rerankers, drawing arrows from each retriever base point to "
            "its reranker variants."
        )
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="medaesmcqa",
        help="Dataset key to process. Default: medaesmcqa",
    )

    parser.add_argument(
        "--query-backend",
        type=str,
        default="elasticsearch",
        help="Query backend folder to use. Default: elasticsearch",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=TARGET_K,
        help=f"Target k value. Default: {TARGET_K}",
    )

    parser.add_argument(
        "--corpus-name-exact",
        type=str,
        default="pubmed_full_abstracts",
        help=(
            "Exact corpus folder name to plot. "
            "Default: pubmed_full_abstracts. "
            "Use an empty string '' to disable exact matching and use "
            "--corpus-size / --granularity instead."
        ),
    )

    parser.add_argument(
        "--corpus-size",
        type=str,
        default=None,
        choices=["control", "tiny", "small", "medium", "large", "full"],
        help=(
            "Optional corpus size filter. Used only when "
            "--corpus-name-exact is an empty string ''."
        ),
    )

    parser.add_argument(
        "--granularity",
        type=str,
        default=None,
        choices=["abstracts", "fulltext", "treerag"],
        help=(
            "Optional granularity filter. Used only when "
            "--corpus-name-exact is an empty string ''."
        ),
    )

    parser.add_argument(
        "--retrievers",
        nargs="+",
        default=None,
        help=(
            "Optional list of retrievers to keep. You can use short keys "
            "such as bm25, bge, qwen3, or full directory names."
        ),
    )

    parser.add_argument(
        "--rerankers",
        nargs="+",
        default=None,
        help=(
            "Optional list of rerankers to keep. You can use short keys "
            "such as bge-reranker, jina-reranker, qwen3-reranker, "
            "or full directory names."
        ),
    )

    parser.add_argument(
        "--xscale",
        type=str,
        default="log",
        choices=["linear", "log"],
        help="X-axis scale for latency. Default: log",
    )

    parser.add_argument(
        "--format",
        nargs="+",
        default=["png", "pdf"],
        choices=["png", "pdf", "svg"],
        help="Output format(s).",
    )

    args = parser.parse_args()

    # Allows:
    #   --corpus-name-exact ""
    # so corpus-size / granularity filters can be used instead.
    if args.corpus_name_exact == "":
        args.corpus_name_exact = None

    config = load_config(ROOT_DIR)

    if args.dataset not in config["datasets"]:
        raise ValueError(
            f"Dataset '{args.dataset}' not found in config['datasets']."
        )

    dataset_cfg = config["datasets"][args.dataset]
    results_root = ROOT_DIR / dataset_cfg["results"]

    if not results_root.exists():
        raise ValueError(
            f"Results root not found for dataset '{args.dataset}': {results_root}"
        )

    retriever_root = results_root / "retriever"

    if not retriever_root.exists():
        raise ValueError(f"No retriever/ folder under: {results_root}")

    figures_dir = results_to_figures_path(results_root)

    print(f"\n{'=' * 60}")
    print(f"Dataset : {args.dataset}")
    print(f"Scanning: {retriever_root.relative_to(ROOT_DIR)}")
    print(f"Query backend : {args.query_backend}")
    print(f"k : {args.k}")
    print(f"Exact corpus : {args.corpus_name_exact}")
    print(f"Corpus size filter : {args.corpus_size}")
    print(f"Granularity filter : {args.granularity}")
    print(f"X scale : {args.xscale}")
    print(f"Saving to : {figures_dir.relative_to(ROOT_DIR)}\n")

    grouped_data = collect_data(
        retriever_root=retriever_root,
        query_backend=args.query_backend,
        corpus_name_exact=args.corpus_name_exact,
        corpus_size=args.corpus_size,
        granularity=args.granularity,
        target_k=args.k,
        allowed_retrievers=set(args.retrievers) if args.retrievers else None,
        allowed_rerankers=set(args.rerankers) if args.rerankers else None,
    )

    for corpus_name, records in sorted(grouped_data.items()):
        print(f"Plotting corpus: {corpus_name}")

        plot_latency_vs_macro_recall(
            records=records,
            corpus_name=corpus_name,
            figures_dir=figures_dir,
            dataset_key=args.dataset,
            formats=args.format,
            k=args.k,
            xscale=args.xscale,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()