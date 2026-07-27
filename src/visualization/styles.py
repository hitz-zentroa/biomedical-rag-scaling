"""
styles.py
Shared visual constants and helpers for all plotting scripts.
Import with:  from src.visualization.styles import *  (or selective imports)
"""

import matplotlib as mpl


# ----------------------------------------------------------
# METRIC REGISTRY
# ----------------------------------------------------------
METRIC_LABELS: dict[str, str] = {
    "micro_recall": "Micro Recall",
    "macro_recall": "Macro Recall",
    "mrr":          "MRR (Mean Reciprocal Rank)",
    "hit_rate":     "Hit Rate",
    "ndcg":         "NDCG",
}

MAIN_METRICS: set[str] = {
    "macro_recall",
    "ndcg",
}

APPENDIX_METRICS: set[str] = {
    "micro_recall",
    "mrr",
    "hit_rate",
}

LOG_SCALE_METRICS: set[str] = set()


# ----------------------------------------------------------
# CORPUS SIZES
# ----------------------------------------------------------
CORPUS_SIZE_ORDER: list[str] = [
    "control", "tiny", "small", "medium", "large", "full"
]
CORPUS_SIZE_ORDER_BY_DATASET: dict[str, list[str]] = {
    "miriad": ["control", "tiny", "small", "medium", "large"],
    "pubmed": ["control", "tiny", "small", "medium", "large", "full"],
}


# ----------------------------------------------------------
# GRANULARITY
# ----------------------------------------------------------
GRANULARITY_LABELS: dict[str, str] = {
    "abstracts": "Abstract",
    "fulltext":  "Full-text",
    "treerag":   "TreeRAG",
}

# Paper palette.
# Black is reserved for axes, oracle lines, and reference elements.
GRANULARITY_COLORS: dict[str, str] = {
    "abstracts": "#46298E",   # Indigo Velvet
    "fulltext":  "#8D3E2B",   # Reddish Brown
    "treerag":   "#35834C",   # Sea Green
}

GRANULARITY_ORDER: list[str] = ["abstracts", "fulltext", "treerag"]


# Optional hatch patterns for greyscale print submissions.
USE_HATCHES: bool = False

GRANULARITY_HATCHES: dict[str, str] = {
    "abstracts": "",
    "fulltext":  "////",
    "treerag":   "....",
}


# ----------------------------------------------------------
# RETRIEVER MODELS
# ----------------------------------------------------------
MODEL_ORDER: list[str] = ["bm25", "bge", "qwen3"]

MODEL_DISPLAY_LABELS: dict[str, str] = {
    "bm25":  "BM25",
    "bge":   "BGE-base-en-v1.5",
    "qwen3": "Qwen3-Embedding-8B",
}

MODEL_EDGE_COLORS: dict[str, str] = {
    "bm25":  "#4F4F4F",
    "bge":   "#C28221",
    "qwen3": "#527DA3",
}


# ----------------------------------------------------------
# RERANKER MODELS
# ----------------------------------------------------------
RERANKER_ORDER: list[str] = [
    "bge-reranker",
    "cross-encoder",
    "qwen3-reranker",
]

RERANKER_DISPLAY_LABELS: dict[str, str] = {
    "no-reranker":    "No-Reranker",
    "bge-reranker":   "BGE-Reranker-v2-M3",
    "jina-reranker":  "Jina-Reranker-v3",
    "qwen3-reranker": "Qwen3-Reranker-8B",
}


# ----------------------------------------------------------
# FIGURE AESTHETICS  (publication-grade)
# ----------------------------------------------------------
RCPARAMS: dict = {
    # Resolution and editable vector output
    "figure.dpi":           150,
    "savefig.dpi":          600,
    "pdf.fonttype":         42,
    "ps.fonttype":          42,
    "svg.fonttype":         "none",

    # Font
    "font.family":          "sans-serif",
    "font.sans-serif":      ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size":            8.4,
    "axes.labelsize":       9.3,
    "axes.titlesize":       10.2,
    "axes.titleweight":     "bold",
    "xtick.labelsize":      8.0,
    "ytick.labelsize":      8.0,
    "legend.fontsize":      8.0,
    "legend.title_fontsize": 8.0,

    # Spines
    "axes.spines.top":      False,
    "axes.spines.right":    False,
    "axes.spines.left":     True,
    "axes.spines.bottom":   True,
    "axes.linewidth":       0.75,

    # Grid
    "axes.grid":            True,
    "axes.grid.axis":       "y",
    "grid.linestyle":       "-",
    "grid.linewidth":       0.40,
    "grid.alpha":           0.35,
    "grid.color":           "#CFCFCF",
    "axes.axisbelow":       True,

    # Ticks
    "xtick.direction":      "out",
    "ytick.direction":      "out",
    "xtick.major.size":     2.4,
    "ytick.major.size":     2.4,
    "xtick.major.width":    0.65,
    "ytick.major.width":    0.65,

    # Legend
    "legend.frameon":       True,
    "legend.framealpha":    1.0,
    "legend.fancybox":      False,
    "legend.edgecolor":     "#D9D9D9",
    "legend.facecolor":     "white",
    "legend.borderpad":     0.35,
    "legend.labelspacing":  0.45,
    "legend.handlelength":  1.6,
    "legend.handleheight":  0.8,
    "legend.handletextpad": 0.6,
    "legend.columnspacing": 1.0,
    "legend.borderaxespad": 0.0,

    # Background
    "figure.facecolor":     "white",
    "axes.facecolor":       "white",
}


# ----------------------------------------------------------
# BAR DEFAULTS
# ----------------------------------------------------------
BAR_GROUP_WIDTH: float = 0.78
BAR_EDGE_COLOR:  str   = "white"
BAR_LINEWIDTH:   float = 0.7
BAR_ALPHA:       float = 0.88


# ----------------------------------------------------------
# HELPERS
# ----------------------------------------------------------
def apply_style() -> None:
    """Apply RCPARAMS globally. Call once at the top of each plotting script."""
    mpl.rcParams.update(RCPARAMS)


def figure_width(n_sizes: int, n_models: int, min_width: float = 7.0) -> float:
    """Heuristic figure width in inches."""
    return max(min_width, n_sizes * n_models * 0.65 + 1.8)


def apply_hatch(bar_container, granularity: str) -> None:
    """Apply hatch pattern to a bar container for greyscale printing."""
    if not USE_HATCHES:
        return

    hatch = GRANULARITY_HATCHES.get(granularity, "")

    for patch in bar_container:
        patch.set_hatch(hatch)
        patch.set_linewidth(0.4)