import pandas as pd
from openpyxl.styles import Font, PatternFill, Border, Side, Alignment
from openpyxl.utils import get_column_letter
from openpyxl.chart import BarChart, Reference
from pathlib import Path

from src.config.loader import load_config
from src.visualization.styles import (
    CORPUS_SIZE_ORDER,
    GRANULARITY_LABELS,
    GRANULARITY_ORDER,
    MODEL_ORDER,
    MODEL_DISPLAY_LABELS,
    RERANKER_ORDER,
    RERANKER_DISPLAY_LABELS,
    MAIN_METRICS,
    APPENDIX_METRICS,
    METRIC_LABELS,
)

# ==========================================================
# SETUP
# ==========================================================
ROOT_DIR = Path(__file__).resolve().parents[1]

NON_METRIC_COLS = {"k", "k_context", "k_retrieval"}

TARGET_K_RETRIEVER = 100
TARGET_K_RERANKER  = 5


# ==========================================================
# HELPERS  (mirrors plot scripts)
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


def short_model_name(model_dirname: str) -> str:
    lower = model_dirname.lower()
    if "bm25"  in lower: return "bm25"
    if "qwen3" in lower or "qwen-3" in lower: return "qwen3"
    if "bge"   in lower: return "bge"
    return model_dirname.split("_")[-1].split("/")[-1]


def short_reranker_name(reranker_dirname: str) -> str:
    lower = reranker_dirname.lower()
    if "qwen3" in lower or "qwen-3" in lower:            return "qwen3-reranker"
    if "bge-reranker" in lower or ("bge" in lower and "reranker" in lower): return "bge-reranker"
    if "cross-encoder" in lower or "crossencoder" in lower: return "cross-encoder"
    if "jina" in lower:                                  return "jina-reranker"
    return reranker_dirname.replace("/", "_").split("_")[-1].lower()


def sort_key_size(size: str) -> int:
    try:    return CORPUS_SIZE_ORDER.index(size)
    except: return 999


def sort_key_gran(gran: str) -> int:
    try:    return GRANULARITY_ORDER.index(gran)
    except: return 999


# ==========================================================
# STYLING
# ==========================================================
_THIN  = Side(border_style="thin",   color="000000")
_MED   = Side(border_style="medium", color="000000")

HEADER_FILL   = PatternFill("solid", fgColor="2F4F8F")   # dark blue
SUBHEAD_FILL  = PatternFill("solid", fgColor="4472C4")   # medium blue
ALT_ROW_FILL  = PatternFill("solid", fgColor="EEF3FB")   # light blue
BEST_FILL     = PatternFill("solid", fgColor="C6EFCE")   # green highlight
FONT_WHITE    = Font(name="Arial", bold=True, color="FFFFFF", size=10)
FONT_BOLD     = Font(name="Arial", bold=True, size=10)
FONT_NORMAL   = Font(name="Arial", size=10)
CENTRE        = Alignment(horizontal="center", vertical="center")
BORDER_ALL    = Border(top=_THIN, left=_THIN, right=_THIN, bottom=_THIN)
BORDER_OUTER  = Border(top=_MED,  left=_MED,  right=_MED,  bottom=_MED)


def _cell(ws, row, col):
    return ws.cell(row=row, column=col)


def _style_header_row(ws, row, ncols, start_col=1):
    for c in range(start_col, start_col + ncols):
        cell = _cell(ws, row, c)
        cell.font   = FONT_WHITE
        cell.fill   = HEADER_FILL
        cell.border = BORDER_ALL
        cell.alignment = CENTRE


def _style_subheader_row(ws, row, ncols, start_col=1):
    for c in range(start_col, start_col + ncols):
        cell = _cell(ws, row, c)
        cell.font   = FONT_WHITE
        cell.fill   = SUBHEAD_FILL
        cell.border = BORDER_ALL
        cell.alignment = CENTRE


def _style_data_rows(ws, start_row, nrows, ncols, start_col=1, highlight_max_col=None):
    for r in range(start_row, start_row + nrows):
        fill = ALT_ROW_FILL if (r - start_row) % 2 == 1 else None
        for c in range(start_col, start_col + ncols):
            cell = _cell(ws, r, c)
            cell.font   = FONT_NORMAL
            cell.border = BORDER_ALL
            cell.alignment = CENTRE
            if fill:
                cell.fill = fill
            if isinstance(cell.value, float):
                cell.number_format = "0.0000"
            elif isinstance(cell.value, int):
                cell.number_format = "0"

    # highlight best value per metric column
    if highlight_max_col is not None:
        for c in highlight_max_col:
            best_val = None
            best_row = None
            for r in range(start_row, start_row + nrows):
                v = ws.cell(row=r, column=c).value
                if isinstance(v, (int, float)):
                    if best_val is None or v > best_val:
                        best_val, best_row = v, r
            if best_row:
                ws.cell(row=best_row, column=c).fill = BEST_FILL


def _autofit(ws, min_width=8, max_width=30):
    for col_cells in ws.columns:
        length = max(
            (len(str(cell.value)) if cell.value is not None else 0)
            for cell in col_cells
        )
        ws.column_dimensions[get_column_letter(col_cells[0].column)].width = min(
            max(length + 2, min_width), max_width
        )


# ==========================================================
# DATA COLLECTION
# ==========================================================
def _row_at_k(df: pd.DataFrame, target_k: int):
    if "k" in df.columns and target_k in df["k"].values:
        return df[df["k"] == target_k].iloc[0]
    if "k_context" in df.columns and target_k in df["k_context"].values:
        return df[df["k_context"] == target_k].iloc[0]
    return df.iloc[-1]


def collect_retriever_data(retriever_root: Path) -> pd.DataFrame:
    """
    Mirrors plot_retriever_metrics.py collect_data().
    Path: retriever_root/{model}/{engine}/{corpus}/results.csv
    """
    records = []
    for csv_path in sorted(retriever_root.glob("*/*/*/results.csv")):
        try:
            parts          = csv_path.relative_to(retriever_root).parts
            model_dirname  = parts[0]
            corpus_dirname = parts[2]
        except (ValueError, IndexError):
            continue

        corpus_size = extract_corpus_size(corpus_dirname)
        granularity = extract_granularity(corpus_dirname)
        model       = short_model_name(model_dirname)
        if corpus_size is None or granularity is None:
            continue

        df  = pd.read_csv(csv_path)
        row = _row_at_k(df, TARGET_K_RETRIEVER)

        record = {"model": model, "corpus_size": corpus_size, "granularity": granularity}
        for col in df.columns:
            if col not in NON_METRIC_COLS and pd.api.types.is_numeric_dtype(df[col]):
                record[col] = row[col]
        records.append(record)

    if not records:
        raise ValueError(f"No retriever results.csv found under: {retriever_root}")
    return pd.DataFrame(records)


def collect_reranker_data(retriever_root: Path) -> pd.DataFrame:
    """
    Mirrors plot_reranker_metrics.py collect_data().
    Path depth 4 (no reranker) or depth 5 (with reranker).
    """
    records = []
    for csv_path in sorted(retriever_root.rglob("results.csv")):
        try:
            parts = csv_path.relative_to(retriever_root).parts
            if len(parts) == 4:
                retriever_dirname = parts[0]; corpus_dirname = parts[2]; reranker_dirname = None
            elif len(parts) >= 5:
                retriever_dirname = parts[0]; corpus_dirname = parts[2]; reranker_dirname = parts[3]
            else:
                continue
        except (ValueError, IndexError):
            continue

        corpus_size = extract_corpus_size(corpus_dirname)
        granularity = extract_granularity(corpus_dirname)
        retriever   = short_model_name(retriever_dirname)
        reranker    = "no-reranker" if reranker_dirname is None else short_reranker_name(reranker_dirname)

        if corpus_size is None or granularity is None:
            continue

        df  = pd.read_csv(csv_path)
        row = _row_at_k(df, TARGET_K_RERANKER)

        record = {
            "retriever":   retriever,
            "reranker":    reranker,
            "corpus_size": corpus_size,
            "granularity": granularity,
        }
        for col in df.columns:
            if col not in NON_METRIC_COLS and pd.api.types.is_numeric_dtype(df[col]):
                record[col] = row[col]
        records.append(record)

    if not records:
        raise ValueError(f"No reranker results.csv found under: {retriever_root}")
    return pd.DataFrame(records)


# ==========================================================
# PIVOT BUILDER
# ==========================================================
def _build_pivot(data: pd.DataFrame, group_cols: list[str], metric: str) -> pd.DataFrame:
    """
    Returns a pivot: rows = (corpus_size x granularity), cols = group values.
    """
    sizes = [s for s in CORPUS_SIZE_ORDER if s in data["corpus_size"].unique()]
    grans = [g for g in GRANULARITY_ORDER   if g in data["granularity"].unique()]

    # collect unique group combos (e.g. model, or retriever+reranker)
    groups = (
        data[group_cols]
        .drop_duplicates()
        .apply(lambda r: " | ".join(str(r[c]) for c in group_cols), axis=1)
        .tolist()
    )

    rows = []
    for size in sizes:
        for gran in grans:
            row_label = f"{size.capitalize()} / {GRANULARITY_LABELS.get(gran, gran)}"
            row = {"Corpus size / Granularity": row_label}
            for group_key in groups:
                parts_dict = dict(zip(group_cols, group_key.split(" | ")))
                mask = (data["corpus_size"] == size) & (data["granularity"] == gran)
                for col, val in parts_dict.items():
                    mask &= (data[col] == val)
                sub = data[mask]
                row[group_key] = sub[metric].values[0] if not sub.empty else None
            rows.append(row)

    return pd.DataFrame(rows)


# ==========================================================
# CHART HELPER
# ==========================================================
def _add_bar_chart(ws, title: str, n_data_cols: int, n_data_rows: int,
                   start_row: int, start_col: int, anchor: str) -> None:
    chart = BarChart()
    chart.type        = "col"
    chart.title       = title
    chart.style       = 10
    chart.y_axis.title = "Score"
    chart.x_axis.title = "Corpus size / Granularity"
    chart.height      = 12
    chart.width       = 22
    chart.legend.position = "b"
    chart.grouping    = "clustered"

    # data cols: start_col+1 ... start_col+n_data_cols
    data_ref = Reference(
        ws,
        min_col=start_col + 1, max_col=start_col + n_data_cols,
        min_row=start_row,     max_row=start_row + n_data_rows,
    )
    cats = Reference(ws, min_col=start_col, min_row=start_row + 1,
                     max_row=start_row + n_data_rows)
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats)
    ws.add_chart(chart, anchor)


# ==========================================================
# SUMMARY SHEET
# ==========================================================
def _write_summary_sheet(writer, data: pd.DataFrame, group_cols: list[str],
                         metrics: list[str], sheet_name: str = "Summary") -> None:
    ws = writer.book.create_sheet(sheet_name)
    row_ptr = 1

    title_cell = ws.cell(row=row_ptr, column=1,
                         value=f"Summary — {sheet_name} (k={TARGET_K_RETRIEVER if 'model' in group_cols else TARGET_K_RERANKER})")
    title_cell.font = Font(name="Arial", bold=True, size=13, color="2F4F8F")
    row_ptr += 2

    for metric in metrics:
        if metric not in data.columns:
            continue

        display = METRIC_LABELS.get(metric, metric)
        ws.cell(row=row_ptr, column=1, value=display).font = Font(name="Arial", bold=True, size=11)
        row_ptr += 1

        pivot = _build_pivot(data, group_cols, metric)
        if pivot.empty:
            row_ptr += 2
            continue

        ncols = len(pivot.columns)
        nrows = len(pivot)

        # header
        for c_idx, col_name in enumerate(pivot.columns, start=1):
            cell = ws.cell(row=row_ptr, column=c_idx, value=col_name)
            cell.font      = FONT_WHITE if c_idx == 1 else FONT_WHITE
            cell.fill      = HEADER_FILL
            cell.border    = BORDER_ALL
            cell.alignment = CENTRE
        _style_header_row(ws, row_ptr, ncols)

        data_start_row = row_ptr + 1
        for r_idx, df_row in enumerate(pivot.itertuples(index=False), start=data_start_row):
            for c_idx, val in enumerate(df_row, start=1):
                ws.cell(row=r_idx, column=c_idx, value=val)

        metric_cols = list(range(2, ncols + 1))
        _style_data_rows(ws, data_start_row, nrows, ncols,
                         highlight_max_col=metric_cols)

        chart_anchor = get_column_letter(ncols + 2) + str(row_ptr)
        _add_bar_chart(ws, display, ncols - 1, nrows,
                       row_ptr, 1, chart_anchor)

        row_ptr = data_start_row + nrows + 3

    _autofit(ws)


# ==========================================================
# DETAIL SHEET (per-model or per-retriever/reranker combo)
# ==========================================================
def _write_detail_sheet(writer, subset: pd.DataFrame, sheet_name: str,
                        group_label: str, metrics: list[str]) -> None:
    ws = writer.book.create_sheet(sheet_name[:31])
    row_ptr = 1

    ws.cell(row=row_ptr, column=1, value=group_label).font = Font(
        name="Arial", bold=True, size=12, color="2F4F8F")
    row_ptr += 2

    sizes = [s for s in CORPUS_SIZE_ORDER if s in subset["corpus_size"].unique()]
    grans = [g for g in GRANULARITY_ORDER   if g in subset["granularity"].unique()]

    # Header row: Corpus size | Granularity | metric1 | metric2 | ...
    headers = ["Corpus size", "Granularity"] + [METRIC_LABELS.get(m, m) for m in metrics if m in subset.columns]
    for c_idx, h in enumerate(headers, 1):
        ws.cell(row=row_ptr, column=c_idx, value=h)
    _style_header_row(ws, row_ptr, len(headers))
    row_ptr += 1

    data_start = row_ptr
    for size in sizes:
        for gran in grans:
            sub = subset[(subset["corpus_size"] == size) & (subset["granularity"] == gran)]
            if sub.empty:
                continue
            row_vals = [size.capitalize(), GRANULARITY_LABELS.get(gran, gran)]
            for m in metrics:
                if m in subset.columns:
                    row_vals.append(sub[m].values[0] if not sub.empty else None)
            for c_idx, v in enumerate(row_vals, 1):
                ws.cell(row=row_ptr, column=c_idx, value=v)
            row_ptr += 1

    nrows = row_ptr - data_start
    if nrows > 0:
        metric_start_col = 3
        metric_end_col   = len(headers)
        _style_data_rows(ws, data_start, nrows, len(headers),
                         highlight_max_col=list(range(metric_start_col, metric_end_col + 1)))

    _autofit(ws)


# ==========================================================
# REPORT GENERATORS
# ==========================================================
def generate_retriever_report(dataset_key: str, data: pd.DataFrame,
                              reports_root: Path, mode: str = "main") -> None:
    pool    = MAIN_METRICS if mode == "main" else APPENDIX_METRICS if mode == "appendix" else None
    metrics = [m for m in data.columns if m not in {"model", "corpus_size", "granularity"} | NON_METRIC_COLS]
    if pool:
        metrics = [m for m in metrics if m in pool]

    out_dir = reports_root / "retriever" / dataset_key
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{dataset_key}_retriever_{mode}.xlsx"

    models = [m for m in MODEL_ORDER if m in data["model"].unique()] \
           + sorted(set(data["model"].unique()) - set(MODEL_ORDER))

    with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
        # Remove any default sheets pandas/openpyxl may have created
        for name in list(writer.book.sheetnames):
            del writer.book[name]

        _write_summary_sheet(writer, data, ["model"], metrics, sheet_name="Summary")

        for model in models:
            display = MODEL_DISPLAY_LABELS.get(model, model.upper())
            _write_detail_sheet(
                writer, data[data["model"] == model],
                sheet_name=display[:31],
                group_label=f"Retriever: {display}",
                metrics=metrics,
            )

    print(f"  ✓ Retriever report: {out_file.relative_to(ROOT_DIR)}")


def generate_reranker_report(dataset_key: str, retriever_key: str,
                             data: pd.DataFrame, reports_root: Path,
                             mode: str = "main") -> None:
    pool    = MAIN_METRICS if mode == "main" else APPENDIX_METRICS if mode == "appendix" else None
    metrics = [m for m in data.columns
               if m not in {"retriever", "reranker", "corpus_size", "granularity"} | NON_METRIC_COLS]
    if pool:
        metrics = [m for m in metrics if m in pool]

    out_dir = reports_root / "reranker" / dataset_key / retriever_key
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{dataset_key}_{retriever_key}_reranker_{mode}.xlsx"

    NO_RERANKER_KEY = "no-reranker"
    DESIRED_ORDER   = ["bge-reranker", "jina-reranker", "qwen3-reranker"]
    present         = set(data["reranker"].unique())
    rerankers = (
        ([NO_RERANKER_KEY] if NO_RERANKER_KEY in present else [])
        + [r for r in DESIRED_ORDER if r in present]
        + sorted(present - {NO_RERANKER_KEY} - set(DESIRED_ORDER))
    )

    with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
        for name in list(writer.book.sheetnames):
            del writer.book[name]

        _write_summary_sheet(writer, data, ["reranker"], metrics, sheet_name="Summary")

        for reranker in rerankers:
            display = (
                "No Reranker" if reranker == NO_RERANKER_KEY
                else RERANKER_DISPLAY_LABELS.get(reranker, reranker.upper())
            )
            _write_detail_sheet(
                writer, data[data["reranker"] == reranker],
                sheet_name=display[:31],
                group_label=f"Reranker: {display}",
                metrics=metrics,
            )

    print(f"  ✓ Reranker report: {out_file.relative_to(ROOT_DIR)}")


# ==========================================================
# MAIN
# ==========================================================
def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Generate Excel evaluation reports for retriever and reranker results."
    )
    parser.add_argument("--dataset",   type=str, default=None,
                        help="Process only this dataset key (optional).")
    parser.add_argument("--retriever", type=str, default=None,
                        help="Restrict to this retriever model key (optional).")
    parser.add_argument("--mode", choices=["main", "appendix", "all"], default="main",
                        help="Metric preset.")
    parser.add_argument("--type", choices=["retriever", "reranker", "both"], default="both",
                        help="Which report type to generate.")
    args = parser.parse_args()

    CONFIG       = load_config(ROOT_DIR)
    reports_root = ROOT_DIR / "reports"

    dataset_cfgs = (
        {args.dataset: CONFIG["datasets"][args.dataset]}
        if args.dataset else CONFIG["datasets"]
    )

    for dataset_key, dataset_cfg in dataset_cfgs.items():
        results_root = ROOT_DIR / dataset_cfg["results"]
        if not results_root.exists():
            print(f"[skip] Results root not found for '{dataset_key}': {results_root}")
            continue

        retriever_root = results_root / "retriever"
        if not retriever_root.exists():
            print(f"[skip] No retriever/ folder under: {results_root}")
            continue

        if args.retriever:
            model_dirname  = CONFIG["models"][args.retriever]["retriever"]["model"].replace("/", "_")
            retriever_root = retriever_root / model_dirname

        print(f"\n{'='*60}")
        print(f"Dataset: {dataset_key}")

        # --- Retriever report ---
        if args.type in ("retriever", "both"):
            try:
                data = collect_retriever_data(retriever_root)
                print(f"  Retriever data: {len(data)} records")
                generate_retriever_report(dataset_key, data, reports_root, args.mode)
            except ValueError as e:
                print(f"  [error] Retriever: {e}")

        # --- Reranker reports (one per retriever model) ---
        if args.type in ("reranker", "both"):
            try:
                data = collect_reranker_data(retriever_root)
                print(f"  Reranker data: {len(data)} records")
                for retriever_key in sorted(data["retriever"].unique()):
                    generate_reranker_report(
                        dataset_key, retriever_key,
                        data[data["retriever"] == retriever_key],
                        reports_root, args.mode,
                    )
            except ValueError as e:
                print(f"  [error] Reranker: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()