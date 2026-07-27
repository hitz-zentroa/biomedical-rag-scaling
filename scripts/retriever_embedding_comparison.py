import pandas as pd
from openpyxl.styles import Font, PatternFill, Border, Side, Alignment
from openpyxl.utils import get_column_letter
from openpyxl.chart import LineChart, Reference
from pathlib import Path
from collections import defaultdict

# --- CONFIGURATION ---

LOGICAL_ORDER = ['control', 'tiny', 'small', 'medium', 'large', 'full']

# Fixed k for the snapshot summary sheet.
# Set to an integer (e.g. 10) to pin a specific k, or None to use the max k found.
SNAPSHOT_K = 5


def get_sort_index(label):
    label_lower = str(label).lower()
    for i, word in enumerate(LOGICAL_ORDER):
        if word in label_lower:
            return i
    return 999


# --- STYLING UTILITIES ---

def _thin_border():
    s = Side(border_style="thin", color="000000")
    return Border(top=s, left=s, right=s, bottom=s)


HEADER_FILL   = PatternFill("solid", fgColor="E9ECEF")
SECTION_FILL  = PatternFill("solid", fgColor="D0E4F7")   # light blue for corpus headers
SNAPSHOT_FILL = PatternFill("solid", fgColor="FFF2CC")   # yellow for snapshot highlight


def style_header_row(ws, row, col_start, col_end, fill=None):
    fill = fill or HEADER_FILL
    for col in range(col_start, col_end + 1):
        cell = ws.cell(row=row, column=col)
        cell.font = Font(bold=True)
        cell.fill = fill
        cell.border = _thin_border()
        cell.alignment = Alignment(horizontal="center")


def style_data_cells(ws, row_start, row_end, col_start, col_end):
    for row in range(row_start, row_end + 1):
        for col in range(col_start, col_end + 1):
            cell = ws.cell(row=row, column=col)
            cell.border = _thin_border()
            if isinstance(cell.value, float):
                cell.number_format = "0.0000"
            elif isinstance(cell.value, int) and col != col_start:
                cell.number_format = "0"


def autofit_columns(ws, col_start, col_end, min_width=10):
    for col in range(col_start, col_end + 1):
        letter = get_column_letter(col)
        ws.column_dimensions[letter].width = max(min_width, 14)


def highlight_best_in_row(ws, row, col_start, col_end, lower_is_better=False):
    """Bold the best value and underline the second best in a data row."""
    values = []
    for col in range(col_start, col_end + 1):
        cell = ws.cell(row=row, column=col)
        if isinstance(cell.value, (int, float)):
            values.append((cell.value, col))

    if len(values) < 1:
        return

    values_sorted = sorted(values, key=lambda x: x[0], reverse=not lower_is_better)

    best_col   = values_sorted[0][1] if len(values_sorted) >= 1 else None
    second_col = values_sorted[1][1] if len(values_sorted) >= 2 else None

    if best_col:
        cell = ws.cell(row=row, column=best_col)
        cell.font = Font(bold=True)
    if second_col:
        cell = ws.cell(row=row, column=second_col)
        cell.font = Font(underline="single")


# --- CHART UTILITY ---

def add_line_chart(ws, title, y_label, data_ref, cats_ref, anchor_cell):
    chart = LineChart()
    chart.title = title
    chart.style = 13
    chart.y_axis.title = y_label
    chart.x_axis.title = "k"
    chart.height = 10
    chart.width = 20
    chart.legend.position = 'b'
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    ws.add_chart(chart, anchor_cell)


# --- CORE LOGIC ---

def build_metric_sheet(ws, metric_data: dict, embedding_models: list, metric: str, y_unit: str):
    """
    Writes stacked sub-tables into a worksheet, one per corpus.

    metric_data layout:
        { corpus_label -> DataFrame with columns [k, emb_model_1, emb_model_2, ...] }
    """
    sorted_corpora = sorted(metric_data.keys(), key=get_sort_index)
    n_models = len(embedding_models)
    lower_is_better = metric == 'latency_ms_per_query'

    current_row = 2   # leave row 1 blank for breathing room
    CHART_COL_OFFSET = n_models + 4  # columns: 1 label + n_models data + 2 gap

    for corpus in sorted_corpora:
        df = metric_data[corpus]   # columns: k, model1, model2, ...
        n_k = len(df)

        # ── Corpus title row ──────────────────────────────────────────────
        title_cell = ws.cell(row=current_row, column=2, value=corpus)
        title_cell.font = Font(bold=True, size=11)
        title_cell.fill = SECTION_FILL
        title_cell.border = _thin_border()
        ws.merge_cells(
            start_row=current_row, start_column=2,
            end_row=current_row, end_column=2 + n_models
        )
        current_row += 1

        header_row = current_row
        # Write header: k | model1 | model2 | ...
        ws.cell(row=header_row, column=2, value="k")
        for i, model in enumerate(embedding_models):
            ws.cell(row=header_row, column=3 + i, value=model)
        style_header_row(ws, header_row, col_start=2, col_end=2 + n_models)
        current_row += 1

        data_start_row = current_row
        for _, row_data in df.iterrows():
            ws.cell(row=current_row, column=2, value=int(row_data['k']))
            for i, model in enumerate(embedding_models):
                val = row_data.get(model)
                ws.cell(row=current_row, column=3 + i, value=float(val) if pd.notna(val) else None)
            highlight_best_in_row(ws, current_row, col_start=3, col_end=2 + n_models,
                                  lower_is_better=lower_is_better)
            current_row += 1

        data_end_row = current_row - 1
        style_data_cells(ws, data_start_row, data_end_row, col_start=2, col_end=2 + n_models)
        autofit_columns(ws, col_start=2, col_end=2 + n_models)

        # ── Line chart for this corpus ────────────────────────────────────
        data_ref = Reference(ws,
                             min_col=3, max_col=2 + n_models,
                             min_row=header_row, max_row=data_end_row)
        cats_ref = Reference(ws,
                             min_col=2,
                             min_row=data_start_row, max_row=data_end_row)
        chart_anchor = get_column_letter(CHART_COL_OFFSET) + str(header_row)
        add_line_chart(
            ws,
            title=f"{corpus} – {metric.replace('_', ' ')}",
            y_label=y_unit,
            data_ref=data_ref,
            cats_ref=cats_ref,
            anchor_cell=chart_anchor,
        )

        current_row += 2   # gap between tables


def build_snapshot_sheet(ws, snapshot_data: dict, embedding_models: list, snapshot_k: int):
    """
    One compact table per metric: rows = corpora, columns = embedding_models.
    snapshot_data: { metric -> { corpus -> value_at_snapshot_k } }
    """
    METRICS_DISPLAY = {
        'macro_recall':        'Macro Recall',
        'micro_recall':        'Micro Recall',
        'hit_rate':            'Hit Rate',
        'latency_ms_per_query': 'Latency (ms/query)',
    }

    current_row = 2
    ws.cell(row=1, column=2,
            value=f"Snapshot @ k={snapshot_k}").font = Font(bold=True, size=13)

    for metric, display_name in METRICS_DISPLAY.items():
        if metric not in snapshot_data or not snapshot_data[metric]:
            continue

        sorted_corpora = sorted(snapshot_data[metric].keys(), key=get_sort_index)

        # Section title
        title_cell = ws.cell(row=current_row, column=2, value=display_name)
        title_cell.font = Font(bold=True, size=11)
        title_cell.fill = SECTION_FILL
        title_cell.border = _thin_border()
        ws.merge_cells(
            start_row=current_row, start_column=2,
            end_row=current_row, end_column=2 + len(embedding_models)
        )
        current_row += 1

        # Header
        ws.cell(row=current_row, column=2, value="Corpus")
        for i, model in enumerate(embedding_models):
            ws.cell(row=current_row, column=3 + i, value=model)
        style_header_row(ws, current_row, col_start=2, col_end=2 + len(embedding_models))
        current_row += 1

        data_start = current_row
        for corpus in sorted_corpora:
            ws.cell(row=current_row, column=2, value=corpus)
            for i, model in enumerate(embedding_models):
                val = snapshot_data[metric][corpus].get(model)
                ws.cell(row=current_row, column=3 + i, value=float(val) if val is not None else None)
            lower_is_better = metric == 'latency_ms_per_query'
            highlight_best_in_row(ws, current_row, col_start=3,
                                  col_end=2 + len(embedding_models),
                                  lower_is_better=lower_is_better)
            current_row += 1

        style_data_cells(ws, data_start, current_row - 1,
                         col_start=2, col_end=2 + len(embedding_models))
        autofit_columns(ws, col_start=2, col_end=2 + len(embedding_models))
        current_row += 2


def generate_comparison_report(dataset: str, method: str, groups: dict, reports_root: Path):
    """
    groups: { embedding_model -> [csv_path, ...] }
    """
    output_dir = reports_root / "retriever" / dataset / "comparison" / method
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{dataset}_{method}_model_comparison.xlsx"

    embedding_models = sorted(groups.keys())

    METRICS = ['macro_recall', 'micro_recall', 'hit_rate', 'latency_ms_per_query']
    Y_UNITS  = {'macro_recall': 'Score', 'micro_recall': 'Score', 'hit_rate': 'Rate', 'latency_ms_per_query': 'ms'}

    # metric_data[metric][corpus] -> DataFrame (k + one column per model)
    metric_data:   dict[str, dict[str, pd.DataFrame]] = {m: {} for m in METRICS}
    # snapshot_data[metric][corpus][model] -> scalar value at snapshot_k
    snapshot_data: dict[str, dict[str, dict[str, float]]] = {m: {} for m in METRICS}

    all_k_values = set()

    for model, csv_paths in groups.items():
        for path in csv_paths:
            corpus = path.parent.name
            df = pd.read_csv(path)
            all_k_values.update(df['k'].tolist())

            for metric in METRICS:
                if metric not in df.columns:
                    continue
                tmp = df[['k', metric]].rename(columns={metric: model})

                if corpus not in metric_data[metric]:
                    metric_data[metric][corpus] = tmp
                else:
                    metric_data[metric][corpus] = pd.merge(
                        metric_data[metric][corpus], tmp, on='k', how='outer'
                    )

    # Determine snapshot k
    snap_k = SNAPSHOT_K
    if snap_k is None and all_k_values:
        snap_k = int(max(all_k_values))

    # Build snapshot data
    for metric in METRICS:
        for corpus, df in metric_data[metric].items():
            row = df[df['k'] == snap_k]
            if row.empty:
                continue
            snapshot_data[metric][corpus] = {}
            for model in embedding_models:
                if model in row.columns:
                    val = row.iloc[0][model]
                    snapshot_data[metric][corpus][model] = val if pd.notna(val) else None

    # Ensure consistent column order in each sub-table
    for metric in METRICS:
        for corpus in metric_data[metric]:
            df = metric_data[metric][corpus]
            present_models = [m for m in embedding_models if m in df.columns]
            metric_data[metric][corpus] = df[['k'] + present_models].sort_values('k')

    SHEET_CONFIG = [
        ('macro_recall',         'MacroRecall',  'Score'),
        ('micro_recall',         'MicroRecall',  'Score'),
        ('hit_rate',             'HitRate',      'Rate'),
        ('latency_ms_per_query', 'Latency',      'ms'),
    ]

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        # ── Snapshot overview sheet (first) ──────────────────────────────
        snapshot_sheet_name = f"Snapshot_k{snap_k}"
        writer.book.create_sheet(snapshot_sheet_name, 0)
        ws_snap = writer.book[snapshot_sheet_name]
        build_snapshot_sheet(ws_snap, snapshot_data, embedding_models, snap_k)

        # ── One sheet per metric ─────────────────────────────────────────
        for metric, sheet_name, y_unit in SHEET_CONFIG:
            if not metric_data[metric]:
                continue
            writer.book.create_sheet(sheet_name)
            ws = writer.book[sheet_name]
            build_metric_sheet(ws, metric_data[metric], embedding_models, metric, y_unit)

    print(f"Comparison report: {output_file}")


def main():
    base_dir     = Path(__file__).resolve().parent.parent
    results_root = base_dir / "results"
    reports_root = base_dir / "reports"

    # Pattern: results/{dataset}/retriever/{embedding_model}/{method}/{corpus}/results.csv
    all_csvs = list(results_root.glob("*/retriever/**/results.csv"))

    if not all_csvs:
        print(f"No results.csv files found under {results_root}")
        return

    # Group by (dataset, method) -> { embedding_model -> [csv_paths] }
    groups: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))

    for csv_path in all_csvs:
        rel   = csv_path.relative_to(results_root)
        parts = rel.parts
        if len(parts) < 6 or parts[1] != "retriever":
            print(f"Skipping unexpected path: {csv_path}")
            continue

        dataset         = parts[0]
        embedding_model = parts[2]
        method          = parts[3]
        groups[(dataset, method)][embedding_model].append(csv_path)

    print(f"Found {len(groups)} (dataset, method) group(s).\n")

    for (dataset, method), model_paths in sorted(groups.items()):
        print(f"Processing: dataset={dataset}, method={method} "
              f"({len(model_paths)} models, "
              f"{sum(len(v) for v in model_paths.values())} CSVs)")
        try:
            generate_comparison_report(dataset, method, model_paths, reports_root)
        except Exception as e:
            import traceback
            print(f"  ERROR: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()