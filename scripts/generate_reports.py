#!/usr/bin/env python3
import json
from pathlib import Path
import pandas as pd
import yaml
import argparse
import logging

from openpyxl.styles import Font, Border, Side, PatternFill
from openpyxl.utils import get_column_letter

from src.utils.setup_logging import setup_logger

# -------------------------
# Logging
# -------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = setup_logger()


# -------------------------
# Load configuration
# -------------------------
ROOT_DIR = Path(__file__).parent.parent.resolve()
with open(ROOT_DIR / "config" / "config.yaml", "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

DATASETS = CONFIG["datasets"]


# -------------------------
# Functions
# -------------------------
def collect_results(dataset_dir: Path):
    """
    Traverses the directory tree to collect accuracy metrics from metadata.json files.
    Accounts for the new backend-specific subfolder hierarchy.

    Expected Structure:
    - llm_only/metadata.json
    - llm_rag/backend/metadata.json
    - rag/backend/embedding_model/metadata.json
    - upper_bound/metadata.json
    """
    results = {}

    for model_dir in dataset_dir.iterdir():
        if not model_dir.is_dir():
            continue

        model_name = model_dir.name
        results[model_name] = {}

        # --- 1. LLM-only results ---
        llm_dir = model_dir / "llm_only"
        if llm_dir.exists():
            metadata_file = llm_dir / "metadata.json"
            if metadata_file.exists():
                with open(metadata_file, "r", encoding="utf-8") as f:
                    metadata = json.load(f)
                    results[model_name]["llm_only"] = metadata.get("accuracy", None)

        # --- 2. LLM+RAG results (Backend-aware) ---
        llm_rag_root = model_dir / "llm_rag"
        if llm_rag_root.exists():
            for backend_dir in llm_rag_root.iterdir():
                if backend_dir.is_dir():
                    metadata_file = backend_dir / "metadata.json"
                    if metadata_file.exists():
                        with open(metadata_file, "r", encoding="utf-8") as f:
                            metadata = json.load(f)
                            # Column name includes backend to avoid collisions
                            col_name = f"llm_rag_{backend_dir.name}"
                            results[model_name][col_name] = metadata.get("accuracy", None)

        # --- 3. RAG Retriever results (Backend + Embedding aware) ---
        rag_root = model_dir / "rag"
        if rag_root.exists():
            for backend_dir in rag_root.iterdir():
                if not backend_dir.is_dir():
                    continue

                backend_name = backend_dir.name
                for emb_dir in backend_dir.iterdir():
                    if emb_dir.is_dir():
                        metadata_file = emb_dir / "metadata.json"
                        if metadata_file.exists():
                            with open(metadata_file, "r", encoding="utf-8") as f:
                                metadata = json.load(f)
                                emb_name = emb_dir.name
                                # Column formatted as rag_backend_embedding
                                col_name = f"rag_{backend_name}_{emb_name}"
                                results[model_name][col_name] = metadata.get("accuracy", None)

        # --- 4. Upper Bound results ---
        upper_dir = model_dir / "upper_bound"
        if upper_dir.exists():
            metadata_file = upper_dir / "metadata.json"
            if metadata_file.exists():
                with open(metadata_file, "r", encoding="utf-8") as f:
                    metadata = json.load(f)
                    results[model_name]["upper_bound"] = metadata.get("accuracy", None)

    return results


def results_to_csv(results_dict: dict, output_file: Path):
    """
    Convert the results dictionary into a DataFrame and save as CSV
    """
    df = pd.DataFrame.from_dict(results_dict, orient="index")
    df.index.name = "model"
    df.reset_index(inplace=True)
    df.to_csv(output_file, index=False, float_format="%.4f")
    logger.info(f"CSV saved at: {output_file}")


def results_to_excel_multisheet(all_results: dict, output_file: Path):
    """
    Save each dataset into its own Excel sheet, starting the table at B2.
    - Header: bold + light gray background
    - Thin borders for all cells
    - Autofilter applied
    - Auto-adjusted column widths with extra margin (so filter icon is not cut)
    - Highlight the maximum value in each row (bold)
    - Highlight the second maximum value in each row (underline)
    - Limit numeric values to 4 decimals
    """
    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        for dataset_key, results_dict in all_results.items():
            df = pd.DataFrame.from_dict(results_dict, orient="index")
            df.index.name = "model"
            df.reset_index(inplace=True)

            sheet_name = dataset_key[:31]
            startrow, startcol = 1, 1  # Pandas uses 0-index, so this = B2 in Excel
            df.to_excel(writer, sheet_name=sheet_name, index=False, startrow=startrow, startcol=startcol)

            ws = writer.sheets[sheet_name]

            nrows, ncols = df.shape
            header_row = startrow + 1         # actual Excel row with headers
            first_data_row = header_row + 1   # first row with data
            last_data_row = header_row + nrows
            first_col = startcol + 1          # Excel column index for B
            last_col = first_col + ncols - 1

            thin = Side(border_style="thin", color="000000")

            # --- Format header row ---
            header_fill = PatternFill("solid", fgColor="DDDDDD")
            for col in range(first_col, last_col + 1):
                cell = ws.cell(row=header_row, column=col)
                cell.font = Font(bold=True)
                cell.fill = header_fill
                cell.border = Border(top=thin, left=thin, right=thin, bottom=thin)

            # --- Format all data cells with thin borders & 4 decimal format ---
            for row in range(first_data_row, last_data_row + 1):
                for col in range(first_col, last_col + 1):
                    cell = ws.cell(row=row, column=col)
                    cell.border = Border(top=thin, left=thin, right=thin, bottom=thin)
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = "0.0000"

            # --- Highlight max (bold) and second max (underline) in each row ---
            for row in range(first_data_row, last_data_row + 1):
                values = []
                col_map = {}
                for col in range(first_col + 1, last_col + 1):  # skip "model" column
                    val = ws.cell(row=row, column=col).value
                    if isinstance(val, (int, float)):
                        values.append(val)
                        col_map[val] = col  # store column index for each value

                if values:
                    sorted_vals = sorted(set(values), reverse=True)
                    if len(sorted_vals) >= 1:
                        max_val = sorted_vals[0]
                        ws.cell(row=row, column=col_map[max_val]).font = Font(bold=True)
                    if len(sorted_vals) >= 2:
                        second_val = sorted_vals[1]
                        ws.cell(row=row, column=col_map[second_val]).font = Font(underline="single")

            # --- Apply autofilter to the whole table ---
            ws.auto_filter.ref = (
                f"{ws.cell(row=header_row, column=first_col).coordinate}:"
                f"{ws.cell(row=last_data_row, column=last_col).coordinate}"
            )

            # --- Adjust column widths with extra margin ---
            for col in range(first_col, last_col + 1):
                max_length = 0
                col_letter = get_column_letter(col)
                for row in range(header_row, last_data_row + 1):
                    val = ws.cell(row=row, column=col).value
                    if val is not None:
                        max_length = max(max_length, len(str(val)))
                ws.column_dimensions[col_letter].width = max_length + 5

    logger.info(f"Excel saved at: {output_file}")


# -------------------------
# Main
# -------------------------
if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)
    logger = setup_logger()

    parser = argparse.ArgumentParser(description="Generate pivoted CSVs and a multi-sheet Excel from model evaluation results")
    parser.add_argument("--results_root", type=str, default=str(ROOT_DIR), help="Root directory containing results")
    parser.add_argument("--output_dir", type=str, default=str(ROOT_DIR / "reports/summary"), help="Directory where outputs will be saved")
    args = parser.parse_args()

    results_root = Path(args.results_root)
    output_dir = Path(args.output_dir).resolve()
    csv_dir = output_dir / "csv"
    csv_dir.mkdir(exist_ok=True, parents=True)

    logger.info(f"Outputs will be saved in: {output_dir}")

    all_results = {}

    for dataset_key, dataset_info in DATASETS.items():
        dataset_results_dir = results_root / dataset_info["results"] / "generator"
        if not dataset_results_dir.exists():
            logger.warning(f"No results found for dataset {dataset_key}: {dataset_results_dir}")
            continue

        logger.info(f"Processing dataset: {dataset_key}")
        results = collect_results(dataset_results_dir)
        all_results[dataset_key] = results

        # Save CSV inside subfolder
        results_to_csv(results, csv_dir / f"results_{dataset_key}.csv")

    # Save a single Excel file with one sheet per dataset
    if all_results:
        results_to_excel_multisheet(all_results, output_dir / "results_all_datasets.xlsx")
