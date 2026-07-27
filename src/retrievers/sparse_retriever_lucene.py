import subprocess
import time
from pathlib import Path

from codecarbon import EmissionsTracker
from pyserini.search.lucene import LuceneSearcher

from src.utils.setup_logging import setup_logger
from src.utils.utils import load_meta, save_meta, get_dir_size

logger = setup_logger()


# ==========================================================
# CREATE OR LOAD SPARSE RETRIEVER (Pyserini)
# ==========================================================
def create_or_load_sparse_lucene(corpus_dir: Path, indexes_base_dir: Path, retriever_model: str, store_name: str):
    store_name = store_name.replace("/", "_")
    index_dir = indexes_base_dir / store_name
    index_dir.mkdir(parents=True, exist_ok=True)
    meta_path = index_dir / "meta.json"

    meta = load_meta(meta_path)

    # Check if index already exists and matches the model
    if any(index_dir.glob("segments_*")):
        if meta.get("model") == retriever_model:
            logger.info(f"Loading existing sparse index '{store_name}'")
            searcher = LuceneSearcher(str(index_dir))
            searcher.set_bm25()
            return searcher

        # Error handling for model mismatch without using try/except
        if meta.get("model") is not None:
            logger.error(f"Model mismatch for sparse index '{store_name}'!")
            return None

    # --- GREEN AI TRACKING START ---
    tracker = EmissionsTracker(
        project_name=f"indexing_sparse_{store_name}",
        output_dir=str(index_dir),
        output_file="emissions_details.csv",
        save_to_file=True,
        log_level="error"
    )

    logger.info(f"Starting sparse indexing for '{store_name}' using Lucene...")
    tracker.start()
    overall_start_time = time.time()
    # -------------------------------

    # Execute the Pyserini indexing subprocess
    subprocess.run([
        "python", "-m", "pyserini.index.lucene",
        "--collection", "JsonCollection",
        "--input", str(corpus_dir),
        "--index", str(index_dir),
        "--generator", "DefaultLuceneDocumentGenerator",
        "--threads", "8",
        "--storePositions", "--storeDocvectors", "--storeRaw"
    ], check=True)

    # --- GREEN AI TRACKING STOP ---
    emissions_kg = tracker.stop()
    total_time_sec = time.time() - overall_start_time

    # Extract hardware and environmental data from tracker
    emissions_data = tracker.final_emissions_data
    total_energy_kwh = getattr(emissions_data, 'energy_consumed', 0)
    carbon_intensity = (emissions_kg * 1000) / total_energy_kwh if total_energy_kwh > 0 else 0
    country_name = getattr(emissions_data, 'country_name', "Unknown")
    region_name = getattr(emissions_data, 'region', "Unknown")
    cloud_provider = getattr(emissions_data, 'cloud_provider', "local")
    gpu_model = getattr(emissions_data, 'gpu_model', "N/A")
    cpu_model = getattr(emissions_data, 'cpu_model', "N/A")
    os_info = getattr(emissions_data, 'os', "Unknown")

    # Load the new index to get the actual number of documents
    searcher = LuceneSearcher(str(index_dir))
    total_indexed = searcher.num_docs
    index_size_gb = get_dir_size(index_dir)

    logger.info(f"Sparse Indexing completed | Energy: {total_energy_kwh:.4f} kWh | CO2: {emissions_kg:.4f} kg")

    # Save meta.json with the identical structure as the Dense implementation
    save_meta(meta_path, {
        "type": "sparse_lucene",
        "model": retriever_model,
        "docs_indexed": total_indexed,
        "index_type": "BM25/Lucene",
        "hardware_info": {
            "cpu": cpu_model,
            "gpu": gpu_model,
            "os": os_info
        },
        "performance_metrics": {
            "total_time_sec": total_time_sec,
            "total_time_hr": total_time_sec / 3600,
            "docs_per_sec": total_indexed / total_time_sec if total_time_sec > 0 else 0
        },
        "environmental_metrics": {
            "energy_consumed_kwh": total_energy_kwh,
            "carbon_footprint_kg_co2": emissions_kg,
            "carbon_intensity_g_kwh": carbon_intensity,
            "location": {
                "country": country_name,
                "region": region_name,
                "cloud": cloud_provider
            },
            "index_size_gb": index_size_gb,
            "efficiency_wh_per_doc": (total_energy_kwh * 1000) / total_indexed if total_indexed > 0 else 0
        }
    })

    searcher.set_bm25()
    return searcher
