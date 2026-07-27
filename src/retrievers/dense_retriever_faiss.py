import json
import os
import time
from pathlib import Path

import faiss
import psutil
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.docstore.base import Docstore, AddableMixin
from tqdm import tqdm
from codecarbon import EmissionsTracker

from src.database.sqlite_docstore import SQLiteDocstore
from src.utils.setup_logging import setup_logger
from src.utils.utils import load_meta, save_meta, get_dir_size, get_formatted_text

logger = setup_logger()


# ==========================================================
# DENSE RETRIEVER
# ==========================================================

def create_or_load_vectorstore_faiss(corpus_dir: Path, embeddings, vectorstore_base_dir: Path,
                               embedding_model: str, store_name: str = None, use_sqlite: bool = False):
    """
    Create a new FAISS vectorstore or load an existing one

    Args:
        corpus_dir: Directory containing the corpus JSONL files
        embeddings: Embedding model to use
        vectorstore_base_dir: Base directory for storing vectorstores
        embedding_model: Name/identifier of the embedding model
        store_name: Name for this vectorstore
        use_sqlite: If True, use SQLite docstore (low RAM); if False, use InMemory docstore (faster)

    Returns:
        FAISS vectorstore object
    """
    vectorstore_dir = vectorstore_base_dir / store_name.replace("/", "_")
    vectorstore_dir.mkdir(parents=True, exist_ok=True)
    meta_path = vectorstore_dir / "meta.json"
    meta = load_meta(meta_path)

    # Load existing vectorstore if it exists and matches the model
    if (vectorstore_dir / "index.faiss").exists():
        if meta.get("model") == embedding_model:
            logger.info(f"Loading existing FAISS vectorstore '{store_name}'")

            # FAISS.load_local will automatically recreate the docstore from pickle
            # The __setstate__ method will handle reconnecting to SQLite
            return FAISS.load_local(
                vectorstore_dir,
                embeddings,
                allow_dangerous_deserialization=True,
                distance_strategy=DistanceStrategy.COSINE
            )

    # --- GREEN AI TRACKING START ---
    tracker = EmissionsTracker(
        project_name=f"indexing_faiss_{store_name}",
        output_dir=str(vectorstore_dir),
        output_file="emissions_details.csv",
        save_to_file=True,
        log_level="error"
    )

    logger.info(f"Starting indexing for '{store_name}' using FAISS (SQLite: {use_sqlite})...")
    tracker.start()
    overall_start_time = time.time()
    # -------------------------------

    # Get embedding dimension from a sample query
    sample_embedding = embeddings.embed_query("test")
    dim = len(sample_embedding)

    logger.info(f"Starting Initialization on CPU: Dimension {dim}")
    # Initialize FAISS index with HNSW (Hierarchical Navigable Small World) algorithm
    cpu_index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)

    # Use SQLite or InMemory docstore based on configuration
    if use_sqlite:
        docstore = SQLiteDocstore(str(vectorstore_dir / "docstore.db"))
    else:
        docstore = InMemoryDocstore({})

    # Create FAISS vectorstore with chosen docstore
    db = FAISS(
        embedding_function=embeddings,
        index=cpu_index,
        docstore=docstore,
        index_to_docstore_id={},
        distance_strategy=DistanceStrategy.COSINE
    )

    # Batch processing configuration
    batch_size = 200000
    current_batch = []
    total_indexed = 0

    # Process all JSONL files in the corpus directory
    files = list(corpus_dir.rglob("*.jsonl"))
    pbar = tqdm(total=None, desc="Documents indexed", unit="doc")
    process = psutil.Process(os.getpid())

    for file_path in files:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    # Format text according to embedding model requirements
                    text = get_formatted_text(entry, embedding_model)
                    if not text: continue

                    # Extract metadata (everything except content fields)
                    metadata = {k: v for k, v in entry.items() if k not in ["contents", "content"]}
                    current_batch.append(Document(page_content=text, metadata=metadata))

                    # Process batch when it reaches the configured size
                    if len(current_batch) >= batch_size:
                        db.add_documents(current_batch)
                        total_indexed += len(current_batch)
                        pbar.update(len(current_batch))

                        # Log RAM usage
                        rss_gb = process.memory_info().rss / (1024 ** 3)
                        logger.info(f"[BATCH] Total: {total_indexed:,} | RAM: {rss_gb:.2f} GB")
                        current_batch = []
                except Exception as e:
                    logger.warning(f"Error processing {file_path}: {e}")

    # Process remaining documents in the last batch
    if current_batch:
        db.add_documents(current_batch)
        total_indexed += len(current_batch)

    pbar.close()

    # Save vectorstore to disk
    logger.info("Saving to disk...")
    db.save_local(vectorstore_dir)

    # --- GREEN AI TRACKING STOP ---
    emissions_kg = tracker.stop()
    total_time_sec = time.time() - overall_start_time

    # Extract environmental metrics from emissions tracker
    emissions_data = tracker.final_emissions_data
    total_energy_kwh = getattr(emissions_data, 'energy_consumed', 0)

    # Calculate carbon intensity (grams of CO2 per kWh)
    carbon_intensity = (emissions_kg * 1000) / total_energy_kwh if total_energy_kwh > 0 else 0

    # Extract hardware and location information
    country_name = getattr(emissions_data, 'country_name', "Unknown")
    region_name = getattr(emissions_data, 'region', "Unknown")
    cloud_provider = getattr(emissions_data, 'cloud_provider', "local")
    gpu_model = getattr(emissions_data, 'gpu_model', "N/A")
    cpu_model = getattr(emissions_data, 'cpu_model', "N/A")
    os_info = getattr(emissions_data, 'os', "Unknown")

    # Calculate index size on disk
    index_size_gb = get_dir_size(vectorstore_dir)

    logger.info(f"Indexing completed | Energy: {total_energy_kwh:.4f} kWh | CO2: {emissions_kg:.4f} kg")

    # Save comprehensive metadata including environmental metrics
    save_meta(meta_path, {
        "type": "dense_faiss",
        "model": embedding_model,
        "docs_indexed": total_indexed,
        "index_type": "HNSWFlat",
        "docstore_type": "SQLite" if use_sqlite else "InMemory",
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

    return db