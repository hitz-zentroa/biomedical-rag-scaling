import argparse
import tempfile
from pathlib import Path

from src.config.loader import load_config
from src.pipeline.pipeline_mcq_factory import get_embeddings
from src.retrievers.dense_retriever_elasticsearch import create_or_load_vectorstore_elasticsearch
from src.retrievers.sparse_retriever_elasticsearch import create_or_load_sparse_elasticsearch
from src.utils.setup_logging import setup_logger


# ---------------------------------------------------------------------------
# Corpus file resolution
# ---------------------------------------------------------------------------

def get_shard_files(corpus_dir: Path, shard_id: int, total_shards: int) -> list[Path]:
    """Return the list of files this shard should index.

    Two modes:
    - Pre-split corpus (shards/ exists): return the single shard_{id}.jsonl file.
    - Non-split corpus: divide all corpus files evenly across total_shards.
    """
    if shard_id < 0:
        raise ValueError(f"shard_id must be >= 0, got {shard_id}")
    if total_shards <= 0:
        raise ValueError(f"total_shards must be > 0, got {total_shards}")
    if shard_id >= total_shards:
        raise ValueError(f"shard_id ({shard_id}) must be < total_shards ({total_shards})")

    shards_dir = corpus_dir / "shards"
    if shards_dir.is_dir():
        existing_shards = sorted(shards_dir.glob("shard_*.jsonl"))
        if len(existing_shards) != total_shards:
            raise ValueError(
                f"Found {len(existing_shards)} shard files in {shards_dir}, "
                f"but total_shards={total_shards}. "
                "Re-run split_corpus.py with matching parameters."
            )
        shard_path = shards_dir / f"shard_{shard_id:04d}.jsonl"
        if not shard_path.exists():
            raise FileNotFoundError(f"Expected shard file not found: {shard_path}")
        return [shard_path]

    # Fallback: corpus was not pre-split, divide files by index arithmetic
    extensions = {".json", ".jsonl", ".txt", ".parquet"}
    all_files = sorted(
        f for f in corpus_dir.rglob("*") if f.suffix in extensions and f.is_file()
    )
    if not all_files:
        raise FileNotFoundError(f"No corpus files found in {corpus_dir}")
    base, remainder = divmod(len(all_files), total_shards)
    start = shard_id * base + min(shard_id, remainder)
    end   = start + base + (1 if shard_id < remainder else 0)
    return all_files[start:end]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ROOT_DIR = Path(__file__).parent.parent.resolve()
    logger = setup_logger()

    parser = argparse.ArgumentParser(description="Index a single corpus shard (elasticsearch only)")
    parser.add_argument("--model",        type=str, required=True)
    parser.add_argument("--corpus",       type=str, required=True)
    parser.add_argument("--shard-id",     type=int, required=True, help="0-based shard index")
    parser.add_argument("--total-shards", type=int, required=True, help="Total number of shards")
    parser.add_argument(
        "--backend",
        type=str,
        choices=["elasticsearch"],
        default="elasticsearch",
        help=(
            "Vector/search backend. Only 'elasticsearch' is supported for parallel indexing "
            "because it handles concurrent writes natively. For faiss, lancedb, or lucene use "
            "the sequential index_builder.py instead."
        ),
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------
    CONFIG          = load_config(ROOT_DIR)
    PATHS           = CONFIG["paths"]
    CORPORA         = CONFIG["corpora"]
    MODEL_CFG       = CONFIG["models"][args.model]
    RETRIEVER_CFG   = MODEL_CFG["retriever"]
    RETRIEVER_MODEL = RETRIEVER_CFG["model"]
    RETRIEVER_TYPE  = RETRIEVER_CFG["type"]

    STORE      = next(s for s in RETRIEVER_CFG["stores"] if s["corpus"] == args.corpus)
    STORE_NAME = STORE["name"]
    CORPUS_DIR      = ROOT_DIR / CORPORA[args.corpus]["chunked"]
    VECTORSTORE_DIR = ROOT_DIR / PATHS["vectorstore"] / RETRIEVER_MODEL.replace("/", "_") / args.backend
    INDEXES_DIR     = ROOT_DIR / PATHS["indexes"]     / RETRIEVER_MODEL.replace("/", "_") / args.backend

    # ------------------------------------------------------------------
    # Shard selection
    # ------------------------------------------------------------------
    shard_files = get_shard_files(CORPUS_DIR, args.shard_id, args.total_shards)

    logger.info(
        f"model={args.model} | corpus={args.corpus} | backend={args.backend} | "
        f"retriever={RETRIEVER_TYPE} | shard={args.shard_id}/{args.total_shards} | "
        f"files={len(shard_files):,}"
    )

    if not shard_files:
        logger.warning("Empty shard — nothing to index.")
        raise SystemExit(0)

    # ------------------------------------------------------------------
    # Expose shard files as a temporary directory of symlinks so the
    # existing retriever functions receive a plain corpus_dir path.
    #
    # NOTE: symlinks are created with .resolve() targets (absolute paths),
    # but some loaders may call Path.resolve() on the directory itself and
    # follow the symlink to its parent. If you observe double-indexing or
    # missing files, replace the symlink block with shutil.copy2() calls
    # (slower but avoids any resolve() surprises).
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory(prefix=f"shard_{args.shard_id}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for fp in shard_files:
            (tmp_path / fp.name).symlink_to(fp.resolve())

        if RETRIEVER_TYPE == "dense":
            embeddings = get_embeddings(RETRIEVER_MODEL, use_vllm=True)
            create_or_load_vectorstore_elasticsearch(
                tmp_path, embeddings, VECTORSTORE_DIR, RETRIEVER_MODEL, STORE_NAME,
                shard_id=args.shard_id
            )

        elif RETRIEVER_TYPE == "sparse":
            create_or_load_sparse_elasticsearch(
                tmp_path, INDEXES_DIR, RETRIEVER_MODEL, STORE_NAME,
                shard_id=args.shard_id
            )

        else:
            raise ValueError(f"Unknown retriever type: {RETRIEVER_TYPE}")

    logger.info(f"Shard {args.shard_id}/{args.total_shards} indexed successfully.")