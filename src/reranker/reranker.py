from __future__ import annotations
from dataclasses import dataclass
from typing import List, Sequence
import torch
from transformers import AutoModel, AutoTokenizer
from sentence_transformers import CrossEncoder
from src.utils.setup_logging import setup_logger

logger = setup_logger()


# ==========================================================
# DATA STRUCTURES
# ==========================================================

@dataclass
class RankedDoc:
    doc_id: int
    score: float


class RankedResults:
    def __init__(self, results: List[RankedDoc]):
        self.results = results

    def top_k(self, k: int) -> List[RankedDoc]:
        return self.results[:k]

    def __iter__(self):
        return iter(self.results)

    def __len__(self):
        return len(self.results)


# ==========================================================
# BASE CLASS
# ==========================================================

class BaseReranker:
    def rank(self, query: str, docs: Sequence[str]) -> RankedResults:
        raise NotImplementedError


# ==========================================================
# SENTENCE-TRANSFORMERS RERANKER (BGE, QWEN, ETC.)
# ==========================================================

class SentenceTransformerReranker(BaseReranker):
    """
    Wrapper for SentenceTransformers CrossEncoder models.
    Works for:
    - BGE rerankers
    - Qwen3 rerankers (requires sentence-transformers >= 5.4.0)

    For Qwen3, CrossEncoder automatically detects the CausalLM architecture
    and uses text-generation + LogitScore (yes/no tokens) internally.
    No padding workarounds needed.
    """

    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        trust_remote_code: bool = True,
    ):
        if CrossEncoder is None:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Install it with: pip install sentence-transformers"
            )

        logger.info(f"[RERANKER] Loading CrossEncoder model: {model_name}")

        self.model = CrossEncoder(
            model_name,
            device=device,
            trust_remote_code=trust_remote_code,
        )

        logger.info(f"[RERANKER] Loaded with SentenceTransformers (CrossEncoder)")

    def rank(self, query: str, docs: Sequence[str]) -> RankedResults:
        if not docs:
            return RankedResults([])

        pairs = [[query, doc] for doc in docs]

        scores = self.model.predict(
            pairs,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=1,
        )

        ranked = sorted(
            [RankedDoc(doc_id=i, score=float(score)) for i, score in enumerate(scores)],
            key=lambda x: x.score,
            reverse=True,
        )

        return RankedResults(ranked)


# ==========================================================
# JINA RERANKER V3 (TRANSFORMERS CUSTOM API)
# ==========================================================

class JinaRerankerV3(BaseReranker):
    """
    Wrapper for jinaai/jina-reranker-v3.

    This model exposes a custom `.rerank()` API via transformers
    when loaded with `trust_remote_code=True`.
    """

    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        trust_remote_code: bool = True,
    ):
        logger.info(f"[RERANKER] Loading Jina reranker (custom): {model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )

        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )

        if hasattr(self.model, "to"):
            self.model = self.model.to(device)

        if hasattr(self.model, "eval"):
            self.model.eval()

        logger.info(f"[RERANKER] Loaded with Transformers custom (Jina API)")

    @torch.inference_mode()
    def rank(self, query: str, docs: Sequence[str]) -> RankedResults:
        if not docs:
            return RankedResults([])

        results = self.model.rerank(query, list(docs))

        ranked = [
            RankedDoc(
                doc_id=int(item["index"]),
                score=float(item["relevance_score"]),
            )
            for item in results
        ]

        ranked.sort(key=lambda x: x.score, reverse=True)

        return RankedResults(ranked)


# ==========================================================
# MODEL ROUTING LOGIC
# ==========================================================

def _is_jina_v3(model_name: str) -> bool:
    return "jina-reranker-v3" in model_name.lower()


def _looks_like_cross_encoder(model_name: str) -> bool:
    """
    Heuristic to decide if model should be loaded with CrossEncoder.
    """
    name = model_name.lower()
    keywords = [
        "bge",
        "reranker",
        "cross-encoder",
        "qwen",
    ]
    return any(k in name for k in keywords)


# ==========================================================
# MAIN LOADER
# ==========================================================

def load_reranker(
    model_name: str,
    device: str = "cuda",
    trust_remote_code: bool = True,
):
    """
    Unified reranker loader.

    Strategy:
    1) Jina v3 → custom transformers wrapper
    2) CrossEncoder (SentenceTransformers) → preferred for most models
       - BGE: sequence-classification
       - Qwen3: CausalLM + LogitScore (auto-detected, requires s-t >= 5.4.0)
    3) Fail loudly if nothing works
    """

    logger.info(f"[RERANKER] Requested model: {model_name}")

    # --- Case 1: Jina reranker v3 ---
    if _is_jina_v3(model_name):
        logger.info("[RERANKER] Detected Jina reranker v3 → using custom loader")
        return JinaRerankerV3(
            model_name=model_name,
            device=device,
            trust_remote_code=trust_remote_code,
        )

    # --- Case 2: CrossEncoder models (BGE, Qwen, etc.) ---
    if _looks_like_cross_encoder(model_name):
        try:
            logger.info("[RERANKER] Attempting CrossEncoder load...")
            return SentenceTransformerReranker(
                model_name=model_name,
                device=device,
                trust_remote_code=trust_remote_code,
            )
        except Exception as e:
            logger.error(f"[RERANKER] CrossEncoder load failed: {e}")
            raise RuntimeError(
                f"Failed to load reranker '{model_name}' with CrossEncoder."
            ) from e

    # --- Fallback ---
    logger.warning("[RERANKER] Unknown model type → attempting CrossEncoder fallback")

    try:
        return SentenceTransformerReranker(
            model_name=model_name,
            device=device,
            trust_remote_code=trust_remote_code,
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to load reranker '{model_name}'. No valid loader found."
        ) from e