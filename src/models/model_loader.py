import os

from vllm import LLM
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, AutoConfig
from langchain_huggingface import HuggingFacePipeline, HuggingFaceEmbeddings
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer, models as st_models

from src.utils.setup_logging import setup_logger

# Logs configuration
logger = setup_logger()


def load_llm_mcq(model_name: str, thinker: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        dtype="auto",
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        return_full_text=False,
        repetition_penalty=1.1,
        max_new_tokens=16384 if thinker else 100,
        eos_token_id=tokenizer.eos_token_id,
    )
    return HuggingFacePipeline(pipeline=pipe), tokenizer


def load_llm_judge(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        dtype="auto",
    )
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        return_full_text=False,
        repetition_penalty=1.1,
        max_new_tokens=100,
        eos_token_id=tokenizer.eos_token_id,
    )
    return HuggingFacePipeline(pipeline=pipe), tokenizer


def load_llm_context(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        dtype="auto",
    )
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
        repetition_penalty=1.1,
        return_full_text=False,
        eos_token_id=tokenizer.eos_token_id,
    )
    return HuggingFacePipeline(pipeline=pipe), tokenizer


class MedCPTEmbeddings(Embeddings):
    def __init__(self, normalize: bool = True, batch_size: int = 32):
        self.normalize = normalize
        self.batch_size = batch_size
        self.article_encoder = self._load_encoder("ncbi/MedCPT-Article-Encoder")
        self.query_encoder   = self._load_encoder("ncbi/MedCPT-Query-Encoder")

    def _load_encoder(self, model_name: str) -> SentenceTransformer:
        word_embedding = st_models.Transformer(model_name, max_seq_length=512)
        pooling = st_models.Pooling(
            word_embedding.get_word_embedding_dimension(),
            pooling_mode_cls_token=True,
            pooling_mode_mean_tokens=False
        )
        return SentenceTransformer(modules=[word_embedding, pooling])

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.article_encoder.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=False
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.query_encoder.encode(
            text,
            normalize_embeddings=self.normalize,
            show_progress_bar=False
        ).tolist()


class VLLMEmbeddings(Embeddings):
    def __init__(self, model_name: str):
        config = AutoConfig.from_pretrained(model_name)
        self.max_length = config.max_position_embeddings - 2  # -2 because [CLS] y [SEP]
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.llm = LLM(model=model_name, enforce_eager=True)

    def _truncate(self, texts: list[str]) -> list[str]:
        return [
            self.tokenizer.decode(
                self.tokenizer(
                    t,
                    truncation=True,
                    max_length=self.max_length,
                    add_special_tokens=False
                )["input_ids"],
                skip_special_tokens=True
            )
            for t in texts
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        outputs = self.llm.embed(self._truncate(texts))
        return [o.outputs.embedding for o in outputs]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def load_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2", use_vllm=False):
    os.environ["TORCHDYNAMO_DISABLE"] = "1"

    MEDCPT_MODELS = {"ncbi/MedCPT-Query-Encoder", "ncbi/MedCPT-Article-Encoder"}

    if model_name in MEDCPT_MODELS:
        logger.info("MedCPT detected — loading asymmetric bi-encoder (Article + Query)")
        return MedCPTEmbeddings()

    if use_vllm:
        logger.info("vLLM detected — loading with vLLM backend")
        return VLLMEmbeddings(model_name)

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"trust_remote_code": True},
        encode_kwargs={'batch_size': 32, 'normalize_embeddings': True},
        show_progress=False
    )

    return embeddings