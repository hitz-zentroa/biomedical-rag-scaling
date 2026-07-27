import json

from langchain_core.prompts import PromptTemplate
from langchain_elasticsearch import ElasticsearchRetriever
from src.reranker.reranker import load_reranker

from src.pipeline.prompts import PROMPTS
from src.utils.setup_logging import setup_logger

logger = setup_logger()


# ==========================================================
# PROMPT & PIPELINES
# ==========================================================
def build_prompt_template(tokenizer, prompt_type: str, thinker: bool = False):
    prompt_config = PROMPTS[prompt_type]
    chat_format = [
        {"role": "system", "content": prompt_config["system"]},
        {"role": "user", "content": prompt_config["user"]},
    ]
    rag_prompt_template = tokenizer.apply_chat_template(
        chat_format,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinker
    )
    return PromptTemplate(template=rag_prompt_template, input_variables=prompt_config["variables"])


class PyseriniRetriever:
    def __init__(self, searcher, k):
        self.searcher = searcher
        self.k = k

    def invoke(self, query: str):
        hits = self.searcher.search(query, self.k)
        docs = []
        for hit in hits:
            raw = self.searcher.doc(hit.docid).raw()
            try:
                content = json.loads(raw)["contents"]
            except Exception:
                content = raw
            docs.append(type("Doc", (), {"page_content": content, "score": hit.score}))
        return docs


class RerankingRetriever:
    def __init__(self, base_retriever, reranker, k):
        self.base_retriever = base_retriever
        self.reranker = reranker
        self.k = k

    def invoke(self, query: str):
        docs = self.base_retriever.invoke(query)
        results = self.reranker.rank(query=query, docs=[doc.page_content for doc in docs])
        return [docs[r.doc_id] for r in results.top_k(self.k)]


class RetrievalMCQ:
    def __init__(self, retriever, llm, prompt):
        self.retriever = retriever
        self.chain = prompt | llm

    def invoke(self, inputs: dict):
        question = inputs["question"]
        choices = inputs["choices"]

        docs = self.retriever.invoke(question)
        context = "\n".join(d.page_content for d in docs)

        result = self.chain.invoke({
            "context": context,
            "question": question,
            "choices": choices,
        })

        return {
            "result": result.get("result") if isinstance(result, dict) else result,
            "context": context
        }


def build_rag_pipeline(retriever_source, llm, prompt, k, retriever_type: str = "dense",
                       backend: str = "elasticsearch", custom_query=None, reranker_cfg=None):
    if retriever_type == "dense":
        search_kwargs = {"k": k}
        if custom_query is not None:
            search_kwargs["custom_query"] = custom_query
        retriever = retriever_source.as_retriever(
            search_type="similarity",
            search_kwargs=search_kwargs
        )
    elif retriever_type == "sparse":
        if backend == "lucene":
            retriever = PyseriniRetriever(retriever_source, k=k)
        elif backend == "elasticsearch":
            retriever = ElasticsearchRetriever(
                index_name=retriever_source,
                body_func=lambda q: {"size": k, "query": {"match": {"text": q}}},
                content_field="text",
                es_url="http://localhost:9202",
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")
    else:
        raise ValueError(f"Unknown retriever_type: {retriever_type}")

    if reranker_cfg:
        reranker = load_reranker(
            reranker_cfg["model"],
            device=reranker_cfg.get("device", "cuda"),
        )

        retriever = RerankingRetriever(
            base_retriever=retriever,
            reranker=reranker,
            k=reranker_cfg["k_context"]
        )

    return RetrievalMCQ(retriever, llm, prompt)


# ==========================================================
# SYNTHETIC CONTEXT (LLM-GENERATED RAG)
# ==========================================================
class LLMRAG:
    def __init__(self, llm_context, prompt_context, llm, prompt):
        self.llm_context_chain = prompt_context | llm_context
        self.answer_chain = prompt | llm

    def invoke(self, inputs: dict):
        question = inputs["question"]
        choices = inputs["choices"]

        context = self.llm_context_chain.invoke({"question": question})
        result = self.answer_chain.invoke({
            "context": context.get("result") if isinstance(context, dict) else context,
            "question": question,
            "choices": choices,
        })

        return {
            "result": result.get("result") if isinstance(result, dict) else result,
            "context": context.get("result") if isinstance(context, dict) else context
        }


def build_llm_rag_pipeline(llm, prompt, llm_context, prompt_context):
    return LLMRAG(llm_context, prompt_context, llm, prompt)