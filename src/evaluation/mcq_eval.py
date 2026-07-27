import time
from collections import defaultdict

from codecarbon import EmissionsTracker

from src.utils.setup_logging import setup_logger
from src.utils.utils import normalize_answer, extract_reasoning_and_answer

logger = setup_logger()


def evaluate_mcq(mcq_pipeline, dataset, tokenizer=None):
    """
    Evaluates MCQ performance and tracks Green LLM metrics.

    Measures accuracy, confusion matrix, and sustainability metrics.
    Latency is measured at inference level only (excludes tokenization
    counting, normalization, and other bookkeeping overhead).

    Args:
        mcq_pipeline: LangChain pipeline or callable that accepts
                      {question, choices, context} and returns an answer.
        dataset:      List of dicts with keys: question, choices, answer.
        tokenizer:    Optional tokenizer for accurate token counting.
                      If None, falls back to pipeline introspection.

    Returns:
        tuple: (eval_results dict, inference_green_metrics dict)
    """
    # --- GREEN AI TRACKING START ---
    # Tracks total experiment energy (retrieval + inference + bookkeeping).
    # Inference-only latency is tracked separately via total_inference_time.
    tracker = EmissionsTracker(save_to_file=False, log_level="error")
    tracker.start()
    experiment_start = time.perf_counter()

    predictions             = []
    correct                 = 0
    confusion               = defaultdict(lambda: defaultdict(int))
    total_tokens_input      = 0
    total_tokens_output     = 0
    total_inference_time    = 0.0   # inference-only wall clock (excludes bookkeeping)

    # --- TOKENIZER RESOLUTION ---
    # Attempt to resolve tokenizer from pipeline internals if not explicitly passed.
    if tokenizer is None:
        if hasattr(mcq_pipeline, 'model') and hasattr(mcq_pipeline.model, 'tokenizer'):
            tokenizer = mcq_pipeline.model.tokenizer
        elif hasattr(mcq_pipeline, 'steps'):  # LangChain RunnableSequence
            for step in mcq_pipeline.steps:
                if hasattr(step, 'tokenizer'):
                    tokenizer = step.tokenizer
                    break

    logger.info("Starting MCQ evaluation...")

    for i, item in enumerate(dataset):
        inputs = {
            "question": item["question"],
            "choices":  "\n".join(item["choices"]),
            "context":  ""
        }

        # 1. Track input tokens (cost of reading context + question)
        if tokenizer:
            prompt_str = f"{inputs['question']} {inputs['choices']} {inputs['context']}"
            total_tokens_input += len(tokenizer.encode(prompt_str))

        try:
            # 2. Inference — timed separately to isolate pure generation latency
            t0     = time.perf_counter()
            answer = mcq_pipeline.invoke(inputs)
            t1     = time.perf_counter()
            total_inference_time += t1 - t0

            if isinstance(answer, dict):
                model_answer  = answer.get("result", "")
                context_used  = answer.get("context", "")
            else:
                model_answer  = str(answer)
                context_used  = ""

            # 3. Track output tokens (cost of generation)
            if tokenizer:
                total_tokens_output += len(tokenizer.encode(model_answer))

        except Exception as e:
            logger.error(f"Error on question {i}: {e}")
            continue

        # --- ANSWER NORMALIZATION ---
        reasoning, model_answer_clean = extract_reasoning_and_answer(model_answer)
        model_answer_norm = normalize_answer(model_answer_clean)
        gold_norm         = normalize_answer(item["answer"])

        predictions.append({
            "id": item.get("id", i),
            "question": item.get("question", ""),
            "choices": item.get("choices", []),
            "gold": gold_norm,
            "pred": model_answer_norm,
            "raw_output": model_answer,
            "context": context_used,
            "reasoning": reasoning,
        })

        if model_answer_norm == gold_norm:
            correct += 1
        confusion[gold_norm][model_answer_norm] += 1

    # --- GREEN AI TRACKING STOP ---
    emissions_kg       = tracker.stop()
    experiment_duration = time.perf_counter() - experiment_start
    energy_kwh         = tracker.final_emissions_data.energy_consumed

    total_joules  = energy_kwh * 3_600_000
    accuracy      = correct / len(dataset) if dataset else 0.0
    total_tokens  = total_tokens_input + total_tokens_output
    n             = len(dataset) if dataset else 1

    # --- GREEN METRICS ---
    # energy: absolute and per-unit consumption
    # emissions: carbon footprint at experiment and query level
    # performance: token throughput and latency
    #
    # Notes:
    #   - latency_avg_sec uses inference-only time (excludes normalization overhead)
    #   - experiment_duration_sec covers the full evaluation loop wall time
    #   - tokens_per_sec is based on inference wall time for a fair throughput estimate
    inference_green_metrics = {
        "energy": {
            "total_kwh":        energy_kwh,
            "total_joules":     total_joules,
            "joules_per_query": total_joules / n,
            "joules_per_token": total_joules / total_tokens if total_tokens > 0 else 0,
        },
        "emissions": {
            "total_kg_co2":          emissions_kg,
            "mg_co2_per_query":      (emissions_kg * 1_000_000) / n,
            "carbon_intensity_g_kwh": (emissions_kg * 1000) / energy_kwh if energy_kwh > 0 else 0,
        },
        "performance": {
            "tokens_total":            total_tokens,
            "tokens_input":            total_tokens_input,
            "tokens_output":           total_tokens_output,
            "tokens_per_sec":          total_tokens / total_inference_time if total_inference_time > 0 else 0,
            "latency_avg_sec":         total_inference_time / n,        # inference only
            "experiment_duration_sec": experiment_duration,             # full loop wall time
        }
    }

    return {
        "accuracy":         accuracy,
        "confusion_matrix": {g: dict(p) for g, p in confusion.items()},
        "results":          predictions,
    }, inference_green_metrics


def evaluate_qa(qa_pipeline, dataset, tokenizer=None):
    """
    Evaluates QA (open-ended) performance.
    Stores raw generated answers for downstream LLM-judge evaluation.
    Does NOT compute accuracy — that is delegated to the judge.

    Args:
        qa_pipeline:  LangChain pipeline that accepts {question, context}
        dataset:      List of dicts with keys: question, reference_answer
        tokenizer:    Optional tokenizer for token counting

    Returns:
        tuple: (eval_results dict, inference_green_metrics dict)
    """
    tracker = EmissionsTracker(save_to_file=False, log_level="error")
    tracker.start()
    experiment_start = time.perf_counter()

    predictions          = []
    total_tokens_input   = 0
    total_tokens_output  = 0
    total_inference_time = 0.0

    if tokenizer is None:
        if hasattr(qa_pipeline, 'model') and hasattr(qa_pipeline.model, 'tokenizer'):
            tokenizer = qa_pipeline.model.tokenizer
        elif hasattr(qa_pipeline, 'steps'):
            for step in qa_pipeline.steps:
                if hasattr(step, 'tokenizer'):
                    tokenizer = step.tokenizer
                    break

    logger.info("Starting QA evaluation...")

    for i, item in enumerate(dataset):
        inputs = {
            "question": item["question"],
            "context":  ""
        }

        if tokenizer:
            prompt_str = f"{inputs['question']} {inputs['context']}"
            total_tokens_input += len(tokenizer.encode(prompt_str))

        try:
            t0     = time.perf_counter()
            answer = qa_pipeline.invoke(inputs)
            t1     = time.perf_counter()
            total_inference_time += t1 - t0

            if isinstance(answer, dict):
                generated_answer = answer.get("result", "")
                context_used     = answer.get("context", "")
            else:
                generated_answer = str(answer)
                context_used     = ""

            if tokenizer:
                total_tokens_output += len(tokenizer.encode(generated_answer))

        except Exception as e:
            logger.error(f"Error on question {i}: {e}")
            continue

        predictions.append({
            "id":               i,
            "question":         item["question"],
            "generated_answer": generated_answer,
            "reference_answer": item.get("reference_answer", ""),
            "context":          context_used,
        })

    # --- GREEN METRICS ---
    emissions_kg        = tracker.stop()
    experiment_duration = time.perf_counter() - experiment_start
    energy_kwh          = tracker.final_emissions_data.energy_consumed
    total_joules        = energy_kwh * 3_600_000
    n                   = len(dataset) if dataset else 1
    total_tokens        = total_tokens_input + total_tokens_output

    inference_green_metrics = {
        "energy": {
            "total_kwh":        energy_kwh,
            "total_joules":     total_joules,
            "joules_per_query": total_joules / n,
            "joules_per_token": total_joules / total_tokens if total_tokens > 0 else 0,
        },
        "emissions": {
            "total_kg_co2":           emissions_kg,
            "mg_co2_per_query":       (emissions_kg * 1_000_000) / n,
            "carbon_intensity_g_kwh": (emissions_kg * 1000) / energy_kwh if energy_kwh > 0 else 0,
        },
        "performance": {
            "tokens_total":            total_tokens,
            "tokens_input":            total_tokens_input,
            "tokens_output":           total_tokens_output,
            "tokens_per_sec":          total_tokens / total_inference_time if total_inference_time > 0 else 0,
            "latency_avg_sec":         total_inference_time / n,
            "experiment_duration_sec": experiment_duration,
        }
    }

    return {
        "predictions": predictions,
    }, inference_green_metrics