import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Optional

from vllm import LLM, SamplingParams
from tqdm import tqdm

from src.config.loader import load_config
from src.pipeline.prompts import PROMPTS

SKIP_THRESHOLD_TOKENS = 300  # If passage is already short enough, skip the LLM


class BiomedicalSummarizer:
    def __init__(
            self,
            model_name: str = "Qwen/Qwen3.5-35B-A3B",
            tensor_parallel_size: int = 1,
            gpu_memory_utilization: float = 0.90,
            max_model_len: Optional[int] = None,
    ):
        print(f"Loading model {model_name}...")
        print(f"Tensor parallel size: {tensor_parallel_size}")
        print(f"GPU memory utilization: {gpu_memory_utilization}")
        print(f"Skip threshold: <= {SKIP_THRESHOLD_TOKENS} tokens")

        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            trust_remote_code=True,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            download_dir=None,
            enforce_eager=True,
        )

        self.tokenizer = self.llm.get_tokenizer()

        self.sampling_params = SamplingParams(
            temperature=0.2,
            top_p=0.95,
            max_tokens=450,
            repetition_penalty=1.1,
            stop_token_ids=[self.tokenizer.eos_token_id],
        )

    def create_prompt(self, content: str) -> str:
        prompt_config = PROMPTS["summarize"]
        messages = [
            {"role": "system", "content": prompt_config["system"]},
            {"role": "user", "content": prompt_config["user"].format(content=content)}
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def summarize_batch(self, documents: List[Dict]) -> List[Dict]:
        docs_to_summarize = []
        docs_to_skip = []
        doc_indices = []

        for idx, doc in enumerate(documents):
            content = doc.get('content', '')
            doc_copy = doc.copy()
            title = doc_copy.get('title', '').strip()

            if self.count_tokens(content) <= SKIP_THRESHOLD_TOKENS:
                doc_copy['content'] = content.strip()
                doc_copy['contents'] = f"{title}. {content.strip()}" if title else content.strip()
                doc_copy['_stat'] = 'skipped'
                docs_to_skip.append(doc_copy)
            else:
                docs_to_summarize.append(doc_copy)
                doc_indices.append(idx)

        results = []
        if docs_to_summarize:
            prompts = [self.create_prompt(doc['content']) for doc in docs_to_summarize]
            outputs = self.llm.generate(prompts, self.sampling_params)

            for doc, output in zip(docs_to_summarize, outputs):
                summary = output.outputs[0].text.strip()
                title = doc.get('title', '').strip()
                doc['content'] = summary
                doc['contents'] = f"{title}. {summary}" if title else summary
                doc['_stat'] = 'summarized'
                results.append(doc)

        # Merge back in original order
        all_results = []
        summarized_idx = 0
        skipped_idx = 0
        for idx in range(len(documents)):
            if idx in doc_indices:
                all_results.append(results[summarized_idx])
                summarized_idx += 1
            else:
                all_results.append(docs_to_skip[skipped_idx])
                skipped_idx += 1

        return all_results

    def process_file(
            self,
            input_file: str,
            output_file: str,
            batch_size: int = 1024,
            checkpoint_interval: int = 10000,
            resume: bool = True,
            num_shards: int = 1,
            shard_index: int = 0,
    ):
        output_path = Path(output_file)

        if num_shards > 1:
            print(f"Sharding enabled: shard {shard_index + 1} of {num_shards}")

        # Resume support
        processed_ids = set()
        if resume and output_path.exists():
            print(f"Resuming from: {output_file}")
            with open(output_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        processed_ids.add(json.loads(line)['id'])
            print(f"Already processed: {len(processed_ids):,} documents")

        # Count total lines and shard size
        total_lines = sum(1 for line in open(input_file, 'r', encoding='utf-8') if line.strip())
        shard_total = sum(
            1 for i, line in enumerate(open(input_file, 'r', encoding='utf-8'))
            if line.strip() and (num_shards == 1 or i % num_shards == shard_index)
        )
        print(f"Total documents in corpus: {total_lines:,}")
        print(f"Documents assigned to this shard: {shard_total:,}")

        batch = []
        processed = skipped_resume = summarized = skipped_short = 0
        start_time = time.time()

        mode = 'a' if (resume and output_path.exists()) else 'w'
        with open(input_file, 'r', encoding='utf-8') as infile, \
                open(output_file, mode, encoding='utf-8', buffering=1024 * 1024) as outfile:

            pbar = tqdm(total=shard_total, desc=f"Shard {shard_index}/{num_shards-1}", unit="docs")
            if resume:
                pbar.update(len(processed_ids))

            for line_num, line in enumerate(infile):
                if not line.strip():
                    continue

                # Sharding filter: each process only handles its assigned lines
                if num_shards > 1 and (line_num % num_shards) != shard_index:
                    continue

                doc = json.loads(line)
                if doc['id'] in processed_ids:
                    skipped_resume += 1
                    pbar.update(1)
                    continue

                batch.append(doc)

                if len(batch) >= batch_size:
                    results = self.summarize_batch(batch)
                    for res in results:
                        stat = res.pop('_stat', None)
                        if stat == 'summarized':
                            summarized += 1
                        else:
                            skipped_short += 1
                        outfile.write(json.dumps(res, ensure_ascii=False) + '\n')

                    processed += len(batch)
                    pbar.update(len(batch))

                    elapsed = time.time() - start_time
                    pbar.set_postfix({
                        'rate': f'{processed / elapsed:.1f} docs/s',
                        'summarized': summarized,
                        'skipped': skipped_short
                    })

                    if processed % checkpoint_interval == 0:
                        outfile.flush()

                    batch = []

            # Last batch
            if batch:
                results = self.summarize_batch(batch)
                for res in results:
                    stat = res.pop('_stat', None)
                    if stat == 'summarized':
                        summarized += 1
                    else:
                        skipped_short += 1
                    outfile.write(json.dumps(res, ensure_ascii=False) + '\n')
                processed += len(batch)
                pbar.update(len(batch))

            pbar.close()

        elapsed = time.time() - start_time
        total_new = summarized + skipped_short
        print(f"\n{'=' * 60}")
        print(f"Shard {shard_index}/{num_shards - 1} complete!")
        print(f"New documents processed: {total_new:,}")
        if total_new > 0:
            print(f"  - Summarized (LLM):  {summarized:,} ({100 * summarized / total_new:.1f}%)")
            print(f"  - Skipped (short):   {skipped_short:,} ({100 * skipped_short / total_new:.1f}%)")
        print(f"Already done (resumed): {skipped_resume:,}")
        print(f"Time elapsed: {elapsed / 3600:.2f}h  |  Avg rate: {total_new / elapsed:.1f} docs/s")
        print(f"{'=' * 60}")


def main():
    ROOT_DIR = Path(__file__).parent.parent.resolve()
    CONFIG = load_config(ROOT_DIR)
    CORPORA = CONFIG["corpora"]

    input_file = Path(CORPORA["miriad_large_fulltext"]["processed"]) / "corpus.jsonl"
    output_base = Path(CORPORA["miriad_large_abstracts"]["chunked"])

    parser = argparse.ArgumentParser(
        description='Biomedical corpus summarization using vLLM',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Input:  {input_file}\nOutput: {output_base}/corpus[_shardN].jsonl"
    )
    parser.add_argument('--input', type=Path, default=input_file)
    parser.add_argument('--output', type=Path, default=None,
                        help='Output file path. Auto-generated as corpus_shardN.jsonl when --num-shards > 1')
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--tensor-parallel', type=int, default=1)
    parser.add_argument('--gpu-memory', type=float, default=0.90)
    parser.add_argument('--model', default='Qwen/Qwen3.5-35B-A3B')
    parser.add_argument('--checkpoint-interval', type=int, default=10000)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-model-len', type=int, default=32768)
    parser.add_argument('--num-shards', type=int, default=1,
                        help='Total number of shards (parallel workers)')
    parser.add_argument('--shard-index', type=int, default=0,
                        help='Index of this shard (0-based, must be < num-shards)')

    args = parser.parse_args()

    # Validate shard args
    if args.shard_index >= args.num_shards:
        raise ValueError(f"--shard-index ({args.shard_index}) must be < --num-shards ({args.num_shards})")

    # Auto-generate output path when sharding
    if args.output is None:
        output_dir = output_base
        output_dir.mkdir(parents=True, exist_ok=True)
        if args.num_shards > 1:
            output_file = output_dir / f"corpus_shard{args.shard_index}.jsonl"
        else:
            output_file = output_dir / "corpus.jsonl"
    else:
        output_file = args.output
        output_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"Output file: {output_file}")

    summarizer = BiomedicalSummarizer(
        model_name=args.model,
        tensor_parallel_size=args.tensor_parallel,
        gpu_memory_utilization=args.gpu_memory,
        max_model_len=args.max_model_len
    )

    summarizer.process_file(
        input_file=args.input,
        output_file=output_file,
        batch_size=args.batch_size,
        checkpoint_interval=args.checkpoint_interval,
        resume=args.resume,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )


if __name__ == '__main__':
    main()