# Biomedical RAG Scaling

This repository contains the code, configuration files, processed evaluation
datasets, corpus metadata, and experimental outputs associated with the paper:

> **Large-Scale Biomedical RAG: Corpus Scaling, Document Representation, and Efficiency Trade-offs**

The project evaluates Retrieval-Augmented Generation (RAG) systems for
biomedical multiple-choice question answering (MCQA), focusing on how corpus
scale, document representation, retrieval quality, reranking, generator choice,
latency, and index storage interact in large-scale biomedical retrieval settings.

## Table of Contents

* [Overview](#overview)
* [Repository Structure](#repository-structure)
* [Data Availability](#data-availability)
* [Corpora and Document Representations](#corpora-and-document-representations)
* [Models](#models)
* [Installation](#installation)
* [Configuration](#configuration)
* [Usage](#usage)
* [Results](#results)
* [Auxiliary Scripts](#auxiliary-scripts)
* [Citation](#citation)

## Overview

The experiments are organized around three stages:

1. **Retriever evaluation**: first-stage retrieval is evaluated using Macro Recall@100.
2. **Reranker evaluation**: reranking is evaluated using Macro Recall@5 after reranking the top-100 retrieved documents.
3. **End-to-end MCQA evaluation**: LLM-only, RAG, and Oracle settings are compared using MCQA accuracy.

The study evaluates:

* controlled corpus scaling over PubMed and MIRIAD;
* abstract-level, full-text chunking, and TreeRAG-style document representations;
* sparse and dense retrieval models;
* several reranking architectures;
* compact 4B-parameter generator models;
* retrieval latency and index storage footprint.

## Repository Structure

```text
.
├── src/                  # Main source code
├── config/               # Experiment configuration files
├── data/                 # Evaluation datasets and corpus metadata
├── results/              # Raw experimental outputs
├── reports/              # Generated tables and figures
├── scripts/              # Data preparation, indexing, evaluation, and reporting utilities
├── docker/               # Service configuration files
├── .gitignore            # Files and directories excluded from version control
├── LICENSE               # MIT License
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```

## Data Availability

The repository includes the processed evaluation datasets and metadata required
to reproduce the main experimental analyses.

The main datasets used in the paper are:

| Dataset    |     Role | Number of questions |
| ---------- | -------: | ------------------: |
| MedAESQA   |      DEV |                  40 |
| MIRIAD     | DEV/TEST |               1,000 |
| MMLU-Med   |     TEST |               1,089 |
| MedQA-US   |     TEST |               1,273 |
| MedMCQA    |     TEST |               4,183 |
| PubMedQA   |     TEST |                 500 |
| BioASQ-Y/N |     TEST |                 618 |

MedAESQA and MIRIAD were originally open-ended QA datasets. For this study, they
were converted to the MCQA format used by the evaluation pipeline. The conversion
was performed with the auxiliary QA to MCQA pipeline: [qa-to-mcqa](https://github.com/hitz-zentroa/qa-to-mcqa).

The converted files used in the experiments are stored under `data/eval/`.

Large retrieval corpora and Elasticsearch indexes are not redistributed in full
because of size and licensing constraints. Instead, the repository provides the
configuration files, document identifiers, and processing utilities needed to
reconstruct the retrieval pools used in the experiments.

### Third-party datasets

The external evaluation datasets distributed under `data/eval/` were obtained
from the publicly released [MIRAGE benchmark](https://github.com/Teddy-XiongGZ/MIRAGE)
and ultimately originate from their respective source datasets. The files were
reformatted and, where necessary, adapted to the common evaluation schema used
in this repository.

The repository's MIT License applies only to the original code developed for
this project. Third-party datasets remain subject to the terms and attribution
requirements of their respective original sources.

## Corpora and Document Representations

The experiments use two retrieval corpora:

* **PubMed**, used for MedAESQA and the external biomedical MCQA benchmarks.
* **MIRIAD passages**, used for MIRIAD DEV and MIRIAD TEST.

The retrieval pools are evaluated at controlled corpus scales:

| Scale   | PubMed documents | MIRIAD documents |
| ------- | ---------------: | ---------------: |
| Control |              268 |            1,000 |
| Tiny    |            1,779 |            6,639 |
| Small   |           11,811 |           44,070 |
| Medium  |           78,407 |          292,563 |
| Large   |          520,509 |        1,942,196 |
| Full    |        4,252,694 |              N/A |

The corpus scales are nested: each larger scale contains the previous one plus
additional distractor documents. The corpus-scale manifests used in the experiments
are stored in `data/rag/metadata/corpus_scales/`, with one compressed ID list
per corpus scale.

PubMed manifests use PMIDs as source-document identifiers. MIRIAD manifests use
the deterministic MD5 IDs assigned to unique `passage_text` entries.

The paper compares three document representations:

| Representation | Description                                              |
| -------------- | -------------------------------------------------------- |
| Abstract       | One retrieval unit per abstract or pseudo-abstract       |
| Full-text      | Fixed-size chunks with 1600 characters and 200-character overlap |
| TreeRAG        | Hierarchical retrieval units derived from long documents |

For PubMed, abstracts are used directly for the abstract-level representation.
For MIRIAD, pseudo-abstracts are generated from the original passages because the
dataset does not provide native abstracts.

## Models

### First-stage retrievers

| Model              | Type   |
| ------------------ | ------ |
| BM25               | Sparse |
| BGE-base-en-v1.5   | Dense  |
| Qwen3-Embedding-8B | Dense  |

### Rerankers

| Model              | Type          |
| ------------------ | ------------- |
| No-Reranker        | Baseline      |
| BGE-Reranker-v2-M3 | Cross-encoder |
| Jina-Reranker-v3   | Listwise      |
| Qwen3-Reranker-8B  | LLM-based     |

### Generators

| Model            | Type                    |
| ---------------- | ----------------------- |
| Gemma-3-4B       | General                 |
| MedGemma-1.5-4B  | Biomedical              |
| Qwen3.5-4B       | General                 |
| Qwen3.5-4B-Think | General + thinking mode |

## Installation

Create a Python environment and install the required dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The experiments reported in the paper use Elasticsearch as the main retrieval
backend. Make sure Elasticsearch is available before running retrieval-based
experiments.

A Docker Compose file is provided under `docker/` for service configuration.

### vLLM installation note

Some preprocessing and index-construction steps use `vLLM` for high-throughput
generation or embedding extraction. Depending on the CUDA, PyTorch, Python, and
GPU configuration of the system, `vLLM` installation may require a compatible
pre-built wheel or a system-specific installation procedure.

If the standard installation from `requirements.txt` fails, install a `vLLM`
wheel compatible with your environment before running the steps that depend on
`vLLM`. The evaluation runs reported in the paper use Hugging Face
`transformers`-based implementations, while `vLLM` is mainly used for
high-throughput preparation steps.

## Configuration

Most experimental settings are defined in:

```text
config/config.yaml
```

This is the main configuration file used by the evaluation code. The directory
`config/sources/` contains modular configuration fragments, including model,
dataset, corpus, retriever, and evaluation settings. The main configuration file
can be rebuilt from these fragments with:

```bash
python scripts/merge_yaml.py
```

For running experiments, `config/config.yaml` should be treated as the effective
configuration file.

Before running experiments, verify that:

1. dataset paths point to valid files under `data/eval/`;
2. corpus paths point to the intended processed retrieval pools;
3. model names match the corresponding Hugging Face model identifiers;
4. Elasticsearch is running if using the backend reported in the paper;
5. output paths under `results/` and `reports/` are writable.

## Usage

The main execution entry point is:

```bash
python -m src.main
```

The exact model and dataset names depend on the entries defined in
`config/config.yaml`.

### End-to-end MCQA evaluation

End-to-end experiments compare LLM-only, RAG, and Oracle settings using MCQA
accuracy.

A typical RAG evaluation can be launched as:

```bash
python -m src.main \
  --model <MODEL_CONFIG_NAME> \
  --dataset <DATASET_NAME> \
  --mode rag \
  --backend elasticsearch \
  --task mcqa
```

For LLM-only evaluation:

```bash
python -m src.main \
  --model <MODEL_CONFIG_NAME> \
  --dataset <DATASET_NAME> \
  --mode llm_only \
  --task mcqa
```

For Oracle evaluation:

```bash
python -m src.main \
  --model <MODEL_CONFIG_NAME> \
  --dataset <DATASET_NAME> \
  --mode upper_bound \
  --task mcqa
```

The Oracle setting bypasses retrieval and provides the generator with gold
evidence directly.

### Retriever evaluation

Retriever evaluation measures first-stage retrieval quality using Macro
Recall@100. The evaluated retrievers are BM25, BGE-base-en-v1.5, and
Qwen3-Embedding-8B.

Retriever experiments should be run using the corresponding retriever
configuration, corpus scale, and document representation defined in `config/`.

Example:

```bash
python -m src.main \
  --model <RETRIEVER_CONFIG_NAME> \
  --dataset <DEV_DATASET_NAME> \
  --mode rag \
  --backend elasticsearch \
  --task mcqa
```

The retrieval outputs are stored under `results/` and are used to select the
first-stage retriever for the subsequent reranking and end-to-end stages.

### Reranker evaluation

Reranker evaluation measures Macro Recall@5 after reranking the top-100
documents retrieved by the first-stage retriever.

A typical reranking run is:

```bash
python -m src.main \
  --model <RETRIEVER_CONFIG_NAME> \
  --dataset <DEV_DATASET_NAME> \
  --mode rag \
  --backend elasticsearch \
  --task mcqa \
  --reranker \
  --reranker_model <RERANKER_MODEL_NAME>
```

The final top-5 documents are used as context in the end-to-end RAG evaluation.

## Results

Raw experimental outputs are stored under:

```text
results/
```

Generated tables and figures are stored under:

```text
reports/
```

The result files include:

* retrieval metrics;
* reranking metrics;
* end-to-end MCQA accuracy;
* latency measurements from evaluation runs.

Index-construction metadata is stored separately from `results/`. Each generated
index has a corresponding `meta.json` and `emissions.csv` under
`data/rag/vectorstore/` for dense indexes or `data/rag/indexes/` for BM25
indexes.

The figures and tables reported in the paper can be regenerated from the raw
outputs and metadata using the scripts in `scripts/`.

## Auxiliary Scripts

The `scripts/` directory contains utilities for data preparation, corpus
processing, index construction, result aggregation, and figure/table generation.

Typical auxiliary tasks include:

* preparing or inspecting datasets;
* constructing scaled retrieval corpora;
* generating pseudo-abstracts;
* building or clearing retrieval indexes;
* aggregating raw outputs;
* generating CSV, LaTeX tables, and figures.

Some auxiliary scripts were developed during earlier stages of the project and
may no longer be fully compatible with the current repository structure,
configuration files, or Elasticsearch-based workflow. They are kept for
reference and reproducibility, but some of them may require updates before they
can be run successfully.

## License

The source code, configuration files, and original documentation in this repository are released under the MIT License. See the [LICENSE](LICENSE) file for details.

Datasets, model weights, biomedical corpora, and other third-party resources are not covered by the MIT License. They remain subject to their respective original licenses and terms of use.

Processed evaluation data and experimental outputs are provided for research reproducibility. Users are responsible for verifying and complying with the licenses and usage conditions of the corresponding source datasets and models.

## Citation

If you use this code or data in your research, please cite our article:

> Adrián Sánchez-Freire, Gonzalo Pérez-Gómez, Aitziber Atutxa, and Ander Barrena. "Large-scale biomedical RAG: Corpus scaling, document representation, and efficiency trade-offs." *Knowledge-Based Systems*, 358:117518, 2027. https://doi.org/10.1016/j.knosys.2026.117518

```bibtex
@article{SANCHEZFREIRE2027117518,
  title = {Large-scale biomedical RAG: Corpus scaling, document representation, and efficiency trade-offs},
  journal = {Knowledge-Based Systems},
  volume = {358},
  pages = {117518},
  year = {2027},
  issn = {0950-7051},
  doi = {https://doi.org/10.1016/j.knosys.2026.117518},
  url = {https://www.sciencedirect.com/science/article/pii/S0950705126022446}
}
```
