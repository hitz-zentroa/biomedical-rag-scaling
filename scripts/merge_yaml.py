import yaml
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent.resolve()


def load_yaml(filepath):
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)


def build_model_matrix(models, retrievers, anchors):
    expanded = {}
    for model_key, model_cfg in models.items():
        for retriever_key, retriever_cfg in retrievers.items():
            for store_key, store_list in anchors.items():
                store_name = store_key.replace("_scales", "")
                exp_key = f"{model_key}_{store_name}_{retriever_key}"
                expanded[exp_key] = {
                    "name": model_cfg["name"],
                    "retriever": {
                        **retriever_cfg,
                        "stores": store_list
                    }
                }
    return expanded


def merge_configs():
    sources_dir = ROOT_DIR / "config" / "sources"
    output_path = ROOT_DIR / "config" / "config.yaml"

    if not sources_dir.exists():
        print(f"Error: Directory {sources_dir} not found")
        return

    print("Loading configuration sources...")

    anchors    = load_yaml(sources_dir / "anchors.yaml")
    models     = load_yaml(sources_dir / "models.yaml")
    retrievers = load_yaml(sources_dir / "retrievers.yaml")

    print("Building model matrix...")
    expanded_models = build_model_matrix(models, retrievers, anchors)

    pubmed_corpora = load_yaml(sources_dir / "corpora_pubmed.yaml")
    miriad_corpora = load_yaml(sources_dir / "corpora_miriad.yaml")

    merged_config = {
        **anchors,
        "models": expanded_models,
        "corpora": {**pubmed_corpora, **miriad_corpora},
        "paths": {
            "vectorstore": "data/rag/vectorstore",
            "indexes":     "data/rag/indexes"
        },
        "datasets":   load_yaml(sources_dir / "datasets.yaml"),
        "evaluation": load_yaml(sources_dir / "evaluation.yaml"),
    }

    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, 'w') as f:
        yaml.dump(merged_config, f, default_flow_style=False, sort_keys=False)

    print(f"Successfully merged configuration to {output_path}")
    print(f"Summary:")
    print(f"  - Anchors defined:   {len(anchors)}")
    print(f"  - Models expanded:   {len(models)} LLMs × {len(retrievers)} retrievers × {len(anchors)} stores = {len(expanded_models)} configs")
    print(f"  - Corpora indexed:   {len(pubmed_corpora) + len(miriad_corpora)}")


if __name__ == "__main__":
    merge_configs()