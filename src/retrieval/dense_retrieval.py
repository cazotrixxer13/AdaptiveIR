import argparse
import shutil

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from utils import (
    DATA_DIRECTORY,
    PROJECT_ROOT,
    DATASETS,
    SPLITS,
    TOP_K,
    load_corpus,
    load_json,
    load_split,
    print_summary,
    run_retriever,
    save_json,
    summarize,
    Retriever,
)

PRETRAINED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FINETUNED_MODEL = PROJECT_ROOT / "models" / "minilm_finetuned" / "final"

MODELS = {
    "dense_pretrained": PRETRAINED_MODEL,
    "dense_finetuned": str(FINETUNED_MODEL),
}

EMBEDDING_DIR = DATA_DIRECTORY / "embeddings"
ENCODE_BATCH_SIZE = 64

def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def clear_embedding_cache(model_key):
    try:
        shutil.rmtree(EMBEDDING_DIR / model_key)
    except FileNotFoundError:
        pass

def encode_corpus(model: SentenceTransformer, model_key, dataset_name):
    cache_directory = EMBEDDING_DIR / model_key / dataset_name
    embeddings_folder = cache_directory / "embeddings.npy"
    doc_ids_folder = cache_directory / "doc_ids.json"

    if embeddings_folder.exists() and doc_ids_folder.exists():
        print(
            f"Loading the cached {model_key} embeddings for the dataset {dataset_name}"
        )
        return load_json(doc_ids_folder), np.load(embeddings_folder)

    cache_directory.mkdir(parents=True, exist_ok=True)

    doc_ids, document_text = load_corpus(dataset_name)
    print(f"Encoding {len(document_text)} {dataset_name} documents with {model_key}...")

    embeddings = model.encode(
        document_text,
        batch_size=ENCODE_BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)

    np.save(embeddings_folder, embeddings)
    save_json(doc_ids_folder, doc_ids)

    print(f"Encoding done.")

    return doc_ids, embeddings


class DenseRetriever(Retriever):
    def __init__(self, model_name, dataset_name):
        self.name = model_name

        self.device = get_device()
        self.uses_cuda = self.device == "cuda"
        print(f"{self.name}: Using device {self.device}")

        self.model = SentenceTransformer(MODELS[model_name], device=self.device)

        self.doc_ids, embeddings = encode_corpus(self.model, model_name, dataset_name)
        self.embeddings = torch.from_numpy(embeddings).to(self.device)

    @torch.inference_mode()
    def search(self, query, k=TOP_K):
        embedded_query = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
        )

        similarity_scores = embedded_query @ self.embeddings.T
        final_scores, final_indices = torch.topk(
            similarity_scores[0], k=min(k, similarity_scores.shape[1])
        )

        doc_ids = [self.doc_ids[index] for index in final_indices.tolist()]
        return doc_ids, final_scores.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, default="fiqa")
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--model", choices=list(MODELS), default="dense_pretrained")
    args = parser.parse_args()

    retriever = DenseRetriever(args.model, args.dataset)
    queries, qrels = load_split(args.dataset, args.split)

    final_records = run_retriever(retriever, queries, qrels)
    print_summary(
        f"{retriever.name} {args.dataset}/{args.split}", summarize(final_records)
    )


if __name__ == "__main__":
    main()
