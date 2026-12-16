import argparse
import gc

import torch

from retrieval.bm25_sparse_retrieval import BM25Retriever
from retrieval.dense_retrieval import DenseRetriever
from retrieval.hybrid_retrieval import (
    FUSION_MODES,
    HybridRerankRetriever,
    HybridRetriever,
    retrieval_settings,
)
from utils import (
    DATA_DIRECTORY,
    DATASETS,
    load_split,
    print_summary,
    run_retriever,
    save_json,
    write_jsonl,
    summarize,
)

# The order is important
METHODS = ["bm25", "dense_pretrained", "dense_finetuned", "hybrid", "hybrid_rerank"]
SPLITS = ["router_train", "validation", "test"]
DEFAULT_SPLITS = ["router_train", "validation"]

RESULTS_DIR = DATA_DIRECTORY / "retrieval_results"
LABELS_DIR = DATA_DIRECTORY / "router_labels"


def build_retrievers(dataset_name, reranker=None, fusion=None):
    settings = retrieval_settings(dataset_name)
    bm25 = BM25Retriever(dataset_name)
    dense_pretrained = DenseRetriever("dense_pretrained", dataset_name)
    dense_finetuned = DenseRetriever("dense_finetuned", dataset_name)
    hybrid = HybridRetriever(bm25, dense_finetuned, dense_weight=settings["dense_weight"])
    hybrid_rerank = HybridRerankRetriever(
        hybrid, dataset_name, reranker=reranker or settings["reranker"],
        fusion=fusion or settings["rerank_fusion"],
        rerank_depth=settings["rerank_depth"],
    )

    return {
        "bm25": bm25,
        "dense_pretrained": dense_pretrained,
        "dense_finetuned": dense_finetuned,
        "hybrid": hybrid,
        "hybrid_rerank": hybrid_rerank,
    }


def best_method(ndcg_per_method):
    best_score = max(ndcg_per_method.values())

    for method in METHODS:
        if ndcg_per_method[method] == best_score:
            return method


def build_router_labels(dataset_name, results_per_method):
    rows = []
    number_of_queries = len(results_per_method[METHODS[0]])

    for i in range(number_of_queries):
        query_id = results_per_method[METHODS[0]][i]["query_id"]

        assert all(
            results_per_method[m][i]["query_id"] == query_id for m in METHODS
        ), f"query order differs between methods at position {i} ({dataset_name})"

        ndcg = {m: results_per_method[m][i]["ndcg@10"] for m in METHODS}
        latency = {m: results_per_method[m][i]["latency_ms"] for m in METHODS}

        rows.append(
            {
                "dataset": dataset_name,
                "query_id": query_id,
                "ndcg@10": ndcg,
                "latency_ms": latency,
                "best_method": best_method(ndcg),
            }
        )

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS, choices=SPLITS)
    parser.add_argument(
        "--reranker",
        default=None,
        help="'pretrained' / 'finetuned' or a path to a cross encoder",
    )
    parser.add_argument("--rerank-fusion", choices=FUSION_MODES, default=None)
    args = parser.parse_args()

    generate_retrieval_results(args.datasets, args.splits, args.reranker, args.rerank_fusion)


def generate_retrieval_results(datasets=DATASETS, splits=DEFAULT_SPLITS, reranker=None, fusion=None):
    summary = {}
    router_labels = {split: [] for split in splits}

    for dataset_name in datasets:
        print(f"\n[===== {dataset_name.upper()} =====]")
        retrievers = build_retrievers(dataset_name, reranker, fusion)
        summary[dataset_name] = {}

        for split in splits:
            queries, qrels = load_split(dataset_name, split)
            print(f"\n--- {split}: {len(qrels)} queries ---")
            results_per_method = {}

            for method in METHODS:
                records = run_retriever(
                    retrievers[method], queries, qrels, show_progress=False
                )
                results_per_method[method] = records

                write_jsonl(
                    RESULTS_DIR / dataset_name / split / f"{method}.jsonl", records
                )
                summary[dataset_name].setdefault(split, {})[method] = summarize(records)
                print_summary(method, summary[dataset_name][split][method])

            router_labels[split].extend(
                build_router_labels(dataset_name, results_per_method)
            )

        del retrievers
        gc.collect()
        torch.cuda.empty_cache()

    for split, rows in router_labels.items():
        write_jsonl(LABELS_DIR / f"{split}.jsonl", rows)

    save_json(RESULTS_DIR / "summary.json", summary, indent=2)
    print(f"\nResults written to {RESULTS_DIR} and {LABELS_DIR}")


if __name__ == "__main__":
    main()
