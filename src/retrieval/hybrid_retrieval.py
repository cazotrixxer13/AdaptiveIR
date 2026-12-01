import argparse

import numpy as np
from sentence_transformers import CrossEncoder

from retrieval.bm25_sparse_retrieval import BM25Retriever
from retrieval.dense_retrieval import DenseRetriever, get_device
from utils import (
    PROJECT_ROOT,
    TOP_K,
    load_corpus,
    load_split,
    print_summary,
    run_retriever,
    summarize,
    Retriever,
)

RRF_K = 60

CROSS_ENCODER_BASE = "cross-encoder/ms-marco-MiniLM-L6-v2"
CROSS_ENCODER_FINETUNED = PROJECT_ROOT / "models" / "cross_encoder_finetuned" / "final"
CROSS_ENCODER_MODELS = {
    "pretrained": CROSS_ENCODER_BASE,
    "finetuned": str(CROSS_ENCODER_FINETUNED),
}

# None: Crossencoder will be used as the final ranking
# RRF: RRF will be used between the Crossencoder and the Hybrid ranking
FUSION_MODES = ["none", "rrf"]


def rrf(rankings: list[list[str]], k=RRF_K):
    scores = {}

    for retrieval_method in rankings:
        for rank, doc_id in enumerate(retrieval_method, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank))

    def get_score(item):
        return item[1]

    fused_scores = sorted(scores.items(), key=get_score, reverse=True)

    return [doc_id for doc_id, _ in fused_scores], [score for _, score in fused_scores]


class HybridRetriever(Retriever):
    name = "hybrid"

    def __init__(
        self, sparse_retriever: Retriever, dense_retriever: Retriever, depth=TOP_K
    ):
        self.sparse = sparse_retriever
        self.dense = dense_retriever
        self.depth = depth

    def search(self, query, k=TOP_K):
        sparse_ids, _ = self.sparse.search(query, self.depth)
        dense_ids, _ = self.dense.search(query, self.depth)

        doc_ids, scores = rrf([sparse_ids, dense_ids])
        return doc_ids[:k], scores[:k]


class HybridRerankRetriever(Retriever):

    name = "hybrid_rerank"

    def __init__(
        self,
        hybrid_retriever: Retriever,
        dataset_name,
        reranker="pretrained",
        fusion="none",
        rerank_depth=TOP_K,
    ):
        if fusion not in FUSION_MODES:
            raise ValueError(
                f"unknown fusion mode {fusion!r}, expected one of {FUSION_MODES}"
            )

        self.hybrid = hybrid_retriever
        self.rerank_depth = rerank_depth
        self.fusion = fusion
        model_name = CROSS_ENCODER_MODELS.get(reranker, reranker)
        self.cross_encoder = CrossEncoder(model_name, device=get_device())

        doc_ids, texts = load_corpus(dataset_name)
        self.doc_texts = dict(zip(doc_ids, texts))

    def search(self, query, k=TOP_K):
        candidate_ids, _ = self.hybrid.search(query, self.rerank_depth)

        if not candidate_ids:
            return [], []

        cross_encoder_pairs = [
            (query, self.doc_texts[doc_id]) for doc_id in candidate_ids
        ]

        scores = self.cross_encoder.predict(
            cross_encoder_pairs,
            batch_size=len(cross_encoder_pairs),
            show_progress_bar=False,
        )

        document_order = np.argsort(-scores, kind="stable")  # sort descending
        reranked_ids = [candidate_ids[i] for i in document_order]

        if self.fusion == "rrf":
            doc_ids, fused_scores = rrf([reranked_ids, candidate_ids])
            return doc_ids[:k], fused_scores[:k]

        return reranked_ids[:k], scores[document_order[:k]].tolist()


def build_hybrid(dataset_name, rerank=False, reranker="pretrained", fusion="none"):
    bm25 = BM25Retriever(dataset_name)
    dense = DenseRetriever("dense_finetuned", dataset_name)
    hybrid = HybridRetriever(bm25, dense)

    if not rerank:
        return hybrid

    return HybridRerankRetriever(hybrid, dataset_name, reranker=reranker, fusion=fusion)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["fiqa", "scifact"], default="fiqa")
    parser.add_argument("--split", default="validation")
    parser.add_argument(
        "--method", choices=["hybrid", "hybrid_rerank"], default="hybrid"
    )
    parser.add_argument(
        "--reranker",
        default="pretrained",
        help="'pretrained', 'finetuned' or a path to a cross encoder",
    )
    parser.add_argument("--fusion", choices=FUSION_MODES, default="rrf")
    args = parser.parse_args()

    retriever = build_hybrid(
        args.dataset,
        rerank=args.method == "hybrid_rerank",
        reranker=args.reranker,
        fusion=args.fusion,
    )
    queries, qrels = load_split(args.dataset, args.split)

    records = run_retriever(retriever, queries, qrels)
    print_summary(f"{args.method} {args.dataset}/{args.split}", summarize(records))


if __name__ == "__main__":
    main()
