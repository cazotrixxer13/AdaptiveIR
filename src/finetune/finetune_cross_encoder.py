import argparse
import gc
import random

import numpy as np
import torch
from datasets import Dataset
from sentence_transformers.cross_encoder import (
    CrossEncoder,
    CrossEncoderTrainer,
    CrossEncoderTrainingArguments,
)
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

from retrieval.bm25_sparse_retrieval import BM25Retriever
from retrieval.dense_retrieval import DenseRetriever, get_device
from retrieval.hybrid_retrieval import (
    CROSS_ENCODER_BASE,
    CROSS_ENCODER_FINETUNED,
    CROSS_ENCODER_MODELS,
    FUSION_MODES,
    HybridRetriever,
    rrf,
)
from utils import DATASETS, TOP_K, compute_metrics, load_corpus, load_split

SEED = 6
MAX_LENGTH = 512
EVAL_BATCH_SIZE = 32


def fine_tune(train_dataset, num_negatives, epochs, batch_size, learning_rate):
    model = CrossEncoder(
        CROSS_ENCODER_BASE, num_labels=1, max_length=MAX_LENGTH, device=get_device()
    )

    # Multiply the error of every positive by num_negatives (e.g 5) so both pos and neg contribute evenly
    loss = BinaryCrossEntropyLoss(
        model, pos_weight=torch.tensor(float(num_negatives), device=model.device)
    )
    print("Cross-Encoder training device:", model.device)

    training_args = CrossEncoderTrainingArguments(
        output_dir=str(CROSS_ENCODER_FINETUNED.parent / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        seed=SEED,
        save_strategy="no",
        eval_strategy="no",
        logging_steps=50,
        report_to="none",
    )

    trainer = CrossEncoderTrainer(
        model=model, args=training_args, train_dataset=train_dataset, loss=loss
    )
    trainer.train()

    model.save(str(CROSS_ENCODER_FINETUNED))
    print("Finetuned crossencoder saved to:", CROSS_ENCODER_FINETUNED)


# The candidate lists are scored in large batches to make it faster
def evaluate_on_validation(hybrids, rerankers):
    for dataset_name, hybrid in hybrids.items():
        queries, qrels = load_split(dataset_name, "validation")
        doc_ids, texts = load_corpus(dataset_name)
        doc_texts = dict(zip(doc_ids, texts))

        query_ids = sorted(qrels)
        candidates = {qid: hybrid.search(queries[qid], TOP_K)[0] for qid in query_ids}
        pairs = [
            (queries[qid], doc_texts[d]) for qid in query_ids for d in candidates[qid]
        ]

        for reranker in rerankers:
            model = CrossEncoder(CROSS_ENCODER_MODELS[reranker], max_length=MAX_LENGTH, device=get_device())
            all_scores = model.predict(
                pairs, batch_size=EVAL_BATCH_SIZE, show_progress_bar=False
            )

            for fusion in FUSION_MODES:
                metrics, offset = [], 0

                for qid in query_ids:
                    cand = candidates[qid]
                    scores = all_scores[offset : offset + len(cand)]
                    offset += len(cand)
                    reranked = [cand[i] for i in np.argsort(-scores, kind="stable")]

                    if fusion == "rrf":
                        reranked, _ = rrf([reranked, cand])

                    metrics.append(compute_metrics(reranked[:TOP_K], qrels[qid]))

                means = {m: np.mean([row[m] for row in metrics]) for m in metrics[0]}
                print(
                    f"{dataset_name} {reranker}/{fusion}".ljust(24)
                    + "  ".join(f"{m}={v:.4f}" for m, v in means.items())
                )

            del model
            gc.collect()
            torch.cuda.empty_cache()


# Negatives come from the hybrid pool minus every relevant document
def mine_training_examples(dataset_name, hybrid, num_negatives, mining_depth, rng):
    queries, qrels = load_split(dataset_name, "retriever_train")
    doc_ids, texts = load_corpus(dataset_name)
    doc_texts = dict(zip(doc_ids, texts))

    rows = {"query": [], "passage": [], "label": []}
    skipped_no_negatives = 0

    for query_id in sorted(qrels):
        query = queries[query_id].strip()
        positives = [
            d
            for d, score in sorted(qrels[query_id].items())
            if score > 0 and d in doc_texts
        ]

        if not query or not positives:
            continue

        candidates, _ = hybrid.search(query, mining_depth)
        judged = set(qrels[query_id])
        pool = [d for d in candidates if d not in judged]

        if not pool:
            skipped_no_negatives += 1
            continue

        rng.shuffle(pool)
        next_negative = 0

        for positive in positives:
            rows["query"].append(query)
            rows["passage"].append(doc_texts[positive])
            rows["label"].append(1.0)

            for _ in range(min(num_negatives, len(pool))):
                rows["query"].append(query)
                rows["passage"].append(doc_texts[pool[next_negative % len(pool)]])
                rows["label"].append(0.0)
                next_negative += 1

    num_pos = int(sum(rows["label"]))
    print(
        f"{dataset_name}: {num_pos} positives, {len(rows['label']) - num_pos} negatives "
        f"({skipped_no_negatives} queries without negatives skipped)"
    )
    return rows


def build_hybrids():
    hybrids = {}

    for dataset_name in DATASETS:
        bm25 = BM25Retriever(dataset_name)
        dense = DenseRetriever("dense_finetuned", dataset_name)
        hybrids[dataset_name] = HybridRetriever(bm25, dense)

    return hybrids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument(
        "--num-negatives", type=int, default=5, help="hard negatives per positive"
    )
    parser.add_argument(
        "--mining-depth",
        type=int,
        default=TOP_K,
        help="hybrid topk to draw negatives from",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="do not evaluate on the validation split",
    )
    parser.add_argument(
        "--eval-pretrained",
        action="store_true",
        help="also evaluate the pretrained cross encoder",
    )
    args = parser.parse_args()

    rng = random.Random(SEED)
    hybrids = build_hybrids()

    rows = {"query": [], "passage": [], "label": []}
    for dataset_name in DATASETS:
        dataset_rows = mine_training_examples(
            dataset_name,
            hybrids[dataset_name],
            args.num_negatives,
            args.mining_depth,
            rng,
        )
        for column in rows:
            rows[column].extend(dataset_rows[column])

    train_dataset = Dataset.from_dict(rows).shuffle(seed=SEED)
    print(f"Training rows: {len(train_dataset)}")

    fine_tune(train_dataset, args.num_negatives, args.epochs, args.batch_size, args.lr)
    gc.collect()
    torch.cuda.empty_cache()

    if not args.skip_eval:
        rerankers = (
            ["pretrained", "finetuned"] if args.eval_pretrained else ["finetuned"]
        )
        evaluate_on_validation(hybrids, rerankers)


if __name__ == "__main__":
    main()
