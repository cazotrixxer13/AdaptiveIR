import argparse

import torch
from datasets import DatasetDict, load_dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer import losses
from sentence_transformers.sentence_transformer.training_args import (
    BatchSamplers,
    MultiDatasetBatchSamplers,
)

from utils import DATASETS, PROJECT_ROOT
from retrieval.dense_retrieval import clear_embedding_cache, get_device

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OUTPUT_DIR = PROJECT_ROOT / "models" / "minilm_finetuned"
SEED = 6


def load_training_pairs():
    datasets = {}

    for dataset in DATASETS:
        path = (
            PROJECT_ROOT
            / "data"
            / "training"
            / dataset
            / "retriever_model_inputs.jsonl"
        )
        datasets[dataset] = load_dataset("json", data_files=str(path), split="train")

    return DatasetDict(datasets)


def fine_tune(train_dataset, epochs, batch_size, learning_rate):
    model = SentenceTransformer(BASE_MODEL, device=get_device())
    print("MiniLM training device:", model.device)
    print("Tokenizer:", type(model.tokenizer).__name__)
    print("Max sequence length:", model.max_seq_length)
    print("Embedding dimensions:", model.get_embedding_dimension())

    loss = losses.MultipleNegativesRankingLoss(model)

    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        multi_dataset_batch_sampler=MultiDatasetBatchSamplers.PROPORTIONAL,
        seed=SEED,
        save_strategy="no",
        eval_strategy="no",
        logging_steps=20,
        report_to="none",
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        loss=loss,
    )
    trainer.train()

    final_dir = OUTPUT_DIR / "final"
    model.save(str(final_dir))
    print("Fine-tuned model saved to:", final_dir)

    clear_embedding_cache("dense_finetuned")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    train_dataset = load_training_pairs()

    for name, dataset in train_dataset.items():
        print(f"{name}: {len(dataset)} training pairs, columns {dataset.column_names}")

    sample = train_dataset["fiqa"][0]
    print("Sample anchor:", sample["anchor"][:100])
    print("Sample positive:", sample["positive"][:100])

    fine_tune(train_dataset, args.epochs, args.batch_size, args.lr)


if __name__ == "__main__":
    main()
