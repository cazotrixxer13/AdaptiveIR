# AdaptiveIR

AdaptiveIR learns which retrieval method to use for each query on FiQA and SciFact. It chooses among BM25, pretrained dense retrieval, fine-tuned dense retrieval, hybrid retrieval, and hybrid retrieval with a cross-encoder reranker.

## Train the full pipeline

Run these commands from the project root with venv active.

```bash
python -m pip install -r requirements.txt
bash run_full_pipeline.sh
```

The pipeline prepares the datasets, fine-tunes the retrievers, generates retrieval results and trains all three routing profiles.

## Retrain only the router

To only retrain the router for evaluating or testing just run:

```bash
bash run_final_router.sh
```
