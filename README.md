# AdaptiveIR

Activate your Python environment with CUDA-enabled PyTorch, then run:

```bash
bash run_full_pipeline.sh
```

This prepares the data, trains MiniLM and the Cross-Encoder, generates the five retrieval methods' results for router_train and validation, and trains/selects the router on validation. It does not run the official test or live evaluation.

To reuse your existing retrieval results:

```bash
bash run_final_router.sh
```

Additional mean-latency budgets (ms) can be selected on validation:

```bash
bash run_final_router.sh --budgets 30 35
```

The router bundle and selected policies are saved in `models/query_router_clean/`. Validation results (overall, FiQA, SciFact) are written to `data/router_results/clean_cascade/validation/`. Running the router again overwrites these outputs.

The retrieval settings are read directly from `retrieval_config.json`. MiniLM retains the original training defaults (5 epochs, batch size 128, learning rate 5e-5), and the Cross-Encoder retains its original training defaults (1 epoch, batch size 32, learning rate 2e-5). Neural training and retrieval use CUDA if available. The router uses scikit-learn on CPU.

The full pipeline overwrites outputs without checking provenance. After changing corpora or training settings, regenerate retrieval results before training the router. For a completely fresh rebuild, remove old `data/` and `models/` yourself if you no longer need them. MiniLM training already clears its fine-tuned embedding cache.

For inference, import `FinalCascade`, `load_frozen` and `live_retrievers` from `router.final_cascade` (with `src` on the Python path). `load_frozen()` returns the fitted bundle and the manifest containing `selected_policies`. Test evaluation belongs to the evaluation teammate; `retrieval.run_retrieval_methods` still accepts an explicit `--splits test` argument for that purpose. The older optional evaluation handoff is not directly compatible with the removed provenance checks and must be adapted separately.
