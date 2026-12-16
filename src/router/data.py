"""Join frozen retrieval outcomes with split queries by (dataset, query_id).

The final gates use retrieval-aware features, not cached TF-IDF/SVD vectors.
"""
from dataclasses import dataclass

import numpy as np

from utils import DATASETS, DATA_DIRECTORY, load_json, read_jsonl

METHODS = ("bm25", "dense_pretrained", "dense_finetuned", "hybrid", "hybrid_rerank")
METHOD_INDEX = {name: index for index, name in enumerate(METHODS)}


@dataclass
class RouterData:
    split: str
    keys: list[tuple[str, str]]
    texts: list[str]
    quality: np.ndarray
    latency: np.ndarray

    @property
    def datasets(self):
        return [dataset for dataset, _ in self.keys]


def load_router_data(split):
    """Join retrieval labels and query text by dataset and query ID."""
    expected_text = {
        (ds, str(qid)): text
        for ds in DATASETS
        for qid, text in load_json(DATA_DIRECTORY / "splits" / ds / f"queries_{split}.json").items()
    }
    labels = {
        (str(row["dataset"]), str(row["query_id"])): row
        for row in read_jsonl(DATA_DIRECTORY / "router_labels" / f"{split}.jsonl")
    }
    keys = sorted(expected_text)
    quality = np.asarray([[labels[key]["ndcg@10"][m] for m in METHODS] for key in keys], dtype=float)
    latency = np.asarray([[labels[key]["latency_ms"][m] for m in METHODS] for key in keys], dtype=float)
    return RouterData(split, keys, [expected_text[key] for key in keys], np.clip(quality, 0, 1), latency)

