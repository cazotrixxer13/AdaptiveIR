import re
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOKEN_PATTERN = re.compile(r"(?u)\b\w+\b")

QUERY_NAMES = (
    "dataset_scifact", "query_chars", "query_tokens", "unique_token_ratio",
    "mean_token_length", "longest_token", "digit_token_ratio",
    "stopword_token_ratio", "question_mark", "quoted_phrase",
)
SCORE_NAMES = (
    "bm25_positive_hits", "bm25_top1", "bm25_top2", "bm25_top10",
    "bm25_top1_minus_top2", "bm25_top1_minus_top10", "bm25_top10_mean",
    "bm25_top10_std", "bm25_top100_mean", "bm25_top100_std",
    "bm25_top1_to_top10_mean", "bm25_top10_to_top1", "bm25_score_sum",
    "bm25_positive_hit_fraction",
)
CHEAP_FEATURE_NAMES = QUERY_NAMES + SCORE_NAMES


def query_features(text: str, dataset: str):
    words = TOKEN_PATTERN.findall(text.lower())
    n = len(words)
    arr = np.array([
        float(dataset == "scifact"), len(text), n,
        len(set(words)) / n if n else 0,
        sum(map(len, words)) / n if n else 0,
        max(map(len, words)) if n else 0,
        sum(any(c.isdigit() for c in w) for w in words) / n if n else 0,
        sum(w in ENGLISH_STOP_WORDS for w in words) / n if n else 0,
        float("?" in text), float('"' in text or "'" in text),
    ], dtype=np.float64)
    return arr


def bm25_score_features(scores, k=100):
    vals = np.asarray(list(scores)[:k], dtype=np.float64)
    a = np.pad(vals, (0, max(0, 10 - len(vals))))
    first10 = a[:10]
    first = float(a[0])
    second = float(a[1])
    tenth = float(a[9])
    avg10 = float(first10.mean())
    output = np.array([
        len(vals), first, second, tenth, first - second, first - tenth,
        avg10, float(first10.std()), float(vals.mean()) if len(vals) else 0,
        float(vals.std()) if len(vals) else 0,
        first / (avg10 + 1e-8), tenth / (first + 1e-8),
        float(vals.sum()), len(vals) / k,
    ], dtype=np.float64)
    return output


def make_features(text, dataset, scores):
    return np.concatenate([query_features(text, dataset), bm25_score_features(scores)])
