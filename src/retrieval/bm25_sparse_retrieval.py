import argparse
import bm25s
from utils import (
    DATA_DIRECTORY,
    DATASETS,
    TOP_K,
    SPLITS,
    make_bm25_tokenizer,
    Retriever,
    load_split,
    run_retriever,
    print_summary,
    summarize,
)


def load_saved_bm25(dataset_name: str):
    index_dir = DATA_DIRECTORY / "bm25_index" / dataset_name
    retriever = bm25s.BM25.load(str(index_dir), load_corpus=True)
    tokenizer = make_bm25_tokenizer()
    tokenizer.load_vocab(str(index_dir))
    tokenizer.load_stopwords(str(index_dir))
    return retriever, tokenizer


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, dataset_name):
        self.retriever, self.tokenizer = load_saved_bm25(dataset_name)

        self.doc_ids = [doc["doc_id"] for doc in self.retriever.corpus]
        self.retriever.corpus = None

        self.unknown_id = self.tokenizer.word_to_id.get("")

    def search(self, query, k=TOP_K):
        token_ids = self.tokenizer.tokenize(
            [query], update_vocab=False, return_as="ids", show_progress=False
        )[0]

        result_token_ids = []
        for token in token_ids:
            if token != self.unknown_id:
                result_token_ids.append(token)

        if not result_token_ids:
            return [], []

        indices, scores = self.retriever.retrieve(
            [result_token_ids], k=k, return_as="tuple", show_progress=False, n_threads=0
        )

        final_doc_ids, final_doc_scores = [], []

        for index, score in zip(indices[0], scores[0]):
            if score > 0:
                final_doc_ids.append(self.doc_ids[index])
                final_doc_scores.append(float(score))

        return final_doc_ids, final_doc_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, default="fiqa")
    parser.add_argument("--split", choices=SPLITS, default="validation")
    args = parser.parse_args()

    retriever = BM25Retriever(args.dataset)
    queries, qrels = load_split(args.dataset, args.split)

    final_records = run_retriever(retriever, queries, qrels)
    print_summary(
        f"{retriever.name} {args.dataset}/{args.split}", summarize(final_records)
    )


if __name__ == "__main__":
    main()
