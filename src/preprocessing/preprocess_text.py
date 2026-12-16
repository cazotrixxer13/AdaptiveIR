
import re

from utils import DATA_DIRECTORY, DATASETS, load_json, write_jsonl


def normalize_text(text):
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def combine_title_text(title, text):
    title = normalize_text(title)
    text = normalize_text(text)

    return " ".join(part for part in [title, text] if part)


def preprocess_dataset(dataset_name):
    input_dir = DATA_DIRECTORY / "parsed" / dataset_name
    output_dir = DATA_DIRECTORY / "processed" / dataset_name

    corpus = load_json(input_dir / "corpus.json")
    queries = load_json(input_dir / "queries.json")

    empty_doc_ids = set()

    processed_docs = []

    for doc_id, doc in corpus.items():
        retrieval_text = combine_title_text(doc["title"], doc["text"])

        if not retrieval_text:
            empty_doc_ids.add(doc_id)

        processed_docs.append({"doc_id": doc_id, "retrieval_text": retrieval_text})

    write_jsonl(output_dir / "corpus.jsonl", processed_docs)
    write_jsonl(output_dir / "queries.jsonl", (
        {"query_id": query_id, "text": normalize_text(query_text)}
        for query_id, query_text in queries.items()
    ))

    print(f"\nProcessed {dataset_name.upper()}")
    print(f"Documents: {len(corpus)}")
    print(f"Queries: {len(queries)}")
    print(f"Empty documents: {len(empty_doc_ids)}")

    return empty_doc_ids


def main():
    for dataset_name in DATASETS:
        preprocess_dataset(dataset_name)


if __name__ == "__main__":
    main()