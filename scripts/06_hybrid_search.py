
import os
import re
import numpy as np
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from rank_bm25 import BM25Okapi


# Шлях до проєкту
BASE_DIR = Path(__file__).resolve().parent.parent

# Завантаження .env
load_dotenv(BASE_DIR / ".env")

# Шляхи до даних
DATA_PATH = BASE_DIR / "data" / "arxiv_subset.parquet"

# Модель та індекс
MODEL_NAME = "allenai/specter2_base"
INDEX_NAME = "arxiv-papers"
NAMESPACE = "papers"

# Кількість результатів
TOP_K = 5

# Reciprocal Rank Fusion
RRF_K = 60


def tokenize(text):
    """Токенізує текст для BM25."""

    return re.findall(r"\b\w+\b", str(text).lower())


def prepare_bm25():
    """Створює BM25-індекс для наукових статей."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Не знайдено файл: {DATA_PATH}"
        )

    df = pd.read_parquet(DATA_PATH)

    if df.empty:
        raise ValueError("Датасет порожній!")

    # Об'єднуємо назви та анотації
    documents = (
        df["title"].fillna("") + " " +
        df["abstract"].fillna("")
    ).tolist()

    # Токенізація
    tokenized_corpus = [
        tokenize(document)
        for document in documents
    ]

    # Створення BM25
    bm25 = BM25Okapi(tokenized_corpus)

    print(
        f"BM25-індекс створено: {len(documents)} статей"
    )

    return df, bm25


def bm25_search(query, df, bm25):
    """Виконує пошук за ключовими словами."""

    tokens = tokenize(query)

    scores = bm25.get_scores(tokens)

    top_indices = np.argsort(scores)[::-1][:TOP_K]

    results = []

    for idx in top_indices:

        results.append({
            "id": str(df.iloc[idx]["id"]),
            "title": df.iloc[idx]["title"],
            "score": float(scores[idx])
        })

    return results


def semantic_search(query, index, model):
    """Виконує семантичний пошук через Pinecone."""

    query_vector = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    results = index.query(
        namespace=NAMESPACE,
        vector=query_vector.tolist(),
        top_k=TOP_K,
        include_metadata=True
    )

    return results.matches


def reciprocal_rank_fusion(
    bm25_results,
    semantic_results
):
    """Об'єднує BM25 та семантичний пошук через RRF."""

    fused_scores = {}

    # Результати BM25
    for rank, result in enumerate(
        bm25_results,
        start=1
    ):

        doc_id = str(result["id"])

        fused_scores[doc_id] = (
            fused_scores.get(doc_id, 0)
            + 1 / (RRF_K + rank)
        )

    # Результати семантичного пошуку
    for rank, result in enumerate(
        semantic_results,
        start=1
    ):

        metadata = result.metadata or {}

        doc_id = metadata.get("arxiv_id")

        if not doc_id:
            continue

        doc_id = str(doc_id)

        fused_scores[doc_id] = (
            fused_scores.get(doc_id, 0)
            + 1 / (RRF_K + rank)
        )

    # Сортування за об'єднаним рейтингом
    ranked_results = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return ranked_results[:TOP_K]


def display_bm25_results(results):
    """Виводить результати BM25."""

    print("\n=== BM25 SEARCH RESULTS ===")

    if not results:
        print("Результатів не знайдено.")
        return

    for rank, result in enumerate(results, start=1):

        print(f"\n{rank}. {result['title']}")
        print(f"   ID: {result['id']}")
        print(f"   BM25 Score: {result['score']:.6f}")


def display_semantic_results(results):
    """Виводить результати семантичного пошуку."""

    print("\n=== VECTOR SEARCH RESULTS ===")

    if not results:
        print("Результатів не знайдено.")
        return

    for rank, result in enumerate(results, start=1):

        metadata = result.metadata or {}

        print(
            f"\n{rank}. "
            f"{metadata.get('title', 'Без назви')}"
        )

        print(
            f"   ID: "
            f"{metadata.get('arxiv_id', 'N/A')}"
        )

        print(f"   Vector Score: {result.score:.6f}")


def display_hybrid_results(results, df):
    """Виводить результати гібридного пошуку."""

    print("\n=== HYBRID SEARCH RESULTS ===")

    if not results:
        print("Результатів не знайдено.")
        return

    for rank, (doc_id, score) in enumerate(
        results,
        start=1
    ):

        paper = df[
            df["id"].astype(str) == str(doc_id)
        ]

        if paper.empty:
            continue

        paper = paper.iloc[0]

        print(f"\n{rank}. {paper['title']}")
        print(f"   ID: {doc_id}")
        print(f"   Рік: {paper['year']}")
        print(f"   RRF Score: {score:.6f}")


def connect_pinecone():
    """Підключається до індексу Pinecone."""

    api_key = os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise ValueError(
            "PINECONE_API_KEY не знайдено у .env!"
        )

    pc = Pinecone(api_key=api_key)

    existing_indexes = [
        item.name for item in pc.list_indexes()
    ]

    if INDEX_NAME not in existing_indexes:
        raise ValueError(
            f"Індекс {INDEX_NAME} не знайдено!"
        )

    return pc.Index(INDEX_NAME)


if __name__ == "__main__":

    # Створюємо BM25
    df, bm25 = prepare_bm25()

    # Підключаємося до Pinecone
    index = connect_pinecone()

    # Завантажуємо модель
    print("\nЗавантаження моделі SPECTER2...")

    model = SentenceTransformer(MODEL_NAME)

    print("\n=== ARXIV HYBRID SEARCH ===")

    # Інтерактивний пошук
    while True:

        query = input(
            "\nВведіть запит (або 'exit' для виходу): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            print("Запит не може бути порожнім!")
            continue

        # BM25
        bm25_results = bm25_search(
            query,
            df,
            bm25
        )

        # Vector Search
        semantic_results = semantic_search(
            query,
            index,
            model
        )

        # Hybrid Search
        hybrid_results = reciprocal_rank_fusion(
            bm25_results,
            semantic_results
        )

        # Виведення результатів
        display_bm25_results(bm25_results)

        display_semantic_results(
            semantic_results
        )

        display_hybrid_results(
            hybrid_results,
            df
        )
