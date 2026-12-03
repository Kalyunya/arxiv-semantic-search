
import os
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone


# Шлях до проєкту
BASE_DIR = Path(__file__).resolve().parent.parent

# Завантаження налаштувань
load_dotenv(BASE_DIR / ".env")

# Модель та індекс
MODEL_NAME = "allenai/specter2_base"
INDEX_NAME = "arxiv-papers"
NAMESPACE = "papers"

# Кількість результатів
TOP_K = 5


def connect_pinecone():
    """Підключається до Pinecone та відкриває індекс."""

    api_key = os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise ValueError("PINECONE_API_KEY не знайдено!")

    pc = Pinecone(api_key=api_key)

    existing_indexes = [
        index.name for index in pc.list_indexes()
    ]

    if INDEX_NAME not in existing_indexes:
        raise ValueError(
            f"Індекс {INDEX_NAME} не знайдено!"
        )

    return pc.Index(INDEX_NAME)


def load_model():
    """Завантажує модель SPECTER2."""

    print("Завантаження моделі SPECTER2...")

    model = SentenceTransformer(MODEL_NAME)

    print("Модель завантажена!")

    return model


def generate_query_embedding(query, model):
    """Перетворює пошуковий запит на вектор."""

    embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embedding.tolist()


def semantic_search(
    query,
    index,
    model,
    top_k=TOP_K,
    year_filter=None,
    category_filter=None
):
    """Виконує семантичний пошук із можливістю фільтрації."""

    query_vector = generate_query_embedding(
        query,
        model
    )

    filters = []

    if year_filter:
        filters.append({
            "year": {"$gte": year_filter}
        })

    if category_filter:
        filters.append({
            "category": {"$eq": category_filter}
        })

    filter_query = None

    if len(filters) == 1:
        filter_query = filters[0]

    elif len(filters) > 1:
        filter_query = {"$and": filters}

    results = index.query(
        namespace=NAMESPACE,
        vector=query_vector,
        top_k=top_k,
        include_metadata=True,
        filter=filter_query
    )

    return results


def display_results(results):
    """Виводить знайдені статті."""

    print("\n=== РЕЗУЛЬТАТИ ПОШУКУ ===")

    if not results.matches:
        print("Результатів не знайдено.")
        return

    for i, match in enumerate(results.matches, start=1):

        metadata = match.metadata or {}

        print(f"\n{i}. {metadata.get('title', 'Без назви')}")
        print(f"   ID: {match.id}")
        print(f"   arXiv ID: {metadata.get('arxiv_id', 'N/A')}")
        print(f"   Рік: {metadata.get('year', 'N/A')}")
        print(f"   Категорія: {metadata.get('category', 'N/A')}")
        print(f"   Автори: {metadata.get('authors', 'N/A')}")
        print(f"   Релевантність: {match.score:.4f}")

        abstract = metadata.get("abstract", "")

        print(f"   Анотація: {abstract[:300]}...")


def run_filter_tests(index, model):
    """Перевіряє пошук із фільтрами."""

    print("\n\n=== ПОШУК З ФІЛЬТРАМИ ===")

    # Reinforcement Learning за останні 5 років
    query = "reinforcement learning"

    print("\n--- Reinforcement Learning: від 2021 року ---")

    results = semantic_search(
        query,
        index,
        model,
        year_filter=2021
    )

    display_results(results)

    # Статті категорії cs.LG
    print("\n--- Категорія cs.LG ---")

    results = semantic_search(
        query,
        index,
        model,
        category_filter="cs.LG"
    )

    display_results(results)

    # Статті до 2015 року
    print("\n--- Статті до 2015 року ---")

    query_old = "machine learning"

    results = index.query(
        namespace=NAMESPACE,
        vector=generate_query_embedding(query_old, model),
        top_k=TOP_K,
        include_metadata=True,
        filter={
            "year": {"$lt": 2015}
        }
    )

    display_results(results)


if __name__ == "__main__":

    index = connect_pinecone()
    model = load_model()

    print("=== ARXIV SEMANTIC SEARCH ===")

    # Демонстрація фільтрованого пошуку
    run_filter_tests(index, model)

    # Інтерактивний пошук
    while True:

        query = input(
            "\nВведіть пошуковий запит "
            "(або 'exit' для виходу): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            print("Запит не може бути порожнім!")
            continue

        results = semantic_search(
            query,
            index,
            model
        )

        display_results(results)
