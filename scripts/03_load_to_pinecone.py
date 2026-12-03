
import os
import time
import numpy as np
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm


# Шлях до проєкту
BASE_DIR = Path(__file__).resolve().parent.parent

# Завантаження змінних середовища
load_dotenv(BASE_DIR / ".env")

# Шляхи до даних
DATA_PATH = BASE_DIR / "data" / "arxiv_subset.parquet"
EMBEDDINGS_PATH = BASE_DIR / "embeddings" / "embeddings.npy"

# Налаштування Pinecone
INDEX_NAME = "arxiv-papers"
NAMESPACE = "papers"

DIMENSION = 768
METRIC = "cosine"
BATCH_SIZE = 200


def connect_pinecone():
    """Підключається до Pinecone."""

    api_key = os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise ValueError("PINECONE_API_KEY не знайдено у .env")

    pc = Pinecone(api_key=api_key)

    print("Підключення до Pinecone успішне!")

    return pc


def create_index(pc):
    """Створює індекс, якщо його ще немає."""

    existing_indexes = [
        index.name for index in pc.list_indexes()
    ]

    if INDEX_NAME not in existing_indexes:

        print(f"Створення індексу {INDEX_NAME}...")

        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric=METRIC,
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

        # Очікуємо готовності індексу
        while not pc.describe_index(INDEX_NAME).status["ready"]:
            print("Очікування готовності індексу...")
            time.sleep(2)

        print(f"Індекс {INDEX_NAME} створено!")

    else:
        print(f"Індекс {INDEX_NAME} вже існує.")

        description = pc.describe_index(INDEX_NAME)

        if description.dimension != DIMENSION:
            raise ValueError(
                f"Невірна розмірність індексу: "
                f"{description.dimension}"
            )

        if description.metric != METRIC:
            raise ValueError(
                f"Невірна метрика індексу: "
                f"{description.metric}"
            )

    return pc.Index(INDEX_NAME)


def load_data():
    """Завантажує статті та embeddings із файлів."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Не знайдено файл даних: {DATA_PATH}"
        )

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(
            f"Не знайдено embeddings: {EMBEDDINGS_PATH}"
        )

    df = pd.read_parquet(DATA_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)

    if df.empty:
        raise ValueError("Датасет порожній!")

    if len(df) != len(embeddings):
        raise ValueError(
            f"Кількість статей ({len(df)}) "
            f"не відповідає кількості embeddings "
            f"({len(embeddings)})"
        )

    if embeddings.ndim != 2 or embeddings.shape[1] != DIMENSION:
        raise ValueError(
            f"Невірна форма embeddings: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings містять некоректні значення!")

    print(f"Статей: {len(df)}")
    print(f"Embeddings: {embeddings.shape}")

    return df, embeddings


def upload_vectors(index, df, embeddings):
    """Завантажує вектори до Pinecone пакетами."""

    for start in tqdm(
        range(0, len(df), BATCH_SIZE),
        desc="Завантаження статей"
    ):

        end = min(start + BATCH_SIZE, len(df))

        vectors = []

        for i in range(start, end):

            row = df.iloc[i]

            vectors.append({
                "id": f"paper_{i}",
                "values": embeddings[i].tolist(),
                "metadata": {
                    "arxiv_id": str(row["id"]),
                    "title": str(row["title"]),
                    "abstract": str(row["abstract"])[:500],
                    "authors": str(row["authors"])[:200],
                    "year": int(row["year"]),
                    "category": str(row["categories"])
                }
            })

        index.upsert(
            vectors=vectors,
            namespace=NAMESPACE
        )

    print("Завантаження завершено!")
    print(f"Namespace: {NAMESPACE}")


if __name__ == "__main__":

    pc = connect_pinecone()

    df, embeddings = load_data()

    index = create_index(pc)

    upload_vectors(index, df, embeddings)

    print("\nСтатистика індексу:")

    stats = index.describe_index_stats()

    print(stats)
