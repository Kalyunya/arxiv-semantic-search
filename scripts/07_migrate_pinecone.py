
import os
import time
import numpy as np
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm


# Шляхи проєкту
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "arxiv_subset.parquet"
EMBEDDINGS_PATH = BASE_DIR / "embeddings" / "embeddings.npy"

# Pinecone
OLD_INDEX_NAME = "arxiv-semantic-search"
NEW_INDEX_NAME = "arxiv-papers"

NAMESPACE = "papers"

DIMENSION = 768
METRIC = "cosine"
BATCH_SIZE = 200

load_dotenv(BASE_DIR / ".env")


def connect_pinecone():
    """Підключення до Pinecone."""

    api_key = os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise ValueError("PINECONE_API_KEY не знайдено!")

    pc = Pinecone(api_key=api_key)

    print("Підключення до Pinecone успішне!")

    return pc


def get_index_names(pc):
    """Повертає список наявних індексів."""

    return [item.name for item in pc.list_indexes()]


def load_local_data():
    """Завантажує Parquet та готові embeddings."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(EMBEDDINGS_PATH)

    df = pd.read_parquet(DATA_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)

    if len(df) != len(embeddings):
        raise ValueError(
            f"Кількість статей ({len(df)}) "
            f"не відповідає embeddings ({len(embeddings)})"
        )

    if embeddings.shape != (len(df), DIMENSION):
        raise ValueError(
            f"Неправильна форма embeddings: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Embeddings містять NaN або нескінченні значення!"
        )

    required_columns = {
        "id", "title", "abstract", "authors", "categories", "year"
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Відсутні колонки: {required_columns - set(df.columns)}"
        )

    if df[list(required_columns)].isna().any().any():
        raise ValueError(
            "У необхідних колонках Parquet є порожні значення!"
        )

    print(f"Статей: {len(df)}")
    print(f"Embeddings: {embeddings.shape}")

    return df, embeddings


def wait_until_deleted(pc, index_name):
    """Очікує фактичного видалення індексу."""

    for _ in range(60):

        if index_name not in get_index_names(pc):
            print(f"Індекс {index_name} успішно видалено.")
            return

        time.sleep(2)

    raise TimeoutError(
        f"Індекс {index_name} не видалився вчасно."
    )


def delete_old_index(pc):
    """Видаляє старий індекс тільки після підтвердження."""

    existing = get_index_names(pc)

    if OLD_INDEX_NAME not in existing:
        print(f"Старий індекс {OLD_INDEX_NAME} не знайдено.")
        return

    print("\nУВАГА! Буде видалено індекс:")
    print(OLD_INDEX_NAME)
    print("У ньому зараз можуть зберігатися 10 000 векторів.")

    confirmation = input(
        f"\nДля підтвердження введіть:\n"
        f"DELETE {OLD_INDEX_NAME}\n> "
    )

    if confirmation != f"DELETE {OLD_INDEX_NAME}":
        raise RuntimeError("Міграцію скасовано користувачем.")

    pc.delete_index(OLD_INDEX_NAME)

    print("Надіслано запит на видалення старого індексу.")

    wait_until_deleted(pc, OLD_INDEX_NAME)


def validate_existing_index(pc):
    """Перевіряє параметри вже створеного індексу."""

    description = pc.describe_index(NEW_INDEX_NAME)

    if description.dimension != DIMENSION:
        raise ValueError(
            f"Неправильна розмірність індексу: "
            f"{description.dimension}"
        )

    if description.metric != METRIC:
        raise ValueError(
            f"Неправильна метрика індексу: {description.metric}"
        )

    print(f"Знайдено індекс {NEW_INDEX_NAME}.")
    print("Розмірність та метрика відповідають вимогам.")

    return description


def create_or_connect_index(pc):
    """Підключається до наявного або створює новий індекс."""

    existing = get_index_names(pc)

    if NEW_INDEX_NAME in existing:

        validate_existing_index(pc)

    else:

        if OLD_INDEX_NAME in existing:
            print(
                "\nПотрібно звільнити місце для нового індексу."
            )

            delete_old_index(pc)

        print(f"\nСтворення індексу {NEW_INDEX_NAME}...")

        pc.create_index(
            name=NEW_INDEX_NAME,
            dimension=DIMENSION,
            metric=METRIC,
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

        print("Надіслано запит на створення індексу.")

    # Очікуємо готовності індексу
    for _ in range(120):

        description = pc.describe_index(NEW_INDEX_NAME)

        if description.status["ready"]:
            print("Індекс готовий до роботи!")
            return pc.Index(NEW_INDEX_NAME)

        time.sleep(2)

    raise TimeoutError(
        "Новий індекс не став готовим вчасно."
    )


def upload_vectors(index, df, embeddings):
    """Завантажує вектори з новими ID та метаданими."""

    for start in tqdm(
        range(0, len(df), BATCH_SIZE),
        desc="Завантаження векторів"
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

    print("\nЗавантаження завершено!")


def verify_migration(index, expected_count):
    """Перевіряє кількість завантажених векторів."""

    print("\nПеревірка індексу...")

    actual_count = 0

    for attempt in range(30):

        stats = index.describe_index_stats()

        namespace_stats = (
            stats.namespaces.get(NAMESPACE)
            if stats.namespaces
            else None
        )

        actual_count = (
            namespace_stats.vector_count
            if namespace_stats
            else 0
        )

        print(
            f"Перевірка {attempt + 1}/30: "
            f"{actual_count}/{expected_count}"
        )

        if actual_count == expected_count:

            print("\nМІГРАЦІЯ УСПІШНА!")
            print(f"Індекс: {NEW_INDEX_NAME}")
            print(f"Namespace: {NAMESPACE}")
            print(f"Векторів: {actual_count}")

            return

        time.sleep(5)

    raise RuntimeError(
        f"Не вдалося підтвердити завантаження всіх векторів. "
        f"Очікувалося {expected_count}, отримано {actual_count}."
    )


if __name__ == "__main__":

    print("=== PINECONE MIGRATION ===")

    # 1. Завантажуємо локальні дані
    df, embeddings = load_local_data()

    # 2. Підключаємося до Pinecone
    pc = connect_pinecone()

    # 3. Створюємо або знаходимо новий індекс
    index = create_or_connect_index(pc)

    # 4. Завантажуємо вектори
    upload_vectors(index, df, embeddings)

    # 5. Перевіряємо результат
    verify_migration(index, len(df))
