
import numpy as np
import pandas as pd

from pathlib import Path
from sentence_transformers import SentenceTransformer


# Шлях до проєкту
BASE_DIR = Path(__file__).resolve().parent.parent

# Вхідні дані
DATA_PATH = BASE_DIR / "data" / "arxiv_subset.parquet"

# Директорія для embeddings
EMBEDDINGS_DIR = BASE_DIR / "embeddings"
EMBEDDINGS_PATH = EMBEDDINGS_DIR / "embeddings.npy"

# Модель для наукових текстів
MODEL_NAME = "allenai/specter2_base"

# Розмір пакета обробки
BATCH_SIZE = 32

# Очікувана розмірність векторів
VECTOR_DIM = 768


def prepare_text(df):
    """Об'єднує назву та анотацію наукової статті."""

    required_columns = {"title", "abstract"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"У DataFrame відсутні колонки: "
            f"{required_columns - set(df.columns)}"
        )

    texts = []

    for _, row in df.iterrows():
        title = str(row["title"]).strip()
        abstract = str(row["abstract"]).strip()

        text = title + " [SEP] " + abstract
        texts.append(text)

    return texts


def generate_embeddings(texts):
    """Створює нормалізовані векторні представлення текстів."""

    if not texts:
        raise ValueError("Список текстів порожній!")

    model = SentenceTransformer(MODEL_NAME)

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    if embeddings.shape[1] != VECTOR_DIM:
        raise ValueError(
            f"Неправильна розмірність embeddings: "
            f"{embeddings.shape[1]}, очікується {VECTOR_DIM}"
        )

    return embeddings


def validate_embeddings(embeddings, expected_count):
    """Перевіряє кількість, розмірність та нормалізацію векторів."""

    if embeddings.shape != (expected_count, VECTOR_DIM):
        raise ValueError(
            f"Неправильна форма масиву: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings містять NaN або нескінченні значення!")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("Вектори не є нормалізованими!")

    print("Перевірка embeddings успішна.")
    print(f"Кількість векторів: {len(embeddings)}")
    print(f"Розмірність: {embeddings.shape[1]}")


if __name__ == "__main__":

    # Перевіряємо наявність вхідного файлу
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Файл з даними не знайдено: {DATA_PATH}"
        )

    # Захист від випадкового перезапису
    if EMBEDDINGS_PATH.exists():
        raise FileExistsError(
            f"Embeddings вже існують: {EMBEDDINGS_PATH}\n"
            "Для повторної генерації видали або перейменуй файл вручну."
        )

    # Читаємо підготовлені статті
    df = pd.read_parquet(DATA_PATH)

    print(f"Завантажено статей: {len(df)}")

    if df.empty:
        raise ValueError("Датасет порожній!")

    # Готуємо тексти
    texts = prepare_text(df)

    # Створюємо embeddings
    embeddings = generate_embeddings(texts)

    # Перевіряємо вектори
    validate_embeddings(embeddings, len(df))

    # Створюємо папку для збереження
    EMBEDDINGS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Зберігаємо вектори
    np.save(EMBEDDINGS_PATH, embeddings)

    print("\nОбробку завершено!")
    print("Форма масиву:", embeddings.shape)
    print("Файл збережено:", EMBEDDINGS_PATH)
