
import os
import re
import pandas as pd
import numpy as np

from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone


# Шлях до проєкту
BASE_DIR = Path(__file__).resolve().parent.parent

# Завантаження налаштувань
load_dotenv(BASE_DIR / ".env")

# Вхідні дані
DATA_PATH = BASE_DIR / "data" / "arxiv_subset.parquet"

# Pinecone
INDEX_NAME = "arxiv-papers"

# Окремі namespaces
FIXED_NAMESPACE = "chunks-fixed"
SEMANTIC_NAMESPACE = "chunks-semantic"

# Кількість статей для аналізу
NUM_PAPERS = 30

# Розмір фрагмента у словах
CHUNK_SIZE = 100

# Перекриття між фрагментами
CHUNK_OVERLAP = 20

# Модель
MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768

# Пакетне завантаження
BATCH_SIZE = 100


def fixed_size_chunking(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):
    """Розбиває текст на фрагменти фіксованої кількості слів."""

    if chunk_size <= 0:
        raise ValueError("chunk_size має бути більшим за 0")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Некоректне значення overlap")

    words = text.split()
    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        chunk_words = words[start:start + chunk_size]

        if chunk_words:
            chunks.append(" ".join(chunk_words))

        # Не створюємо зайвий короткий фрагмент,
        # якщо попередній уже охопив увесь текст.
        if start + chunk_size >= len(words):
            break

    return chunks


def sentence_aware_chunking(
    text,
    chunk_size=CHUNK_SIZE
):
    """Об'єднує речення у фрагменти до заданої кількості слів."""

    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    chunks = []
    current_chunk = []
    current_word_count = 0

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        sentence_word_count = len(sentence.split())

        if current_word_count + sentence_word_count <= chunk_size:

            current_chunk.append(sentence)
            current_word_count += sentence_word_count

        else:

            if current_chunk:
                chunks.append(" ".join(current_chunk))

            current_chunk = [sentence]
            current_word_count = sentence_word_count

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def get_longest_abstracts():
    """Отримує 30 найдовших наукових анотацій за кількістю слів."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Не знайдено файл: {DATA_PATH}"
        )

    df = pd.read_parquet(DATA_PATH)

    df["abstract_length"] = (
        df["abstract"].fillna("").str.split().str.len()
    )

    longest = (
        df.nlargest(NUM_PAPERS, "abstract_length")
        .copy()
        .reset_index(drop=True)
    )

    return longest


def compare_chunking(df):
    """Порівнює дві стратегії розбиття тексту."""

    fixed_counts = []
    semantic_counts = []

    for _, row in df.iterrows():

        abstract = row["abstract"]

        fixed_chunks = fixed_size_chunking(abstract)
        semantic_chunks = sentence_aware_chunking(abstract)

        fixed_counts.append(len(fixed_chunks))
        semantic_counts.append(len(semantic_chunks))

    print("\n=== ПОРІВНЯННЯ CHUNKING ===")

    print(f"Кількість статей: {len(df)}")

    print(
        f"Fixed-size: {sum(fixed_counts)} фрагментів, "
        f"у середньому "
        f"{np.mean(fixed_counts):.2f} на статтю"
    )

    print(
        f"Semantic: {sum(semantic_counts)} фрагментів, "
        f"у середньому "
        f"{np.mean(semantic_counts):.2f} на статтю"
    )


def test_chunking(df):
    """Демонструє результати обох стратегій."""

    row = df.iloc[0]
    text = row["abstract"]

    fixed_chunks = fixed_size_chunking(text)
    semantic_chunks = sentence_aware_chunking(text)

    print("\n=== ТЕСТ CHUNKING ===")

    print(f"Стаття: {row['title']}")
    print(f"Довжина анотації: {len(text.split())} слів")

    print(f"\nFixed-size: {len(fixed_chunks)} чанків")

    for i, chunk in enumerate(fixed_chunks, start=1):
        print(f"  Чанк {i}: {len(chunk.split())} слів")

    print(f"\nSemantic: {len(semantic_chunks)} чанків")

    for i, chunk in enumerate(semantic_chunks, start=1):
        print(f"  Чанк {i}: {len(chunk.split())} слів")


def connect_pinecone():
    """Підключається до єдиного індексу Pinecone."""

    api_key = os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise ValueError("PINECONE_API_KEY не знайдено!")

    pc = Pinecone(api_key=api_key)

    existing_indexes = [
        item.name for item in pc.list_indexes()
    ]

    if INDEX_NAME not in existing_indexes:
        raise ValueError(
            f"Індекс {INDEX_NAME} не знайдено. "
            "Спочатку виконайте міграцію основного індексу."
        )

    index = pc.Index(INDEX_NAME)

    print(f"Підключення до індексу {INDEX_NAME} успішне!")

    return index


def generate_chunk_embeddings(chunks, model):
    """Створює embeddings для всіх текстових чанків."""

    if not chunks:
        return np.empty((0, VECTOR_DIM))

    embeddings = model.encode(
        chunks,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    if embeddings.shape[1] != VECTOR_DIM:
        raise ValueError(
            f"Неправильна розмірність: {embeddings.shape}"
        )

    return embeddings


def upload_chunks(
    index,
    df,
    model,
    chunking_function,
    strategy_name,
    namespace
):
    """Розбиває статті, створює embeddings і завантажує їх у namespace."""

    vectors = []

    print(f"\nПідготовка чанків: {strategy_name}")

    for _, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc=f"Chunking {strategy_name}"
    ):

        chunks = chunking_function(row["abstract"])

        for chunk_number, chunk in enumerate(chunks):

            vectors.append({
                "id": (
                    f"{row['id']}_{strategy_name}_{chunk_number}"
                ),
                "text": chunk,
                "metadata": {
                    "arxiv_id": str(row["id"]),
                    "title": str(row["title"]),
                    "chunk_number": chunk_number,
                    "year": int(row["year"]),
                    "category": str(row["categories"])
                }
            })

    if not vectors:
        print("Немає чанків для завантаження!")
        return

    # Генеруємо embeddings одним пакетним викликом
    texts = [vector["text"] for vector in vectors]

    embeddings = generate_chunk_embeddings(texts, model)

    if len(embeddings) != len(vectors):
        raise ValueError(
            "Кількість embeddings не відповідає кількості чанків!"
        )

    # Формуємо вектори для Pinecone
    pinecone_vectors = []

    for vector, embedding in zip(vectors, embeddings):

        metadata = vector["metadata"]
        metadata["text"] = vector["text"]

        pinecone_vectors.append({
            "id": vector["id"],
            "values": embedding.tolist(),
            "metadata": metadata
        })

    # Завантажуємо пакетами
    for start in tqdm(
        range(0, len(pinecone_vectors), BATCH_SIZE),
        desc=f"Upload {strategy_name}"
    ):

        batch = pinecone_vectors[start:start + BATCH_SIZE]

        index.upsert(
            vectors=batch,
            namespace=namespace
        )

    print(f"\nЗавантажено чанків: {len(pinecone_vectors)}")
    print(f"Стратегія: {strategy_name}")
    print(f"Namespace: {namespace}")


def search_chunks(
    query,
    index,
    model,
    namespace,
    top_k=5
):
    """Шукає найбільш релевантні текстові чанки."""

    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    results = index.query(
        namespace=namespace,
        vector=query_embedding.tolist(),
        top_k=top_k,
        include_metadata=True
    )

    print("\n=== РЕЗУЛЬТАТИ ПОШУКУ ===")

    if not results.matches:
        print("Результатів не знайдено.")
        return

    for rank, match in enumerate(results.matches, start=1):

        metadata = match.metadata or {}

        print(
            f"\n{rank}. {metadata.get('title', 'Без назви')}"
        )

        print(f"   arXiv ID: {metadata.get('arxiv_id', 'N/A')}")
        print(f"   Чанк №: {metadata.get('chunk_number', 'N/A')}")
        print(f"   Рік: {metadata.get('year', 'N/A')}")
        print(f"   Score: {match.score:.4f}")

        text = metadata.get("text", "")

        print(f"   Текст: {text[:300]}...")


if __name__ == "__main__":

    # Отримуємо 30 найдовших статей
    df = get_longest_abstracts()

    print(f"Відібрано статей: {len(df)}")

    # Порівнюємо методи
    compare_chunking(df)
    test_chunking(df)

    # Завантажуємо модель
    print("\nЗавантаження моделі SPECTER2...")

    model = SentenceTransformer(MODEL_NAME)

    # Підключаємося до основного індексу
    index = connect_pinecone()

    # Завантажуємо Fixed-size chunks
    upload_chunks(
        index,
        df,
        model,
        fixed_size_chunking,
        "fixed",
        FIXED_NAMESPACE
    )

    # Завантажуємо Semantic chunks
    upload_chunks(
        index,
        df,
        model,
        sentence_aware_chunking,
        "semantic",
        SEMANTIC_NAMESPACE
    )

    # Тестові запити
    test_queries = [
        "gamma ray bursts and supernova explosions",
        "dark matter distribution in galaxies",
        "neutron stars and X-ray observations"
    ]

    for query in test_queries:

        print(f"\n\nЗАПИТ: {query}")

        print("\n--- FIXED-SIZE SEARCH ---")

        search_chunks(
            query,
            index,
            model,
            FIXED_NAMESPACE
        )

        print("\n--- SEMANTIC SEARCH ---")

        search_chunks(
            query,
            index,
            model,
            SEMANTIC_NAMESPACE
        )
