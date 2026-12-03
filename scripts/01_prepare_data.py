
import json
import zipfile
import pandas as pd

from pathlib import Path
from datetime import datetime
from tqdm import tqdm


# Шлях до проєкту
BASE_DIR = Path(__file__).resolve().parent.parent

# Шлях до датасету
ZIP_PATH = BASE_DIR / "arxiv.zip"

# Шлях для збереження результату
OUTPUT_PATH = BASE_DIR / "data" / "arxiv_subset.parquet"

# Кількість статей для роботи
MAX_RECORDS = 10_000


def extract_year(versions):
    """Отримує рік першої версії статті."""

    if not versions:
        return None

    try:
        created = versions[0].get("created")

        if not created:
            return None

        date = datetime.strptime(
            created,
            "%a, %d %b %Y %H:%M:%S %Z"
        )

        return date.year

    except (ValueError, TypeError, AttributeError):
        return None


def format_authors(paper):
    """Форматує список авторів у читабельний рядок."""

    parsed = paper.get("authors_parsed", [])

    if parsed:
        authors = []

        for entry in parsed[:10]:
            if len(entry) < 2:
                continue

            last = str(entry[0]).strip()
            first = str(entry[1]).strip()

            author = f"{last} {first}".strip()

            if author:
                authors.append(author)

        if authors:
            return ", ".join(authors)

    return str(paper.get("authors", "")).replace("\n", " ").strip()


def prepare_data():
    """Читає ZIP-архів та формує DataFrame із валідними статтями."""

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Архів датасету не знайдено: {ZIP_PATH}"
        )

    papers = []

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:

        filenames = archive.namelist()

        if not filenames:
            raise ValueError("ZIP-архів порожній!")

        filename = filenames[0]

        with archive.open(filename) as file:

            for line in tqdm(file, desc="Обробка статей"):

                if len(papers) >= MAX_RECORDS:
                    break

                try:
                    paper = json.loads(line)

                    paper_id = str(paper.get("id", "")).strip()

                    title = str(
                        paper.get("title", "")
                    ).replace("\n", " ").strip()

                    abstract = str(
                        paper.get("abstract", "")
                    ).replace("\n", " ").strip()

                    categories = str(
                        paper.get("categories", "")
                    ).strip()

                    year = extract_year(
                        paper.get("versions", [])
                    )

                    # Перевірка обов'язкових полів
                    if not paper_id or not title or not abstract:
                        continue

                    if year is None:
                        continue

                    if not categories:
                        continue

                    papers.append({
                        "id": paper_id,
                        "title": title,
                        "abstract": abstract,
                        "authors": format_authors(paper),
                        "categories": categories,
                        "year": int(year)
                    })

                except (
                    json.JSONDecodeError,
                    KeyError,
                    TypeError,
                    ValueError
                ):
                    continue

    df = pd.DataFrame(
        papers,
        columns=[
            "id",
            "title",
            "abstract",
            "authors",
            "categories",
            "year"
        ]
    )

    return df


if __name__ == "__main__":

    df = prepare_data()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_parquet(
        OUTPUT_PATH,
        index=False
    )

    print(f"\nЗбережено статей: {len(df)}")
    print(f"Файл: {OUTPUT_PATH}")

    print("\nСтруктура даних:")
    print(df.info())

    print("\nПерші 5 статей:")
    print(df[["id", "title", "year", "categories"]].head())

    print("\nПеревірка пропущених значень:")
    print(df.isnull().sum())
