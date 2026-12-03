# arXiv Semantic Search with Pinecone

A vector database project for semantic search, metadata filtering, document chunking, and hybrid information retrieval using the arXiv dataset, SPECTER2 embeddings, Pinecone, and BM25.

## Project Overview

This project implements a semantic search system for scientific publications from arXiv.

The system combines:
- **Pinecone** — vector database for storing and searching embeddings.
- **SPECTER2** (`allenai/specter2_base`) — scientific document embedding model.
- **BM25** — keyword-based information retrieval.
- **Reciprocal Rank Fusion (RRF)** — combining keyword and semantic search results.

The dataset contains 10,000 scientific publications.

## Technologies

- Python 3.13
- Pinecone
- Sentence Transformers
- SPECTER2
- NumPy
- Pandas
- PyArrow
- rank-bm25
- python-dotenv
- tqdm

## Project Structure

```text
nosql_2/
│
├── scripts/
│   ├── 01_prepare_data.py
│   ├── 02_embed.py
│   ├── 03_load_to_pinecone.py
│   ├── 04_search.py
│   ├── 05_chunking.py
│   ├── 06_hybrid_search.py
│   └── 07_migrate_pinecone.py
│
├── data/
│   └── arxiv_subset.parquet
│
├── embeddings/
│   └── embeddings.npy
│
├── backup/
│   ├── arxiv_subset.parquet
│   └── embeddings.npy
│
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

Large local data files, embeddings, backups, virtual environments, and credentials are excluded from Git.

## Part 1. Dataset Preparation and Embeddings

The project uses a subset of the arXiv scientific publications dataset.

Dataset preparation:
- Select 10,000 valid records.
- Extract publication ID, title, abstract, authors, categories, and year.
- Save the processed dataset in Parquet format.

The resulting dataset contains:

| Property | Value |
|---|---:|
| Records | 10,000 |
| First arXiv ID | 0704.0001 |
| Last arXiv ID | 0706.1313 |
| Storage format | Parquet |

### Embedding Model

The project uses `allenai/specter2_base`.

SPECTER2 was selected because it is designed for scientific and academic document representations. It captures relationships between scientific publications and is suitable for semantic search over research papers.

Input text:

`title + [SEP] + abstract`

Embedding properties:

| Property | Value |
|---|---:|
| Model | SPECTER2 |
| Embedding dimension | 768 |
| Number of embeddings | 10,000 |
| Normalization | L2 normalized |

Embeddings are stored locally in `embeddings/embeddings.npy`.

### Similarity Metric

The Pinecone index uses cosine similarity.

Because embeddings are L2-normalized, cosine similarity and dot product produce equivalent rankings:

`cosine_similarity(A, B) = dot(A, B)`

Euclidean distance can also be used for comparison, but it measures distance rather than angular similarity.

## Part 2. Pinecone Vector Database

The project uses Pinecone Serverless.

Index configuration:

| Parameter | Value |
|---|---|
| Index name | `arxiv-papers` |
| Dimension | 768 |
| Metric | cosine |
| Namespace | `papers` |
| Vector count | 10,000 |
| Batch size | 200 |

### Vector IDs

Each vector has an ID in the following format:

`paper_<number>`

Example:

`paper_0`

### Metadata

Each vector stores:

- `arxiv_id`
- `title`
- `abstract` (maximum 500 characters)
- `authors` (maximum 200 characters)
- `year`
- `category`

The migration script `07_migrate_pinecone.py` transfers the existing local embeddings to the new index.

Migration verification confirmed:

- 10,000 vectors uploaded.
- 10,000 vectors reported by Pinecone.
- Correct index dimension and similarity metric.

## Part 3. Semantic Search and Metadata Filtering

Script: `04_search.py`

The semantic search implementation:
1. Loads the SPECTER2 model.
2. Converts the user's query into an embedding.
3. Searches the Pinecone index.
4. Returns the most relevant publications.

Metadata filtering supports:
- Publication year.
- arXiv category.
- Combined filtering conditions.

The script includes tests for:
- Reinforcement learning publications from recent years.
- Publications in category `cs.LG`.
- Publications older than 2015.

**Dataset limitation:** The selected first 10,000 records predominantly cover 2007. Consequently, the recent-publication filter for 2021 onward returned no results. This reflects the temporal coverage of the selected dataset rather than a failure of the filtering mechanism.

## Part 4. Document Chunking

Script: `05_chunking.py`

The project processes the 30 longest abstracts and compares two chunking approaches.

### Fixed-size Chunking

Configuration:
- Maximum chunk size: 100 words.
- Overlap: 20 words.

This approach divides text into fixed-size segments while retaining overlapping context between consecutive chunks.

### Semantic Chunking

The semantic approach splits abstracts into sentences and combines them into chunks without exceeding the configured word limit where possible.

This preserves sentence boundaries and improves textual coherence.

### Pinecone Storage

Due to the Pinecone Starter plan limit of one index, both chunking approaches are stored in separate namespaces within `arxiv-papers`.

| Chunking method | Namespace |
|---|---|
| Fixed-size | `chunks-fixed` |
| Semantic | `chunks-semantic` |

Chunk metadata includes:
- `arxiv_id`
- `title`
- `text`
- `chunk_number`
- `year`
- `category`

Both chunking methods were uploaded and tested with semantic search.

## Part 5. Hybrid Search

Script: `06_hybrid_search.py`

The project implements hybrid retrieval by combining keyword search and semantic search.

### BM25

BM25 provides keyword-based ranking using the text of the scientific publications.

### Vector Search

Vector search uses SPECTER2 embeddings and Pinecone cosine similarity.

### Reciprocal Rank Fusion

The two result lists are combined using Reciprocal Rank Fusion (RRF).

RRF combines rankings rather than raw scores, allowing results from different retrieval methods to be merged.

The script displays:
- BM25 top results.
- Vector Search top results.
- Hybrid Search top results.

Test queries:

1. `BERT fine-tuning`
2. `Yann LeCun convolutional networks`
3. `making computers understand human emotions from text`

The implementation allows comparison of keyword relevance, semantic relevance, and combined ranking.

## Part 6. Technical Decisions and Limitations

### Pinecone vs Qdrant vs Chroma

Pinecone was selected because it provides managed vector storage, serverless infrastructure, metadata filtering, and a convenient API.

Qdrant is a strong alternative with flexible filtering and self-hosting options. Chroma is convenient for local development and prototyping.

### Pinecone Starter Limitation

The Pinecone Starter plan used during development allows only one index.

The assignment's separate-index requirement for the two chunking methods was therefore implemented using separate namespaces:

- `papers`
- `chunks-fixed`
- `chunks-semantic`

This preserves logical separation of the three datasets, although it is not identical to creating three independent Pinecone indexes.

### Scaling to 10 Million Publications

A larger deployment would require:
- Incremental dataset ingestion.
- Batch embedding generation.
- Distributed or parallel processing.
- Monitoring storage and query limits.
- Index capacity planning.
- Metadata optimization.
- Potential partitioning by scientific category or publication period.

## Installation

Clone the repository:

```bash
git clone https://github.com/Kalyunya/spotify-mongodb.git
```

Navigate to the project directory and create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
PINECONE_API_KEY=your_pinecone_api_key
```

Do not commit API keys or other credentials.

## Execution Order

Run the scripts in the following order when preparing a fresh dataset:

```bash
python scripts/01_prepare_data.py
python scripts/02_embed.py
python scripts/03_load_to_pinecone.py
python scripts/04_search.py
python scripts/05_chunking.py
python scripts/06_hybrid_search.py
```

`07_migrate_pinecone.py` is an additional migration utility used to transfer existing embeddings into the final index. It deletes the old Pinecone index after explicit confirmation. Do not run it again on the completed project without a specific migration need.

**Important:** The existing Parquet dataset and embeddings are already prepared and aligned. Do not rerun scripts 01 and 02 over the completed dataset unless you intend to regenerate and replace both artifacts.

## Conclusion

This project demonstrates a scientific semantic search pipeline using vector embeddings and a managed vector database.

It includes:
- Dataset preparation.
- Scientific document embeddings.
- Vector database ingestion.
- Semantic search and metadata filtering.
- Fixed-size and semantic chunking.
- BM25 keyword retrieval.
- Hybrid search using Reciprocal Rank Fusion.

The final Pinecone index contains 10,000 paper embeddings, with separate namespaces for original papers and chunking experiments.
