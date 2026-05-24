import sys
import os
import uuid
from pathlib import Path
from typing import List, Dict

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    SparseVectorParams, SparseIndexParams
)
from openai import OpenAI
import fitz  # PyMuPDF

from src.config import (
    QDRANT_URL, COLLECTION_NAME,
    CHUNK_SIZE, CHUNK_OVERLAP,
    EMBEDDING_MODEL, EMBEDDING_DIM,
    OPENAI_API_KEY, OPENAI_BASE_URL
)

openai_client = OpenAI(
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL
)
qdrant_client = QdrantClient(url=QDRANT_URL)


def create_collection():
    existing = [c.name for c in qdrant_client.get_collections().collections]
    if COLLECTION_NAME in existing:
        print(f"Коллекция {COLLECTION_NAME} уже существует")
        return

    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        sparse_vectors_config={
            "text": SparseVectorParams(index=SparseIndexParams(on_disk=False))
        },
        hnsw_config={"m": 16, "ef_construct": 200}
    )
    print(f"Коллекция {COLLECTION_NAME} создана")


def extract_text_from_pdf(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    return "".join(page.get_text() for page in doc)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> List[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunks.append(" ".join(words[i:i + chunk_size]))
        i += chunk_size - overlap
    return chunks


def get_embedding(text: str) -> List[float]:
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text[:8000]
    )
    return response.data[0].embedding


def get_sparse_vector(text: str) -> Dict:
    from collections import Counter, defaultdict
    import math
    words = text.lower().split()
    tf = Counter(words)
    # Агрегируем значения по индексу чтобы избежать дублей
    index_values: dict = defaultdict(float)
    for w, v in tf.items():
        idx = hash(w) % 30000
        index_values[idx] += math.log(1 + v)
    indices = list(index_values.keys())
    values = list(index_values.values())
    return {"indices": indices, "values": values}


def ingest_documents(data_dir: str = "./data/raw/"):
    create_collection()

    pdf_files = list(Path(data_dir).glob("*.pdf"))
    print(f"Найдено {len(pdf_files)} PDF файлов")

    points = []
    for pdf_path in pdf_files:
        print(f"Обрабатываю: {pdf_path.name}")
        text = extract_text_from_pdf(str(pdf_path))
        chunks = chunk_text(text)

        for i, chunk in enumerate(chunks):
            if len(chunk.strip()) < 50:
                continue

            embedding = get_embedding(chunk)
            sparse = get_sparse_vector(chunk)

            point = PointStruct(
                id=str(uuid.uuid4()),
                vector={
                    "": embedding,
                    "text": sparse
                },
                payload={
                    "chunk_id": f"{pdf_path.stem}_c{i}",
                    "content": chunk,
                    "source": pdf_path.name,
                    "page": i,
                    "char_count": len(chunk)
                }
            )
            points.append(point)

            if len(points) >= 100:
                qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)
                print(f"  Загружено {len(points)} фрагментов")
                points = []

    if points:
        qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)

    total = qdrant_client.count(COLLECTION_NAME).count
    print(f"\nГотово! Всего в коллекции: {total} фрагментов")


if __name__ == "__main__":
    ingest_documents()
