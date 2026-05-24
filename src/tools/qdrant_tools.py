from typing import List, Dict
from qdrant_client import QdrantClient
from qdrant_client.models import SearchRequest, SparseVector, NamedSparseVector, NamedVector
from openai import OpenAI
from crewai.tools import tool

from src.config import (
    QDRANT_URL, COLLECTION_NAME, TOP_K,
    HYBRID_ALPHA, EMBEDDING_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL
)

qdrant = QdrantClient(url=QDRANT_URL)
openai_client = OpenAI(
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL
)


def _get_embedding(text: str) -> List[float]:
    resp = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=text[:8000])
    return resp.data[0].embedding


def _sparse_vector(text: str) -> Dict:
    from collections import Counter, defaultdict
    import math
    words = text.lower().split()
    tf = Counter(words)
    index_values: dict = defaultdict(float)
    for w, v in tf.items():
        idx = hash(w) % 30000
        index_values[idx] += math.log(1 + v)
    return {"indices": list(index_values.keys()), "values": list(index_values.values())}


def _deduplicate(results: List[Dict]) -> List[Dict]:
    seen = set()
    unique = []
    for r in results:
        cid = r["chunk_id"]
        if cid not in seen:
            seen.add(cid)
            unique.append(r)
    return unique


@tool("semantic_search")
def semantic_search(query: str) -> List[Dict]:
    """
    Семантический поиск по корпусу документов.
    Возвращает топ-10 релевантных фрагментов по косинусному сходству эмбеддингов.
    Используй для первоначального поиска по смыслу запроса.
    """
    embedding = _get_embedding(query)
    results = qdrant.search(
        collection_name=COLLECTION_NAME,
        query_vector=embedding,
        limit=TOP_K,
        with_payload=True
    )
    return [
        {
            "chunk_id": r.payload["chunk_id"],
            "content": r.payload["content"],
            "source": r.payload["source"],
            "page": r.payload.get("page", 0),
            "relevance_score": round(r.score, 4)
        }
        for r in results
    ]


@tool("hybrid_search")
def hybrid_search(query: str, alpha: float = HYBRID_ALPHA) -> List[Dict]:
    """
    Гибридный поиск: объединяет векторный поиск (HNSW) и BM25.
    Параметр alpha задаёт долю векторного сигнала (0.7 по умолчанию).
    Используй для более точного поиска — особенно если semantic_search дал мало результатов.
    """
    embedding = _get_embedding(query)
    sparse = _sparse_vector(query)

    results = qdrant.search_batch(
        collection_name=COLLECTION_NAME,
        requests=[
            SearchRequest(
                vector=NamedVector(name="", vector=embedding),
                limit=TOP_K,
                with_payload=True
            ),
            SearchRequest(
                vector=NamedSparseVector(
                    name="text",
                    vector=SparseVector(**sparse)
                ),
                limit=TOP_K,
                with_payload=True
            )
        ]
    )

    dense_results, sparse_results = results[0], results[1]
    scores: Dict[str, float] = {}

    for rank, r in enumerate(dense_results):
        cid = r.payload["chunk_id"]
        scores[cid] = scores.get(cid, 0) + alpha * (1 / (rank + 1))

    for rank, r in enumerate(sparse_results):
        cid = r.payload["chunk_id"]
        scores[cid] = scores.get(cid, 0) + (1 - alpha) * (1 / (rank + 1))

    payloads = {}
    for r in dense_results + sparse_results:
        cid = r.payload["chunk_id"]
        if cid not in payloads:
            payloads[cid] = r.payload

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:TOP_K]

    return _deduplicate([
        {
            "chunk_id": cid,
            "content": payloads[cid]["content"],
            "source": payloads[cid]["source"],
            "page": payloads[cid].get("page", 0),
            "relevance_score": round(score, 4)
        }
        for cid, score in ranked
        if cid in payloads
    ])
