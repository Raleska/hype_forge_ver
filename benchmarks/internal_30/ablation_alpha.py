import sys
import os
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
os.environ["OTEL_SDK_DISABLED"] = "true"

import time
import csv
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import SearchRequest, SparseVector, NamedSparseVector, NamedVector
from src.tools.qdrant_tools import _get_embedding, _sparse_vector
from src.config import QDRANT_URL, COLLECTION_NAME, TOP_K

TEST_QUERIES = [
    ("simple",  "Что такое BERT и как он работает?"),
    ("simple",  "Как работает механизм attention в трансформерах?"),
    ("medium",  "Как применение RAG влияет на достоверность ответов языковых моделей?"),
    ("medium",  "Как ролевая специализация агентов влияет на качество коллективных решений?"),
    ("complex", "Как кросс-доменные запросы влияют на надёжность верификации гипотез в системах с ограниченным корпусом?"),
]

ALPHA_VALUES = [0.0, 0.3, 0.5, 0.7, 1.0]


def search_with_alpha(query: str, alpha: float):
    qdrant = QdrantClient(url=QDRANT_URL)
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
    scores = {}
    for rank, r in enumerate(dense_results):
        cid = r.payload["chunk_id"]
        scores[cid] = scores.get(cid, 0) + alpha * (1 / (rank + 1))
    for rank, r in enumerate(sparse_results):
        cid = r.payload["chunk_id"]
        scores[cid] = scores.get(cid, 0) + (1 - alpha) * (1 / (rank + 1))

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:TOP_K]
    return ranked  # list of (chunk_id, score)


def evaluate_alpha():
    Path("./results/ablation").mkdir(parents=True, exist_ok=True)
    rows = []

    for alpha in ALPHA_VALUES:
        print(f"\nalpha = {alpha}")
        for level, query in TEST_QUERIES:
            t0 = time.time()
            try:
                ranked = search_with_alpha(query, alpha)
                duration = round(time.time() - t0, 3)
                scores = [s for _, s in ranked]
                n = len(scores)
                avg = round(sum(scores) / n, 5) if n else 0
                top3 = round(sum(scores[:3]) / 3, 5) if n >= 3 else avg
                mx = round(max(scores), 5) if scores else 0
                rows.append({
                    "alpha": alpha, "level": level,
                    "query": query[:60],
                    "n_chunks": n,
                    "avg_rrf_score": avg,
                    "top3_rrf_score": top3,
                    "max_rrf_score": mx,
                    "duration_s": duration,
                })
                print(f"  [{level}] n={n}  avg={avg:.5f}  top3={top3:.5f}  ({duration:.2f}s)")
            except Exception as e:
                print(f"  [{level}] ОШИБКА: {e}")
                rows.append({"alpha": alpha, "level": level, "query": query[:60],
                             "n_chunks": 0, "avg_rrf_score": 0, "top3_rrf_score": 0,
                             "max_rrf_score": 0, "duration_s": 0})

    with open("./results/ablation/alpha_ablation.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'='*55}")
    print("ИТОГИ ABLATION ПО ALPHA (RRF score)")
    print('='*55)
    print(f"{'alpha':>6}  {'avg_rrf (все)':>14}  {'top3_rrf':>10}  {'n_ok':>5}")
    print('-'*42)
    for alpha in ALPHA_VALUES:
        ar = [r for r in rows if r["alpha"] == alpha and r["n_chunks"] > 0]
        if ar:
            avg_r = sum(r["avg_rrf_score"] for r in ar) / len(ar)
            top3_r = sum(r["top3_rrf_score"] for r in ar) / len(ar)
            print(f"{alpha:>6.1f}  {avg_r:>14.5f}  {top3_r:>10.5f}  {len(ar):>5}")

    print(f"\nСохранено: results/ablation/alpha_ablation.csv")
    return rows


if __name__ == "__main__":
    evaluate_alpha()
