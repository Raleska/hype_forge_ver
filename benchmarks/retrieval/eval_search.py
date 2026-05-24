"""
Оценка Recall@5 для семантического и гибридного поиска.
Требует файл relevance_labels.json (ручная разметка).

Формат relevance_labels.json:
{
  "запрос 1": ["chunk_id_1", "chunk_id_3"],
  "запрос 2": ["chunk_id_5"],
  ...
}
"""
import json
from src.tools.qdrant_tools import semantic_search, hybrid_search


def recall_at_k(retrieved: list, relevant: list, k: int = 5) -> float:
    top_k = [r["chunk_id"] for r in retrieved[:k]]
    hits = sum(1 for cid in top_k if cid in relevant)
    return hits / len(relevant) if relevant else 0.0


def precision_at_k(retrieved: list, relevant: list, k: int = 5) -> float:
    top_k = [r["chunk_id"] for r in retrieved[:k]]
    hits = sum(1 for cid in top_k if cid in relevant)
    return hits / k if k > 0 else 0.0


def mrr(retrieved: list, relevant: list) -> float:
    for rank, r in enumerate(retrieved, start=1):
        if r["chunk_id"] in relevant:
            return 1.0 / rank
    return 0.0


def evaluate_search(labels_path: str = "relevance_labels.json"):
    with open(labels_path, encoding="utf-8") as f:
        labels = json.load(f)

    sem_recalls, hyb_recalls = [], []
    sem_precisions, hyb_precisions = [], []
    sem_mrrs, hyb_mrrs = [], []

    for query, relevant_ids in labels.items():
        sem_results = semantic_search(query)
        hyb_results = hybrid_search(query)

        sem_r = recall_at_k(sem_results, relevant_ids)
        hyb_r = recall_at_k(hyb_results, relevant_ids)
        sem_p = precision_at_k(sem_results, relevant_ids)
        hyb_p = precision_at_k(hyb_results, relevant_ids)
        sem_m = mrr(sem_results, relevant_ids)
        hyb_m = mrr(hyb_results, relevant_ids)

        sem_recalls.append(sem_r)
        hyb_recalls.append(hyb_r)
        sem_precisions.append(sem_p)
        hyb_precisions.append(hyb_p)
        sem_mrrs.append(sem_m)
        hyb_mrrs.append(hyb_m)

        print(
            f"Query: {query[:50]:50s} | "
            f"Sem R@5: {sem_r:.2f} P@5: {sem_p:.2f} MRR: {sem_m:.2f} | "
            f"Hyb R@5: {hyb_r:.2f} P@5: {hyb_p:.2f} MRR: {hyb_m:.2f}"
        )

    n = len(labels)
    print(f"\n{'='*60}")
    print(f"Средний Recall@5    — Сем: {sum(sem_recalls)/n:.3f}  Гиб: {sum(hyb_recalls)/n:.3f}")
    print(f"Средний Precision@5 — Сем: {sum(sem_precisions)/n:.3f}  Гиб: {sum(hyb_precisions)/n:.3f}")
    print(f"Средний MRR         — Сем: {sum(sem_mrrs)/n:.3f}  Гиб: {sum(hyb_mrrs)/n:.3f}")


if __name__ == "__main__":
    evaluate_search()
