"""
B3: оценка hybrid retrieval на BEIR-датасетах.

Метрики (стандарт BEIR):
  - Recall@10, Recall@100
  - nDCG@10
  - MRR@10

Сравнение с опубликованными baseline'ами (BM25, DPR, Contriever, SPLADE).

Запуск:
  python benchmarks/beir/eval_retrieval.py --datasets nfcorpus scifact trec-covid
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import json
import csv
import math
import argparse
from collections import defaultdict

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from qdrant_client import QdrantClient
from qdrant_client.models import (
    SearchRequest, SparseVector, NamedSparseVector, NamedVector,
)
from src.tools.qdrant_tools import _get_embedding, _sparse_vector
from src.config import QDRANT_URL, HYBRID_ALPHA

DATA_ROOT = Path("./data/beir")
RESULTS_DIR = Path("./results/beir")


def load_queries(name: str):
    qpath = DATA_ROOT / name / "queries.jsonl"
    queries = {}
    with open(qpath, encoding='utf-8') as f:
        for line in f:
            q = json.loads(line)
            queries[q['_id']] = q.get('text', '')
    return queries


def load_qrels(name: str, split: str = "test"):
    qrels_path = DATA_ROOT / name / "qrels" / f"{split}.tsv"
    qrels = defaultdict(set)
    with open(qrels_path, encoding='utf-8') as f:
        next(f)
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 3:
                continue
            qid, did, rel = parts[0], parts[1], int(parts[2])
            if rel > 0:
                qrels[qid].add(did)
    return dict(qrels)


def hybrid_search_beir(qdrant: QdrantClient, collection: str,
                       query: str, top_k: int = 100, alpha: float = HYBRID_ALPHA):
    embedding = _get_embedding(query)
    sparse = _sparse_vector(query)

    results = qdrant.search_batch(
        collection_name=collection,
        requests=[
            SearchRequest(vector=NamedVector(name='', vector=embedding),
                          limit=top_k, with_payload=True),
            SearchRequest(
                vector=NamedSparseVector(
                    name='text',
                    vector=SparseVector(indices=sparse['indices'], values=sparse['values'])),
                limit=top_k, with_payload=True),
        ]
    )
    dense_r, sparse_r = results[0], results[1]
    scores = {}
    for rank, r in enumerate(dense_r):
        did = r.payload['doc_id']
        scores[did] = scores.get(did, 0) + alpha * (1 / (rank + 1))
    for rank, r in enumerate(sparse_r):
        did = r.payload['doc_id']
        scores[did] = scores.get(did, 0) + (1 - alpha) * (1 / (rank + 1))
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [did for did, _ in ranked]


def recall_at_k(retrieved, gold, k):
    if not gold:
        return None
    top_k = set(retrieved[:k])
    return len(top_k & gold) / len(gold)


def ndcg_at_k(retrieved, gold, k):
    if not gold:
        return None
    dcg = 0.0
    for i, did in enumerate(retrieved[:k]):
        if did in gold:
            dcg += 1.0 / math.log2(i + 2)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / idcg if idcg > 0 else 0


def mrr_at_k(retrieved, gold, k):
    if not gold:
        return None
    for i, did in enumerate(retrieved[:k]):
        if did in gold:
            return 1.0 / (i + 1)
    return 0.0


def evaluate_dataset(name: str, max_queries: int = None):
    collection = f"beir_{name.replace('-', '_')}"
    qdrant = QdrantClient(url=QDRANT_URL)

    try:
        qdrant.get_collection(collection)
    except Exception as e:
        print(f"[{name}] collection not found: {e}")
        return None

    queries = load_queries(name)
    qrels = load_qrels(name)

    valid_qids = [qid for qid in queries if qid in qrels]
    if max_queries:
        valid_qids = valid_qids[:max_queries]

    print(f"[{name}] collection={collection}, queries with qrels: {len(valid_qids)}")

    metrics = {
        'recall@1':   [], 'recall@10':  [], 'recall@100': [],
        'ndcg@10':    [], 'mrr@10':     [],
    }

    for i, qid in enumerate(valid_qids):
        q_text = queries[qid]
        gold = qrels[qid]

        try:
            retrieved = hybrid_search_beir(qdrant, collection, q_text, top_k=100)
        except Exception as e:
            print(f"  q{i+1}/{len(valid_qids)}: search err {e}")
            continue

        for k_name, k in [('recall@1', 1), ('recall@10', 10), ('recall@100', 100)]:
            v = recall_at_k(retrieved, gold, k)
            if v is not None:
                metrics[k_name].append(v)

        v = ndcg_at_k(retrieved, gold, 10)
        if v is not None:
            metrics['ndcg@10'].append(v)

        v = mrr_at_k(retrieved, gold, 10)
        if v is not None:
            metrics['mrr@10'].append(v)

        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(valid_qids)} queries...")

    avg_metrics = {k: round(sum(v) / len(v), 4) if v else 0.0 for k, v in metrics.items()}
    avg_metrics['n_queries'] = len(valid_qids)

    return avg_metrics


PUBLISHED_BASELINES = {
    'nfcorpus':  {'BM25': 0.32, 'DPR': 0.20, 'Contriever': 0.32, 'SPLADE': 0.34},
    'scifact':   {'BM25': 0.69, 'DPR': 0.87, 'Contriever': 0.96, 'SPLADE': 0.70},
    'trec-covid':{'BM25': 0.50, 'DPR': 0.34, 'Contriever': 0.59, 'SPLADE': 0.71},
}


def write_report(all_results: dict, csv_path: Path, md_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'n_queries', 'recall@1', 'recall@10', 'recall@100',
                    'ndcg@10', 'mrr@10'])
        for name, m in all_results.items():
            if m is None:
                continue
            w.writerow([name, m['n_queries'], m['recall@1'], m['recall@10'],
                        m['recall@100'], m['ndcg@10'], m['mrr@10']])

    md = ['# BEIR Retrieval Evaluation — HypoForge v3 hybrid (RRF, alpha=0.7)',
          '', '## Результаты', '',
          '| Dataset | n_queries | R@1 | R@10 | R@100 | nDCG@10 | MRR@10 |',
          '|---------|-----------|-----|------|-------|---------|--------|']
    for name, m in all_results.items():
        if m is None:
            continue
        md.append(
            f"| {name} | {m['n_queries']} | {m['recall@1']:.3f} | "
            f"{m['recall@10']:.3f} | {m['recall@100']:.3f} | "
            f"{m['ndcg@10']:.3f} | {m['mrr@10']:.3f} |"
        )

    md += ['', '## Сравнение R@10 с опубликованными baseline (BEIR paper)', '']
    md.append('| Dataset | BM25 | DPR | Contriever | SPLADE | **Наш hybrid** |')
    md.append('|---------|------|-----|------------|--------|----------------|')
    for name in all_results:
        if all_results[name] is None:
            continue
        b = PUBLISHED_BASELINES.get(name, {})
        ours = all_results[name]['recall@10']
        md.append(
            f"| {name} | {b.get('BM25', '—')} | {b.get('DPR', '—')} | "
            f"{b.get('Contriever', '—')} | {b.get('SPLADE', '—')} | **{ours:.3f}** |"
        )
    md_path.write_text('\n'.join(md), encoding='utf-8')
    print(f"\nSaved CSV: {csv_path}")
    print(f"Saved MD : {md_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+',
                        default=['nfcorpus', 'scifact', 'trec-covid'])
    parser.add_argument('--max-queries', type=int, default=None,
                        help='Limit queries per dataset (for fast iteration)')
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for name in args.datasets:
        print(f"\n=== {name} ===")
        all_results[name] = evaluate_dataset(name, max_queries=args.max_queries)
        if all_results[name]:
            print(f"[{name}] {all_results[name]}")

    write_report(
        all_results,
        csv_path=RESULTS_DIR / 'retrieval_results.csv',
        md_path=RESULTS_DIR / 'retrieval_report.md',
    )
