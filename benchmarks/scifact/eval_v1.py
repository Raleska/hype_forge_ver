import sys, os
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
os.environ["OTEL_SDK_DISABLED"] = "true"

import json, random, csv, time
from qdrant_client import QdrantClient
from qdrant_client.models import SearchRequest, SparseVector, NamedSparseVector, NamedVector
from src.tools.qdrant_tools import _get_embedding, _sparse_vector
from src.config import QDRANT_URL, TOP_K, HYBRID_ALPHA, LAMBDA_PENALTY, CONFIRMED_THRESHOLD, UNCERTAIN_THRESHOLD, LLM_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL

SCIFACT_CLAIMS = r'data/scifact/data/claims_train.jsonl'
COLLECTION     = 'scifact'
N_CLAIMS       = 100
RESULTS_DIR    = 'results/scifact'
RETRIEVAL_K    = 10   # проверяем recall@1,3,5,10

random.seed(42)


def load_labeled_claims():
    supports, contradicts = [], []
    with open(SCIFACT_CLAIMS, encoding='utf-8') as f:
        for line in f:
            c = json.loads(line)
            if not c.get('evidence'):
                continue
            for doc_id, ev_list in c['evidence'].items():
                for ev in ev_list:
                    label = ev['label']
                    if label == 'SUPPORT' and len(supports) < 60:
                        supports.append({'claim': c['claim'], 'label': 'SUPPORT',
                                         'doc_id': int(doc_id)})
                    elif label == 'CONTRADICT' and len(contradicts) < 60:
                        contradicts.append({'claim': c['claim'], 'label': 'CONTRADICT',
                                            'doc_id': int(doc_id)})
    random.shuffle(supports)
    random.shuffle(contradicts)
    n = N_CLAIMS // 2
    return supports[:n] + contradicts[:n]


def hybrid_search_scifact(query: str, top_k: int = RETRIEVAL_K):
    qdrant = QdrantClient(url=QDRANT_URL)
    embedding = _get_embedding(query)
    sparse    = _sparse_vector(query)

    results = qdrant.search_batch(
        collection_name=COLLECTION,
        requests=[
            SearchRequest(vector=NamedVector(name='', vector=embedding),
                          limit=top_k, with_payload=True),
            SearchRequest(vector=NamedSparseVector(
                              name='text',
                              vector=SparseVector(indices=sparse['indices'],
                                                  values=sparse['values'])),
                          limit=top_k, with_payload=True),
        ]
    )
    dense_r, sparse_r = results[0], results[1]
    scores = {}
    payloads = {}
    for rank, r in enumerate(dense_r):
        cid = str(r.payload['doc_id'])
        scores[cid]   = scores.get(cid, 0) + HYBRID_ALPHA * (1 / (rank + 1))
        payloads[cid] = r.payload
    for rank, r in enumerate(sparse_r):
        cid = str(r.payload['doc_id'])
        scores[cid]   = scores.get(cid, 0) + (1 - HYBRID_ALPHA) * (1 / (rank + 1))
        if cid not in payloads:
            payloads[cid] = r.payload

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        {'doc_id': int(cid), 'score': round(sc, 4),
         'title': payloads[cid].get('title', '')[:80]}
        for cid, sc in ranked if cid in payloads
    ]


def verify_claim(claim_text: str, gold_doc_id: int) -> dict:
    """
    Верифицирует утверждение через гибридный поиск.

    Метрика 1 (Retrieval): Recall@K — найден ли gold_doc_id в top-K
    Метрика 2 (Classification): на основе score gold-документа
    """
    results = hybrid_search_scifact(claim_text, top_k=RETRIEVAL_K)
    retrieved_ids = [r['doc_id'] for r in results]

    # ── Recall@K ──────────────────────────────────────────────────────────────
    recall_at = {}
    for k in [1, 3, 5, 10]:
        recall_at[f'recall_at_{k}'] = (gold_doc_id in retrieved_ids[:k])

    # ── Classification ─────────────────────────────────────────────────────────
    # Если gold doc найден → используем его rank score как confidence
    # Если не найден → confidence низкий (нет подтверждения в корпусе)
    if gold_doc_id in retrieved_ids:
        rank = retrieved_ids.index(gold_doc_id)
        gold_score = results[rank]['score']
        # Нормализуем: rank 0 → score_norm≈1, rank 9 → score_norm≈0.1
        # Используем RRF score напрямую, нормализованный через max_possible
        max_possible = HYBRID_ALPHA * 1.0 + (1 - HYBRID_ALPHA) * 1.0  # rank=0 для обоих
        confidence = min(gold_score / max_possible, 1.0)
    else:
        # Золотой документ не попал в топ-10 → нет подтверждения
        confidence = 0.0

    if confidence >= CONFIRMED_THRESHOLD:
        status = 'SUPPORT'
    elif confidence < UNCERTAIN_THRESHOLD:
        status = 'CONTRADICT'
    else:
        status = 'NEI'

    return {
        'claim': claim_text,
        'gold_doc_id': gold_doc_id,
        'gold_found': gold_doc_id in retrieved_ids,
        'gold_rank': retrieved_ids.index(gold_doc_id) if gold_doc_id in retrieved_ids else -1,
        'confidence_score': round(confidence, 4),
        'predicted': status,
        **recall_at,
    }


def evaluate():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    claims = load_labeled_claims()
    print(f'Evaluating {len(claims)} claims '
          f'({sum(1 for c in claims if c["label"]=="SUPPORT")} SUPPORT, '
          f'{sum(1 for c in claims if c["label"]=="CONTRADICT")} CONTRADICT)')

    results = []
    correct = 0
    recall_counts = {1: 0, 3: 0, 5: 0, 10: 0}

    for i, item in enumerate(claims):
        t0 = time.time()
        pred = verify_claim(item['claim'], item['doc_id'])
        dur  = round(time.time() - t0, 2)

        match = pred['predicted'] == item['label']
        if match:
            correct += 1
        for k in [1, 3, 5, 10]:
            if pred[f'recall_at_{k}']:
                recall_counts[k] += 1

        row = {**item, **pred,
               'correct': match, 'duration_s': dur,
               'running_accuracy': round(correct / (i + 1), 4)}
        results.append(row)

        found_mark = '✓' if pred['gold_found'] else '✗'
        print(f'[{i+1:3}/{len(claims)}] GT={item["label"]:<10} '
              f'Pred={pred["predicted"]:<10} '
              f'conf={pred["confidence_score"]:.3f}  '
              f'doc_found={found_mark}(rank={pred["gold_rank"]})  '
              f'{"✓" if match else "✗"}  acc={row["running_accuracy"]:.3f}')

    # ── Save CSV ───────────────────────────────────────────────────────────────
    csv_path = os.path.join(RESULTS_DIR, 'scifact_results.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    # ── Summary ────────────────────────────────────────────────────────────────
    n = len(results)
    accuracy   = correct / n
    sup_rows   = [r for r in results if r['label'] == 'SUPPORT']
    con_rows   = [r for r in results if r['label'] == 'CONTRADICT']
    sup_acc    = sum(1 for r in sup_rows if r['correct']) / len(sup_rows)
    con_acc    = sum(1 for r in con_rows if r['correct']) / len(con_rows)

    found_total = sum(1 for r in results if r['gold_found'])

    print(f'\n{"="*60}')
    print('ИТОГИ SciFact Evaluation')
    print('='*60)
    print(f'\n── RETRIEVAL (Recall@K) ──────────────────────────────')
    for k in [1, 3, 5, 10]:
        print(f'  Recall@{k:<2}: {recall_counts[k]/n:.3f}  ({recall_counts[k]}/{n})')
    print(f'  Gold doc found in top-10: {found_total}/{n} ({found_total/n:.1%})')

    print(f'\n── CLASSIFICATION (Accuracy) ─────────────────────────')
    print(f'  Overall:    {accuracy:.3f}  ({correct}/{n})')
    print(f'  SUPPORT:    {sup_acc:.3f}  ({sum(1 for r in sup_rows if r["correct"])}/{len(sup_rows)})')
    print(f'  CONTRADICT: {con_acc:.3f}  ({sum(1 for r in con_rows if r["correct"])}/{len(con_rows)})')

    print(f'\n── СРАВНЕНИЕ С ПУБЛИКАЦИЯМИ ──────────────────────────')
    print(f'  Majority class (naive):  0.630')
    print(f'  BioSentBERT (2020):      0.790')
    print(f'  MultiVerS SOTA (2022):   0.860')
    print(f'\n  Наш результат (zero-shot RAG): {accuracy:.3f}')
    print(f'  Наш Recall@5 (retrieval):      {recall_counts[5]/n:.3f}')

    print(f'\nСохранено: {csv_path}')
    return results


if __name__ == '__main__':
    evaluate()
