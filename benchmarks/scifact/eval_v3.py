"""
SciFact evaluation с LLM-инференсом (30 claims).
Retrieval: hybrid_search → top-3 chunks
Classification: LLM читает текст и определяет SUPPORT/CONTRADICT/NEI
"""
import sys, os
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
os.environ["OTEL_SDK_DISABLED"] = "true"

import json, random, csv, time
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import SearchRequest, SparseVector, NamedSparseVector, NamedVector
from src.tools.qdrant_tools import _get_embedding, _sparse_vector
from src.config import (QDRANT_URL, HYBRID_ALPHA, LLM_MODEL,
                    OPENAI_API_KEY, OPENAI_BASE_URL)

SCIFACT_CLAIMS = r'data/scifact/data/claims_train.jsonl'
COLLECTION     = 'scifact'
N_CLAIMS       = 30   # 15 SUPPORT + 15 CONTRADICT
RETRIEVAL_K    = 5
RESULTS_DIR    = 'results/scifact'

random.seed(42)

client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)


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
                    if label == 'SUPPORT' and len(supports) < 30:
                        supports.append({'claim': c['claim'], 'label': 'SUPPORT',
                                         'doc_id': int(doc_id)})
                    elif label == 'CONTRADICT' and len(contradicts) < 30:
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
    scores, payloads = {}, {}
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
         'abstract': payloads[cid].get('abstract', '')[:1000]}
        for cid, sc in ranked if cid in payloads
    ]


SYSTEM_PROMPT = """You are a rigorous scientific fact-checker. You must carefully check whether a claim is TRUE or FALSE based on retrieved abstracts.

CRITICAL DISTINCTION:
- SUPPORT: the abstract confirms the claim is TRUE (the claim and abstract say the SAME thing)
- CONTRADICT: the abstract shows the claim is FALSE (the abstract says the OPPOSITE of the claim)
- NEI: the abstract is off-topic and provides no relevant evidence

COMMON MISTAKE TO AVOID:
If the claim says "X has NO effect on Y" but the abstract shows "X DOES affect Y" → that is CONTRADICT, not SUPPORT.
If the claim says "X increases Y" but the abstract shows "X decreases Y" → CONTRADICT.
Topic overlap alone does NOT mean SUPPORT. You must check if the direction/conclusion MATCHES the claim."""

CLASSIFY_PROMPT = """Claim: "{claim}"

Abstracts:
{abstracts}

Instructions:
1. Find the abstract most relevant to this claim
2. Ask yourself: does the abstract say the SAME thing as the claim, or the OPPOSITE?
3. Same direction → SUPPORT. Opposite direction → CONTRADICT. Unrelated → NEI.

Your answer (be decisive, avoid NEI unless abstracts are truly off-topic):
Analysis: [what does the most relevant abstract say about the claim's key assertion?]
Verdict: SUPPORT / CONTRADICT / NEI"""


def llm_classify(claim: str, abstracts: list) -> str:
    # Полный абстракт, не обрезанный
    abs_text = '\n\n'.join(
        f'Abstract [{i+1}]:\n{a["abstract"]}' for i, a in enumerate(abstracts)
    )
    prompt = CLASSIFY_PROMPT.format(claim=claim, abstracts=abs_text)

    model_name = LLM_MODEL.replace('openai/', '', 1)
    resp = client.chat.completions.create(
        model=model_name,
        messages=[
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': prompt},
        ],
        temperature=0.1,
        max_tokens=300,
    )
    raw = resp.choices[0].message.content.strip().upper()
    # Ищем Verdict: в конце ответа
    for line in reversed(raw.split('\n')):
        line = line.strip()
        if 'VERDICT' in line or line in ('SUPPORT', 'CONTRADICT', 'NEI'):
            for label in ['SUPPORT', 'CONTRADICT', 'NEI']:
                if label in line:
                    return label
    # Fallback: ищем по всему тексту
    for label in ['CONTRADICT', 'SUPPORT', 'NEI']:
        if label in raw:
            return label
    return 'NEI'


def verify_claim(claim_text: str, gold_doc_id: int) -> dict:
    t0 = time.time()
    results = hybrid_search_scifact(claim_text, top_k=RETRIEVAL_K)
    retrieved_ids = [r['doc_id'] for r in results]

    gold_found = gold_doc_id in retrieved_ids
    gold_rank  = retrieved_ids.index(gold_doc_id) if gold_found else -1

    # LLM classification on top-5 retrieved abstracts (full abstract)
    top5 = results[:5]
    predicted = llm_classify(claim_text, top5)

    return {
        'claim': claim_text,
        'gold_doc_id': gold_doc_id,
        'gold_found': gold_found,
        'gold_rank': gold_rank,
        'recall_at_1': gold_doc_id in retrieved_ids[:1],
        'recall_at_3': gold_doc_id in retrieved_ids[:3],
        'recall_at_5': gold_doc_id in retrieved_ids[:5],
        'predicted': predicted,
        'duration_s': round(time.time() - t0, 2),
    }


def evaluate():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    claims = load_labeled_claims()
    print(f'Evaluating {len(claims)} claims with LLM classification '
          f'({sum(1 for c in claims if c["label"]=="SUPPORT")} SUPPORT, '
          f'{sum(1 for c in claims if c["label"]=="CONTRADICT")} CONTRADICT)')

    results = []
    correct = 0
    recall_counts = {1: 0, 3: 0, 5: 0}

    for i, item in enumerate(claims):
        pred = verify_claim(item['claim'], item['doc_id'])

        match = pred['predicted'] == item['label']
        if match:
            correct += 1
        for k in [1, 3, 5]:
            if pred[f'recall_at_{k}']:
                recall_counts[k] += 1

        row = {**item, **pred,
               'correct': match,
               'running_accuracy': round(correct / (i + 1), 4)}
        results.append(row)

        found_mark = f'rank={pred["gold_rank"]}' if pred['gold_found'] else 'NOT FOUND'
        print(f'[{i+1:3}/{len(claims)}] GT={item["label"]:<10} '
              f'Pred={pred["predicted"]:<10} '
              f'gold={found_mark:<12}  '
              f'{"✓" if match else "✗"}  acc={row["running_accuracy"]:.3f}')

    # Save
    csv_path = os.path.join(RESULTS_DIR, 'scifact_llm_results.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    n = len(results)
    accuracy = correct / n
    sup_rows  = [r for r in results if r['label'] == 'SUPPORT']
    con_rows  = [r for r in results if r['label'] == 'CONTRADICT']
    sup_acc   = sum(1 for r in sup_rows if r['correct']) / len(sup_rows)
    con_acc   = sum(1 for r in con_rows if r['correct']) / len(con_rows)

    print(f'\n{"="*60}')
    print('SciFact Evaluation (LLM-based classification)')
    print('='*60)
    print(f'\nRetrieval Recall@K:')
    for k in [1, 3, 5]:
        print(f'  Recall@{k}: {recall_counts[k]/n:.3f}  ({recall_counts[k]}/{n})')
    print(f'\nClassification Accuracy:')
    print(f'  Overall:    {accuracy:.3f}  ({correct}/{n})')
    print(f'  SUPPORT:    {sup_acc:.3f}')
    print(f'  CONTRADICT: {con_acc:.3f}')
    print(f'\nPublished baselines (full test set):')
    print(f'  Majority class:   0.630')
    print(f'  BioSentBERT:      0.790')
    print(f'  MultiVerS (SOTA): 0.860')
    print(f'\nНаш результат (30 claims, zero-shot): {accuracy:.3f}')
    print(f'Сохранено: {csv_path}')


if __name__ == '__main__':
    evaluate()
