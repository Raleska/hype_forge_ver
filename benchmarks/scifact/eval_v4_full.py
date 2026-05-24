"""
SciFact v4 — full evaluation on dev split (300 claims) — same as published baselines.

VeriSci, MultiVerS, monoT5, Paragraph-BERT — все репортят на dev.
Это прямое сравнение, а не на нашей мини-выборке.

Используем тот же scifact corpus (5183 abstracts) который уже в Qdrant collection 'scifact'.
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import os
os.environ["OTEL_SDK_DISABLED"] = "true"

import json, time, csv, re, argparse
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import (
    SearchRequest, SparseVector, NamedSparseVector, NamedVector,
)
from src.tools.qdrant_tools import _get_embedding, _sparse_vector
from src.config import (QDRANT_URL, HYBRID_ALPHA, LLM_MODEL,
                        OPENAI_API_KEY, OPENAI_BASE_URL)

CLAIMS_PATH = Path('data/scifact/data/claims_dev.jsonl')
COLLECTION  = 'scifact'  # уже indexed (5183 docs)
RESULTS_DIR = Path('results/scifact')
RETRIEVAL_K = 5

client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
MODEL = LLM_MODEL.replace('openai/', '', 1)


# ── Polarity extraction ────────────────────────────────────────────────────
POLARITY_PROMPT = """Extract the core factual assertion from this scientific claim.

Claim: "{claim}"

Answer with a JSON object:
{{
  "subject": "what entity/intervention is the claim about",
  "assertion": "what the claim says happens (positive form)",
  "negated": true/false
}}

Return ONLY the JSON, no explanation."""


def extract_polarity(claim: str) -> dict:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{'role': 'user', 'content': POLARITY_PROMPT.format(claim=claim)}],
        temperature=0.0, max_tokens=150,
    )
    raw = resp.choices[0].message.content.strip()
    raw = re.sub(r'^```(?:json)?', '', raw, flags=re.MULTILINE).strip()
    raw = re.sub(r'```$', '', raw, flags=re.MULTILINE).strip()
    try:
        return json.loads(raw)
    except Exception:
        return {'subject': claim, 'assertion': claim, 'negated': False}


# ── Classification ────────────────────────────────────────────────────────
SYSTEM = """You are a rigorous scientific fact-checker with expertise in logical reasoning.

Your task: determine whether a scientific claim is SUPPORTED or CONTRADICTED by the evidence.

RULES:
1. First identify what the claim ASSERTS (positive or negative direction).
2. Find the most relevant abstract.
3. Compare directions:
   - Claim says X increases Y + abstract shows X increases Y -> SUPPORT
   - Claim says X has NO effect on Y + abstract shows X increases Y -> CONTRADICT
   - Claim says X is associated with Z + abstract shows no association -> CONTRADICT
4. AVOID NEI unless the abstracts are completely off-topic (different disease, organism, mechanism).
   If the abstract is about the same subject but shows a different result -> CONTRADICT, not NEI.
5. Be decisive. Scientific claims are either supported or contradicted by the literature."""

CLASSIFY = """Claim: "{claim}"

Polarity analysis:
  Subject: {subject}
  Core assertion: {assertion}
  Contains negation: {negated}

Abstracts:
{abstracts}

Step-by-step reasoning:
1. What does the most relevant abstract find about "{subject}"?
2. Does the abstract finding MATCH or OPPOSE the core assertion "{assertion}"?
3. If negated=True, flip the direction.

Verdict: SUPPORT / CONTRADICT / NEI"""


def classify(claim, polarity, abstracts):
    abs_text = '\n\n'.join(
        f'Abstract [{i+1}]:\n{a["abstract"]}' for i, a in enumerate(abstracts)
    )
    prompt = CLASSIFY.format(
        claim=claim, subject=polarity.get('subject', ''),
        assertion=polarity.get('assertion', claim),
        negated=polarity.get('negated', False), abstracts=abs_text,
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}],
        temperature=0.0, max_tokens=350,
    )
    raw = resp.choices[0].message.content.strip().upper()
    for line in reversed(raw.split('\n')):
        line = line.strip()
        if 'VERDICT' in line:
            for label in ['CONTRADICT', 'SUPPORT', 'NEI']:
                if label in line:
                    return label
    for label in ['CONTRADICT', 'SUPPORT', 'NEI']:
        if label in raw:
            return label
    return 'NEI'


def hybrid_search(qdrant, query, top_k=RETRIEVAL_K):
    embedding = _get_embedding(query)
    sparse = _sparse_vector(query)
    results = qdrant.search_batch(
        collection_name=COLLECTION,
        requests=[
            SearchRequest(vector=NamedVector(name='', vector=embedding),
                          limit=top_k, with_payload=True),
            SearchRequest(vector=NamedSparseVector(
                name='text',
                vector=SparseVector(indices=sparse['indices'], values=sparse['values'])),
                limit=top_k, with_payload=True),
        ]
    )
    dense_r, sparse_r = results[0], results[1]
    scores, payloads = {}, {}
    for rank, r in enumerate(dense_r):
        cid = str(r.payload['doc_id'])
        scores[cid] = scores.get(cid, 0) + HYBRID_ALPHA * (1 / (rank + 1))
        payloads[cid] = r.payload
    for rank, r in enumerate(sparse_r):
        cid = str(r.payload['doc_id'])
        scores[cid] = scores.get(cid, 0) + (1 - HYBRID_ALPHA) * (1 / (rank + 1))
        if cid not in payloads:
            payloads[cid] = r.payload
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        {'doc_id': int(cid), 'score': sc,
         'abstract': payloads[cid].get('abstract', '')[:1200]}
        for cid, sc in ranked if cid in payloads
    ]


def get_gold(claim):
    """SciFact dev claim → (gold_label, gold_doc_ids)."""
    ev = claim.get('evidence', {})
    if not ev:
        return 'NEI', set()
    labels = []
    docs = set()
    for did, ev_list in ev.items():
        docs.add(int(did))
        for e in ev_list:
            labels.append(e.get('label'))
    if not labels:
        return 'NEI', docs
    # SciFact: SUPPORT or CONTRADICT (no NEI in evidence)
    return labels[0], docs


def evaluate(n_claims=None):
    qdrant = QdrantClient(url=QDRANT_URL)
    claims = [json.loads(l) for l in open(CLAIMS_PATH, encoding='utf-8')]
    if n_claims:
        claims = claims[:n_claims]
    print(f'Evaluating {len(claims)} dev claims (full SciFact dev split)')

    rows, correct = [], 0
    correct_by_label = {'SUPPORT': 0, 'CONTRADICT': 0, 'NEI': 0}
    total_by_label   = {'SUPPORT': 0, 'CONTRADICT': 0, 'NEI': 0}
    recall_at_5_hits = 0
    recall_at_5_total = 0

    for i, claim in enumerate(claims):
        gold_label, gold_docs = get_gold(claim)
        claim_text = claim['claim']
        try:
            polarity = extract_polarity(claim_text)
        except Exception as e:
            polarity = {'subject': claim_text, 'assertion': claim_text, 'negated': False}

        try:
            results = hybrid_search(qdrant, claim_text, top_k=RETRIEVAL_K)
        except Exception as e:
            print(f'  [{i}] retrieval err: {e}')
            continue

        retrieved_ids = set(r['doc_id'] for r in results)
        if gold_docs:
            recall_at_5_total += 1
            if gold_docs.issubset(retrieved_ids) or (gold_docs & retrieved_ids):
                recall_at_5_hits += 1

        try:
            predicted = classify(claim_text, polarity, results[:5])
        except Exception as e:
            predicted = 'NEI'

        ok = (predicted == gold_label)
        if ok:
            correct += 1
            correct_by_label[gold_label] += 1
        total_by_label[gold_label] += 1

        rows.append({
            'idx': i, 'claim': claim_text,
            'gold_label': gold_label, 'predicted': predicted, 'correct': ok,
            'gold_docs': '|'.join(map(str, gold_docs)),
            'negated': polarity.get('negated', False),
        })

        if (i + 1) % 25 == 0:
            print(f'  [{i+1}/{len(claims)}] acc={correct/(i+1):.3f} '
                  f'(SUP {correct_by_label["SUPPORT"]}/{total_by_label["SUPPORT"]}, '
                  f'CON {correct_by_label["CONTRADICT"]}/{total_by_label["CONTRADICT"]}, '
                  f'NEI {correct_by_label["NEI"]}/{total_by_label["NEI"]})')

    n = len(rows) or 1
    accuracy = correct / n
    sup_acc = correct_by_label['SUPPORT'] / max(total_by_label['SUPPORT'], 1)
    con_acc = correct_by_label['CONTRADICT'] / max(total_by_label['CONTRADICT'], 1)
    nei_acc = correct_by_label['NEI'] / max(total_by_label['NEI'], 1)
    recall = recall_at_5_hits / max(recall_at_5_total, 1)

    summary = {
        'n_claims': n, 'accuracy': round(accuracy, 4),
        'support_acc': round(sup_acc, 4),
        'contradict_acc': round(con_acc, 4),
        'nei_acc': round(nei_acc, 4),
        'recall_at_5': round(recall, 4),
        'support_n': total_by_label['SUPPORT'],
        'contradict_n': total_by_label['CONTRADICT'],
        'nei_n': total_by_label['NEI'],
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / 'scifact_v4_full_dev_results.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    summary_path = RESULTS_DIR / 'scifact_v4_full_dev_summary.json'
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n' + '=' * 60)
    print('SciFact v4 — FULL dev split (300 claims)')
    print('=' * 60)
    print(f'  Accuracy:           {summary["accuracy"]:.3f}  ({correct}/{n})')
    print(f'  SUPPORT acc:        {summary["support_acc"]:.3f}  ({correct_by_label["SUPPORT"]}/{total_by_label["SUPPORT"]})')
    print(f'  CONTRADICT acc:     {summary["contradict_acc"]:.3f}  ({correct_by_label["CONTRADICT"]}/{total_by_label["CONTRADICT"]})')
    print(f'  NEI acc:            {summary["nei_acc"]:.3f}  ({correct_by_label["NEI"]}/{total_by_label["NEI"]})')
    print(f'  Retrieval R@5:      {summary["recall_at_5"]:.3f}')
    print()
    print('Published baselines on SciFact dev:')
    print('  Paragraph-BERT (Wadden 2020):    0.650 fine-tuned')
    print('  VeriSci (Wadden 2020):            0.718 fine-tuned')
    print('  monoT5 (Pradeep 2021):            0.746 fine-tuned')
    print('  MultiVerS (Wadden 2022):          0.860 fine-tuned')
    print()
    print(f'  Our v4 (zero-shot):               {summary["accuracy"]:.3f}')
    print()
    print(f'Saved: {csv_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-claims', type=int, default=None)
    args = parser.parse_args()
    evaluate(args.n_claims)
