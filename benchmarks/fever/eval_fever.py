"""
B2: оценка fact-verification на FEVER subset.

Метрики:
  - Label accuracy (SUPPORTS / REFUTES / NOT_ENOUGH_INFO)
  - FEVER score = label correct AND evidence retrieved
  - Recall@10 на evidence retrieval

Сравнение с опубликованными:
  - KGAT (0.781), ProgramFC (0.741), MultiVerS (0.860)

Архитектура: hybrid retrieval + multi-step polarity classification (как SciFact v4).

Запуск:
  python benchmarks/fever/eval_fever.py --n-claims 1000
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import os
os.environ["OTEL_SDK_DISABLED"] = "true"

import json
import re
import csv
import time
import argparse

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import (
    SearchRequest, SparseVector, NamedSparseVector, NamedVector,
)

from src.tools.qdrant_tools import _get_embedding, _sparse_vector
from src.config import (
    QDRANT_URL, HYBRID_ALPHA, LLM_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL,
)


CLAIMS_PATH = Path("./data/fever/shared_task_dev.jsonl")
COLLECTION = "fever"
RESULTS_DIR = Path("./results/fever")
TOP_K = 5

client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
MODEL = LLM_MODEL.replace('openai/', '', 1)


# ── FEVER labels ───────────────────────────────────────────────────────────
# FEVER use SUPPORTS/REFUTES/NOT ENOUGH INFO; we map to consistent SUPPORT/CONTRADICT/NEI
FEVER_LABEL_MAP = {
    'SUPPORTS': 'SUPPORT',
    'REFUTES': 'CONTRADICT',
    'NOT ENOUGH INFO': 'NEI',
    'NOT_ENOUGH_INFO': 'NEI',
}


# ── Polarity extraction (Step 1) ──────────────────────────────────────────
POLARITY_PROMPT = """Extract the core factual assertion from this Wikipedia-based claim.

Claim: "{claim}"

Answer with a JSON object:
{{
  "subject": "what entity/topic is the claim about",
  "assertion": "what the claim says happens (positive form)",
  "negated": true/false  (true if the claim contains NOT, no, never, did not, etc.)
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


# ── Classification (Step 3) ────────────────────────────────────────────────
SYSTEM = """You are a rigorous fact-checker for Wikipedia-based claims.

Determine if a claim is SUPPORTED or CONTRADICTED by the retrieved Wikipedia passages.

RULES:
1. SUPPORT: the passages confirm the claim's assertion
2. CONTRADICT: the passages directly contradict it (different person, year, fact, etc.)
3. NEI (NOT ENOUGH INFO): passages are off-topic OR contain no relevant facts

KEY DIRECTIVES:
- If passages discuss the same subject but show a different result/fact -> CONTRADICT, not NEI
- If claim is negated (e.g. 'X did NOT do Y') and passages show X DID do Y -> CONTRADICT
- Be decisive — only choose NEI if passages are clearly unrelated"""

CLASSIFY = """Claim: "{claim}"

Polarity:
  Subject: {subject}
  Core assertion: {assertion}
  Negated: {negated}

Wikipedia passages:
{passages}

Step-by-step:
1. What do the passages say about "{subject}"?
2. Do they MATCH or OPPOSE the assertion "{assertion}"?
3. If negated=True, flip the direction.

Verdict: SUPPORT / CONTRADICT / NEI"""


def classify(claim: str, polarity: dict, passages: list) -> str:
    text = '\n\n'.join(
        f'Passage [{i+1}] ({p.get("title", "?")}):\n{p["text"][:1000]}'
        for i, p in enumerate(passages)
    )
    prompt = CLASSIFY.format(
        claim=claim,
        subject=polarity.get('subject', ''),
        assertion=polarity.get('assertion', claim),
        negated=polarity.get('negated', False),
        passages=text,
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}],
        temperature=0.0, max_tokens=300,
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


# ── Retrieval ──────────────────────────────────────────────────────────────
def hybrid_search_fever(qdrant: QdrantClient, query: str, top_k: int = TOP_K):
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
        did = r.payload['doc_id']
        scores[did] = scores.get(did, 0) + HYBRID_ALPHA * (1 / (rank + 1))
        payloads[did] = r.payload
    for rank, r in enumerate(sparse_r):
        did = r.payload['doc_id']
        scores[did] = scores.get(did, 0) + (1 - HYBRID_ALPHA) * (1 / (rank + 1))
        if did not in payloads:
            payloads[did] = r.payload
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        {'doc_id': did, 'score': sc,
         'title': payloads[did].get('title', ''),
         'text': payloads[did].get('abstract', '')}
        for did, sc in ranked if did in payloads
    ]


def gold_evidence_titles(claim) -> set:
    """Из FEVER claim вытаскиваем titles золотых страниц для evidence retrieval."""
    titles = set()
    ev = claim.get('evidence') or []
    for ev_set in ev:
        for piece in ev_set:
            if isinstance(piece, list) and len(piece) >= 3:
                title = piece[2]
                if isinstance(title, str):
                    titles.add(title)
    return titles


def load_claims(n: int):
    out = []
    sup = ref = nei = 0
    target_per_class = n // 3
    with open(CLAIMS_PATH, encoding='utf-8') as f:
        for line in f:
            c = json.loads(line)
            label = FEVER_LABEL_MAP.get(c.get('label'))
            if not label:
                continue
            if label == 'SUPPORT' and sup < target_per_class:
                sup += 1; out.append({'claim': c['claim'], 'label': label, 'raw': c})
            elif label == 'CONTRADICT' and ref < target_per_class:
                ref += 1; out.append({'claim': c['claim'], 'label': label, 'raw': c})
            elif label == 'NEI' and nei < target_per_class:
                nei += 1; out.append({'claim': c['claim'], 'label': label, 'raw': c})
            if len(out) >= n:
                break
    return out


def evaluate(n_claims: int = 1000):
    qdrant = QdrantClient(url=QDRANT_URL)
    try:
        qdrant.get_collection(COLLECTION)
    except Exception as e:
        print(f"FEVER collection not found: {e}")
        print("Run: python benchmarks/fever/ingest_fever.py")
        return

    claims = load_claims(n_claims)
    print(f"Evaluating {len(claims)} FEVER claims (Gemini Flash Lite, zero-shot)")

    rows = []
    correct = 0
    fever_correct = 0
    by_label_correct = {'SUPPORT': 0, 'CONTRADICT': 0, 'NEI': 0}
    by_label_total = {'SUPPORT': 0, 'CONTRADICT': 0, 'NEI': 0}
    recall_hits_at_10 = 0
    nei_count = 0  # NEI claims have empty gold set

    for i, item in enumerate(claims):
        claim_text = item['claim']
        gold_label = item['label']
        gold_titles = gold_evidence_titles(item['raw'])

        try:
            polarity = extract_polarity(claim_text)
        except Exception as e:
            polarity = {'subject': claim_text, 'assertion': claim_text, 'negated': False}

        try:
            passages = hybrid_search_fever(qdrant, claim_text, top_k=10)
        except Exception as e:
            print(f"  [{i}] retrieval err: {e}")
            continue

        retrieved_titles = set(p['doc_id'] for p in passages[:10])
        evidence_recall = (
            1.0 if gold_titles and gold_titles.issubset(retrieved_titles) else 0.0
        )
        if gold_titles:
            recall_hits_at_10 += int(bool(gold_titles & retrieved_titles))
        else:
            nei_count += 1

        try:
            predicted = classify(claim_text, polarity, passages[:5])
        except Exception as e:
            print(f"  [{i}] classify err: {e}")
            predicted = 'NEI'

        ok = (predicted == gold_label)
        if ok:
            correct += 1
            by_label_correct[gold_label] += 1
        by_label_total[gold_label] += 1

        # FEVER score: label correct AND evidence retrieved (NEI is automatic)
        if gold_label == 'NEI':
            fever_ok = ok
        else:
            fever_ok = ok and (gold_titles.issubset(retrieved_titles) if gold_titles else False)
        if fever_ok:
            fever_correct += 1

        rows.append({
            'idx': i,
            'claim': claim_text,
            'gold_label': gold_label,
            'predicted': predicted,
            'correct': ok,
            'fever_correct': fever_ok,
            'gold_titles': '|'.join(gold_titles),
            'retrieved_top10': '|'.join(list(retrieved_titles)[:10]),
            'negated': polarity.get('negated', False),
        })

        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(claims)}] acc={correct/(i+1):.3f} "
                  f"fever={fever_correct/(i+1):.3f}")

    n = len(rows) or 1
    accuracy = correct / n
    fever_score = fever_correct / n
    n_evidence = n - nei_count
    recall_at_10 = recall_hits_at_10 / n_evidence if n_evidence else 0

    summary = {
        'n_claims': n,
        'accuracy': round(accuracy, 4),
        'fever_score': round(fever_score, 4),
        'evidence_recall_at_10': round(recall_at_10, 4),
        'support_acc': round(by_label_correct['SUPPORT'] / max(by_label_total['SUPPORT'], 1), 4),
        'contradict_acc': round(by_label_correct['CONTRADICT'] / max(by_label_total['CONTRADICT'], 1), 4),
        'nei_acc': round(by_label_correct['NEI'] / max(by_label_total['NEI'], 1), 4),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / 'fever_v4_results.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    summary_path = RESULTS_DIR / 'fever_summary.json'
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n' + '=' * 60)
    print('FEVER Evaluation (zero-shot, multi-step polarity)')
    print('=' * 60)
    print(f'  n_claims:               {summary["n_claims"]}')
    print(f'  Label accuracy:         {summary["accuracy"]:.3f}')
    print(f'  FEVER score:            {summary["fever_score"]:.3f}')
    print(f'  Evidence Recall@10:     {summary["evidence_recall_at_10"]:.3f}')
    print(f'  SUPPORT acc:            {summary["support_acc"]:.3f}')
    print(f'  CONTRADICT acc:         {summary["contradict_acc"]:.3f}')
    print(f'  NEI acc:                {summary["nei_acc"]:.3f}')
    print()
    print('Published baselines (Thorne et al. 2018, Liu et al. 2020):')
    print('  Athene (KGAT):    0.781 label, 0.661 FEVER score (fine-tuned)')
    print('  ProgramFC:        0.741 label (zero-shot via GPT-3.5)')
    print('  MultiVerS:        0.860 (joint retrieval+claim, fine-tuned)')
    print()
    print(f'Saved: {csv_path}')
    print(f'Saved: {summary_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-claims', type=int, default=1000)
    args = parser.parse_args()
    evaluate(args.n_claims)
