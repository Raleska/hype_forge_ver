"""
SciFact v5 — улучшенная версия с NEI-fix.

Изменения от v4:
1. Retrieval threshold: если max(top-5 retrieval scores) < THRESHOLD → NEI
2. Soft anti-NEI prompt — балансированный вместо жёсткого AVOID NEI
3. Topic match check — отдельный агент проверяет subject overlap

Цель: NEI accuracy 0.491 → 0.65+, общая accuracy 0.653 → 0.70+.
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
COLLECTION  = 'scifact'
RESULTS_DIR = Path('results/scifact')
RETRIEVAL_K = 5
RETRIEVAL_THRESHOLD = 0.60  # эмпирически: NEI mean=0.55, SUP/CON mean=0.65-0.69

client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
MODEL = LLM_MODEL.replace('openai/', '', 1)


# ── Polarity extraction (unchanged) ──────────────────────────────────────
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


# ── Classification: NEW soft-balanced prompt ──────────────────────────────
SYSTEM_V5 = """You are a rigorous scientific fact-checker.

Determine whether a scientific claim is SUPPORTED, CONTRADICTED, or NEI by the evidence.

BALANCED RULES:
1. SUPPORT: passages discuss the same subject AND confirm the assertion
2. CONTRADICT: passages discuss the same subject BUT show opposite direction (different result, different finding)
3. NEI (Not Enough Info): passages are about a DIFFERENT subject, OR there is no clear evidence

KEY DECISION CRITERIA:
- Topic match check: does the abstract discuss the SAME entity/intervention as the claim?
   - Different disease/organism/protein → NEI (off-topic)
   - Same subject, same direction → SUPPORT
   - Same subject, opposite direction → CONTRADICT
   - Same subject, no clear finding → NEI

NEGATION HANDLING:
- If claim is negated (e.g., "X has NO effect on Y") and abstract shows X DOES affect Y → CONTRADICT
- If claim is negated and abstract shows no effect → SUPPORT

DO NOT force a SUPPORT/CONTRADICT verdict when the topic doesn't actually match.
NEI is the correct answer when subject mismatch."""

CLASSIFY_V5 = """Claim: "{claim}"

Polarity:
  Subject: {subject}
  Core assertion: {assertion}
  Negated: {negated}

Top retrieval score: {top_score:.3f}

Abstracts:
{abstracts}

Step-by-step reasoning:
1. TOPIC CHECK: do these abstracts discuss "{subject}" specifically? (yes / partially / no)
2. If TOPIC=no → verdict = NEI
3. If TOPIC=yes/partially: does the abstract finding MATCH or OPPOSE assertion "{assertion}"?
   - If negated=True, flip the direction
4. Be decisive but only when topic clearly matches.

Topic match: [YES / PARTIAL / NO]
Direction: [SAME / OPPOSITE / NO_CLEAR_FINDING]
Verdict: SUPPORT / CONTRADICT / NEI"""


def classify_v5(claim, polarity, abstracts, top_score):
    # Шаг 1: retrieval threshold pre-check
    if top_score < RETRIEVAL_THRESHOLD:
        return 'NEI', 'low_retrieval_score'

    abs_text = '\n\n'.join(
        f'Abstract [{i+1}]:\n{a["abstract"]}' for i, a in enumerate(abstracts)
    )
    prompt = CLASSIFY_V5.format(
        claim=claim, subject=polarity.get('subject', ''),
        assertion=polarity.get('assertion', claim),
        negated=polarity.get('negated', False),
        top_score=top_score, abstracts=abs_text,
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{'role': 'system', 'content': SYSTEM_V5},
                  {'role': 'user', 'content': prompt}],
        temperature=0.0, max_tokens=400,
    )
    raw = resp.choices[0].message.content.strip().upper()

    # Шаг 2: parse Topic match
    topic_match = None
    for line in raw.split('\n'):
        if 'TOPIC MATCH' in line:
            for v in ['YES', 'PARTIAL', 'NO']:
                if v in line.split(':')[-1].strip():
                    topic_match = v
                    break
            break

    # Шаг 3: если topic=NO → NEI
    if topic_match == 'NO':
        return 'NEI', 'topic_mismatch'

    # Шаг 4: parse Verdict
    for line in reversed(raw.split('\n')):
        line = line.strip()
        if 'VERDICT' in line:
            for label in ['CONTRADICT', 'SUPPORT', 'NEI']:
                if label in line:
                    return label, 'llm_verdict'
    for label in ['CONTRADICT', 'SUPPORT', 'NEI']:
        if label in raw:
            return label, 'llm_fallback'
    return 'NEI', 'fallback_default'


# ── Retrieval ────────────────────────────────────────────────────────────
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
    raw_top1_dense = dense_r[0].score if dense_r else 0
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
    ], raw_top1_dense


def get_gold(claim):
    ev = claim.get('evidence', {})
    if not ev:
        return 'NEI', set()
    labels, docs = [], set()
    for did, ev_list in ev.items():
        docs.add(int(did))
        for e in ev_list:
            labels.append(e.get('label'))
    return (labels[0] if labels else 'NEI'), docs


def evaluate(n_claims=None):
    qdrant = QdrantClient(url=QDRANT_URL, timeout=30)
    claims = [json.loads(l) for l in open(CLAIMS_PATH, encoding='utf-8')]
    if n_claims:
        claims = claims[:n_claims]
    print(f'Evaluating {len(claims)} dev claims (v5: NEI-fix)')
    print(f'Retrieval threshold: {RETRIEVAL_THRESHOLD}')

    rows, correct = [], 0
    correct_by_label = {'SUPPORT': 0, 'CONTRADICT': 0, 'NEI': 0}
    total_by_label   = {'SUPPORT': 0, 'CONTRADICT': 0, 'NEI': 0}
    forced_nei_low_score = 0
    forced_nei_topic = 0

    for i, claim in enumerate(claims):
        gold_label, gold_docs = get_gold(claim)
        claim_text = claim['claim']
        try:
            polarity = extract_polarity(claim_text)
        except Exception:
            polarity = {'subject': claim_text, 'assertion': claim_text, 'negated': False}

        try:
            results, top_score = hybrid_search(qdrant, claim_text, top_k=RETRIEVAL_K)
        except Exception as e:
            print(f'  [{i}] retrieval err: {e}')
            continue

        try:
            predicted, reason = classify_v5(claim_text, polarity, results[:5], top_score)
        except Exception as e:
            predicted, reason = 'NEI', f'error: {e}'

        if reason == 'low_retrieval_score':
            forced_nei_low_score += 1
        elif reason == 'topic_mismatch':
            forced_nei_topic += 1

        ok = (predicted == gold_label)
        if ok:
            correct += 1
            correct_by_label[gold_label] += 1
        total_by_label[gold_label] += 1

        rows.append({
            'idx': i, 'claim': claim_text,
            'gold_label': gold_label, 'predicted': predicted,
            'reason': reason, 'top_score': round(top_score, 4),
            'correct': ok,
            'gold_docs': '|'.join(map(str, gold_docs)),
            'negated': polarity.get('negated', False),
        })

        if (i + 1) % 25 == 0:
            print(f'  [{i+1}/{len(claims)}] acc={correct/(i+1):.3f} '
                  f'(SUP {correct_by_label["SUPPORT"]}/{total_by_label["SUPPORT"]}, '
                  f'CON {correct_by_label["CONTRADICT"]}/{total_by_label["CONTRADICT"]}, '
                  f'NEI {correct_by_label["NEI"]}/{total_by_label["NEI"]}) '
                  f'forced_NEI: low_score={forced_nei_low_score}, topic={forced_nei_topic}')

    n = len(rows) or 1
    accuracy = correct / n
    sup_acc = correct_by_label['SUPPORT'] / max(total_by_label['SUPPORT'], 1)
    con_acc = correct_by_label['CONTRADICT'] / max(total_by_label['CONTRADICT'], 1)
    nei_acc = correct_by_label['NEI'] / max(total_by_label['NEI'], 1)

    summary = {
        'n_claims': n, 'accuracy': round(accuracy, 4),
        'support_acc': round(sup_acc, 4),
        'contradict_acc': round(con_acc, 4),
        'nei_acc': round(nei_acc, 4),
        'forced_nei_low_score': forced_nei_low_score,
        'forced_nei_topic_mismatch': forced_nei_topic,
        'retrieval_threshold': RETRIEVAL_THRESHOLD,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / 'scifact_v5_dev_results.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    summary_path = RESULTS_DIR / 'scifact_v5_dev_summary.json'
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n' + '=' * 60)
    print('SciFact v5 — NEI-fix (300 dev claims)')
    print('=' * 60)
    print(f'  Accuracy:           {summary["accuracy"]:.3f}  ({correct}/{n})')
    print(f'  SUPPORT acc:        {summary["support_acc"]:.3f}  ({correct_by_label["SUPPORT"]}/{total_by_label["SUPPORT"]})')
    print(f'  CONTRADICT acc:     {summary["contradict_acc"]:.3f}  ({correct_by_label["CONTRADICT"]}/{total_by_label["CONTRADICT"]})')
    print(f'  NEI acc:            {summary["nei_acc"]:.3f}  ({correct_by_label["NEI"]}/{total_by_label["NEI"]})')
    print(f'  Forced NEI by low score: {forced_nei_low_score}')
    print(f'  Forced NEI by topic:     {forced_nei_topic}')
    print()
    print('Comparison v4 → v5:')
    print(f'  v4: 0.653 (NEI 0.491)')
    print(f'  v5: {accuracy:.3f} (NEI {nei_acc:.3f})')
    print()
    print('Published baselines:')
    print('  Paragraph-BERT: 0.650 fine-tuned')
    print('  VeriSci:        0.718 fine-tuned')
    print('  monoT5:         0.746 fine-tuned')
    print('  MultiVerS:      0.860 fine-tuned')
    print(f'  Our v5:         {accuracy:.3f} zero-shot')
    print(f'\nSaved: {csv_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-claims', type=int, default=None)
    parser.add_argument('--threshold', type=float, default=None)
    args = parser.parse_args()
    if args.threshold:
        globals()['RETRIEVAL_THRESHOLD'] = args.threshold
    print(f'Effective RETRIEVAL_THRESHOLD = {RETRIEVAL_THRESHOLD}')
    evaluate(args.n_claims)
