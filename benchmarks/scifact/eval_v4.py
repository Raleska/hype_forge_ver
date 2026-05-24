"""
SciFact verification v2 — multi-step pipeline (LoCal-inspired).

Architecture (3 steps per claim):
  Step 1 — Polarity extraction: what direction does the claim assert?
  Step 2 — Evidence retrieval: hybrid_search top-5 (same as v1)
  Step 3 — Direction-aware reasoning: does evidence match/oppose the polarity?

Key differences from v1:
  - Explicit polarity detection decouples "what the claim says" from retrieval noise
  - Anti-NEI instruction: if evidence is topically relevant, commit to SUPPORT/CONTRADICT
  - Two separate LLM calls → less context overload per call
"""
import sys, os
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
os.environ["OTEL_SDK_DISABLED"] = "true"

import json, random, csv, time, re
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import SearchRequest, SparseVector, NamedSparseVector, NamedVector
from src.tools.qdrant_tools import _get_embedding, _sparse_vector
from src.config import (QDRANT_URL, HYBRID_ALPHA, LLM_MODEL,
                    OPENAI_API_KEY, OPENAI_BASE_URL)

SCIFACT_CLAIMS = r'data/scifact/data/claims_train.jsonl'
COLLECTION      = 'scifact'
N_CLAIMS        = 30
RETRIEVAL_K     = 5
RESULTS_DIR     = 'results/scifact'
random.seed(42)

client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
MODEL  = LLM_MODEL.replace('openai/', '', 1)


# ── Data loading ───────────────────────────────────────────────────────────────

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
    random.shuffle(supports); random.shuffle(contradicts)
    n = N_CLAIMS // 2
    return supports[:n] + contradicts[:n]


# ── Retrieval (same as v1) ─────────────────────────────────────────────────────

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
    return [{'doc_id': int(cid), 'score': round(sc, 4),
             'abstract': payloads[cid].get('abstract', '')[:1200]}
            for cid, sc in ranked if cid in payloads]


# ── Step 1: Polarity extraction ────────────────────────────────────────────────

POLARITY_PROMPT = """Extract the core factual assertion from this scientific claim.

Claim: "{claim}"

Answer with a JSON object:
{{
  "subject": "what entity/intervention is the claim about",
  "assertion": "what the claim says happens (positive form, e.g. 'X increases Y')",
  "negated": true/false  (true if the claim contains NOT, no effect, does not, fails to, etc.)
}}

Return ONLY the JSON, no explanation."""

def extract_polarity(claim: str) -> dict:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{'role': 'user',
                   'content': POLARITY_PROMPT.format(claim=claim)}],
        temperature=0.0,
        max_tokens=150,
    )
    raw = resp.choices[0].message.content.strip()
    raw = re.sub(r'^```(?:json)?', '', raw, flags=re.MULTILINE).strip()
    raw = re.sub(r'```$',          '', raw, flags=re.MULTILINE).strip()
    try:
        return json.loads(raw)
    except Exception:
        return {'subject': claim, 'assertion': claim, 'negated': False}


# ── Step 2: Direction-aware classification ─────────────────────────────────────

SYSTEM_V2 = """You are a rigorous scientific fact-checker with expertise in logical reasoning.

Your task: determine whether a scientific claim is SUPPORTED or CONTRADICTED by the evidence.

RULES:
1. First identify what the claim ASSERTS (positive or negative direction).
2. Find the most relevant abstract.
3. Compare directions:
   - Claim says X increases Y + abstract shows X increases Y → SUPPORT
   - Claim says X has NO effect on Y + abstract shows X increases Y → CONTRADICT
   - Claim says X is associated with Z + abstract shows no association → CONTRADICT
4. AVOID NEI unless the abstracts are completely off-topic (different disease, organism, mechanism).
   If the abstract is about the same subject but shows a different result → CONTRADICT, not NEI.
5. Be decisive. Scientific claims are either supported or contradicted by the literature."""

CLASSIFY_V2 = """Claim: "{claim}"

Polarity analysis:
  Subject: {subject}
  Core assertion: {assertion}
  Contains negation: {negated}

Abstracts:
{abstracts}

Step-by-step reasoning:
1. What does the most relevant abstract find about "{subject}"?
2. Does the abstract finding MATCH or OPPOSE the core assertion "{assertion}"?
3. If negated=True, flip the direction: claim says "no effect" but abstract shows effect → CONTRADICT.

Verdict (choose one):
- SUPPORT: abstract finding matches the claim's direction
- CONTRADICT: abstract finding opposes the claim's direction
- NEI: abstracts are completely off-topic

Analysis: [one sentence on what the abstract says about the subject]
Direction match: [SAME / OPPOSITE / OFF-TOPIC]
Verdict: SUPPORT / CONTRADICT / NEI"""


def classify_v2(claim: str, polarity: dict, abstracts: list) -> str:
    abs_text = '\n\n'.join(
        f'Abstract [{i+1}]:\n{a["abstract"]}' for i, a in enumerate(abstracts)
    )
    prompt = CLASSIFY_V2.format(
        claim      = claim,
        subject    = polarity.get('subject', ''),
        assertion  = polarity.get('assertion', claim),
        negated    = polarity.get('negated', False),
        abstracts  = abs_text,
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {'role': 'system', 'content': SYSTEM_V2},
            {'role': 'user',   'content': prompt},
        ],
        temperature=0.0,
        max_tokens=350,
    )
    raw = resp.choices[0].message.content.strip().upper()
    for line in reversed(raw.split('\n')):
        line = line.strip()
        if 'VERDICT' in line or line in ('SUPPORT', 'CONTRADICT', 'NEI'):
            for label in ['CONTRADICT', 'SUPPORT', 'NEI']:
                if label in line:
                    return label
    for label in ['CONTRADICT', 'SUPPORT', 'NEI']:
        if label in raw:
            return label
    return 'NEI'


# ── Main evaluation ────────────────────────────────────────────────────────────

def verify_claim_v2(claim_text: str, gold_doc_id: int) -> dict:
    t0 = time.time()

    # Step 1: polarity
    polarity = extract_polarity(claim_text)

    # Step 2: retrieve
    results      = hybrid_search_scifact(claim_text, top_k=RETRIEVAL_K)
    retrieved_ids = [r['doc_id'] for r in results]
    gold_found   = gold_doc_id in retrieved_ids
    gold_rank    = retrieved_ids.index(gold_doc_id) if gold_found else -1

    # Step 3: classify with polarity context
    predicted = classify_v2(claim_text, polarity, results[:5])

    return {
        'claim':        claim_text,
        'gold_doc_id':  gold_doc_id,
        'gold_found':   gold_found,
        'gold_rank':    gold_rank,
        'recall_at_1':  gold_doc_id in retrieved_ids[:1],
        'recall_at_3':  gold_doc_id in retrieved_ids[:3],
        'recall_at_5':  gold_doc_id in retrieved_ids[:5],
        'polarity':     polarity,
        'predicted':    predicted,
        'duration_s':   round(time.time() - t0, 2),
    }


def evaluate():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    claims = load_labeled_claims()
    n_sup = sum(1 for c in claims if c['label'] == 'SUPPORT')
    n_con = sum(1 for c in claims if c['label'] == 'CONTRADICT')
    print(f'Evaluating {len(claims)} claims (v2 multi-step): '
          f'{n_sup} SUPPORT, {n_con} CONTRADICT')

    results, correct = [], 0
    recall_counts = {1: 0, 3: 0, 5: 0}

    for i, item in enumerate(claims):
        pred  = verify_claim_v2(item['claim'], item['doc_id'])
        match = pred['predicted'] == item['label']
        if match:
            correct += 1
        for k in [1, 3, 5]:
            if pred[f'recall_at_{k}']:
                recall_counts[k] += 1

        row = {**item, **pred, 'correct': match,
               'running_accuracy': round(correct / (i + 1), 4)}
        results.append(row)

        found_mark = f'rank={pred["gold_rank"]}' if pred['gold_found'] else 'NOT FOUND'
        neg_flag   = '[NEG]' if pred['polarity'].get('negated') else '     '
        print(f'[{i+1:3}/{len(claims)}] {neg_flag} '
              f'GT={item["label"]:<10} Pred={pred["predicted"]:<10} '
              f'gold={found_mark:<12} {"✓" if match else "✗"}  '
              f'acc={row["running_accuracy"]:.3f}')

    # Save
    csv_path = os.path.join(RESULTS_DIR, 'scifact_v2_results.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        # polarity is a dict — flatten it
        flat = []
        for r in results:
            row = {k: v for k, v in r.items() if k != 'polarity'}
            row['polarity_negated']  = r['polarity'].get('negated', '')
            row['polarity_assertion']= r['polarity'].get('assertion', '')[:80]
            flat.append(row)
        writer = csv.DictWriter(f, fieldnames=flat[0].keys())
        writer.writeheader(); writer.writerows(flat)

    # ── Summary ────────────────────────────────────────────────────────────────
    n         = len(results)
    accuracy  = correct / n
    sup_rows  = [r for r in results if r['label'] == 'SUPPORT']
    con_rows  = [r for r in results if r['label'] == 'CONTRADICT']
    neg_rows  = [r for r in results if r['polarity'].get('negated')]
    sup_acc   = sum(1 for r in sup_rows if r['correct']) / len(sup_rows)
    con_acc   = sum(1 for r in con_rows if r['correct']) / len(con_rows)

    # Confusion matrix
    from collections import Counter
    cm = Counter((r['label'], r['predicted']) for r in results)

    print(f'\n{"="*65}')
    print('SciFact Evaluation v2 (multi-step: polarity + direction-aware)')
    print('='*65)
    print(f'\nRetrieval Recall@K:')
    for k in [1, 3, 5]:
        print(f'  Recall@{k}: {recall_counts[k]/n:.3f}  ({recall_counts[k]}/{n})')

    print(f'\nClassification:')
    print(f'  Overall:    {accuracy:.3f}  ({correct}/{n})')
    print(f'  SUPPORT:    {sup_acc:.3f}  ({sum(1 for r in sup_rows if r["correct"])}/{len(sup_rows)})')
    print(f'  CONTRADICT: {con_acc:.3f}  ({sum(1 for r in con_rows if r["correct"])}/{len(con_rows)})')
    print(f'  Negated claims: {len(neg_rows)} total')

    print(f'\nConfusion matrix:')
    for gt in ['SUPPORT', 'CONTRADICT']:
        row_str = '  ' + gt + ': '
        for pred in ['SUPPORT', 'CONTRADICT', 'NEI']:
            row_str += f'{pred}={cm[(gt,pred)]}  '
        print(row_str)

    print(f'\nComparison with published baselines (SciFact test set):')
    print(f'  Majority class:      0.630')
    print(f'  Paragraph-BERT:      0.650  (fine-tuned)')
    print(f'  Our v1 (direction-aware CoT):  0.667  (zero-shot)')
    print(f'  VeriSci:             0.718  (fine-tuned)')
    print(f'  monoT5:              0.746  (fine-tuned)')
    print(f'  MultiVerS:           0.860  (fine-tuned)')
    print(f'\n  Our v2 (multi-step): {accuracy:.3f}  (zero-shot)')
    delta = accuracy - 0.667
    print(f'  Delta vs v1:        {delta:+.3f}')
    print(f'\nSaved: {csv_path}')


if __name__ == '__main__':
    evaluate()
