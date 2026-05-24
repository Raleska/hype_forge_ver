"""
Fair two-phase baseline:

Phase 1 — Zero-shot hypothesis generation
  A single LLM call WITHOUT search and WITHOUT knowledge of the confidence formula.
  The agent just generates 3-5 hypotheses from its parametric knowledge.

Phase 2 — Identical external verification applied to BOTH systems
  The same dual hybrid_search + confidence_score formula is applied to every
  hypothesis, regardless of which system generated it. This makes the verification
  procedure a constant and isolates the variable we actually want to compare:
  "does the 4-agent pipeline produce better hypotheses than a zero-shot LLM call?"
"""
import sys, os
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
os.environ["OTEL_SDK_DISABLED"] = "true"

import json, time, csv, re
from pathlib import Path
from openai import OpenAI
from src.config import (
    LLM_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL,
    LAMBDA_PENALTY, CONFIRMED_THRESHOLD, UNCERTAIN_THRESHOLD
)
from src.tools.qdrant_tools import hybrid_search as _hybrid_search_tool

client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
MODEL = LLM_MODEL.replace("openai/", "", 1)

TEST_QUERIES = {
    "simple": [
        "Что такое BERT и как он работает?",
        "Какие метрики используются для оценки качества RAG-систем?",
        "Чем отличается fine-tuning от prompt engineering?",
        "Что такое Chain-of-Thought prompting?",
        "Какие архитектуры используются в многоагентных LLM-системах?",
        "Как работает механизм attention в трансформерах?",
        "Что такое векторная база данных и зачем она нужна?",
        "Какие методы снижения галлюцинаций в LLM существуют?",
        "Как работает HNSW-индекс для приближённого поиска?",
        "Что такое embedding и как его применяют в NLP?"
    ],
    "medium": [
        "Как многоагентные системы улучшают качество генерации научных гипотез по сравнению с монолитными LLM?",
        "Какие преимущества гибридного поиска перед чисто семантическим для аналитических задач?",
        "Как применение RAG влияет на достоверность ответов языковых моделей?",
        "Каковы ограничения современных методов оценки новизны гипотез?",
        "Как ролевая специализация агентов влияет на качество коллективных решений?",
        "Каким образом параметр temperature влияет на разнообразие генерируемых гипотез?",
        "Как интегрировать внешние источники знаний в цикл верификации LLM?",
        "Какие метрики наиболее информативны для оценки многоагентных систем?",
        "Как балансировать между скоростью и качеством верификации гипотез?",
        "Какую роль играет память агентов в сохранении контекста при многошаговом рассуждении?"
    ],
    "complex": [
        "Как синергия RAG, Chain-of-Thought и многоагентной архитектуры влияет на качество аналитического гипотезообразования?",
        "Какие принципы проектирования агентских систем обеспечивают наилучшую масштабируемость при росте корпуса знаний?",
        "Как кросс-доменные запросы влияют на надёжность верификации гипотез в системах с ограниченным корпусом?",
        "Каков оптимальный компромисс между детализацией промптов агентов и вычислительными затратами?",
        "Как оценить научную новизну автоматически сгенерированных гипотез без экспертной разметки?",
        "Каким образом иерархическая оркестровка агентов соотносится с децентрализованными архитектурами по качеству итерационного уточнения гипотез?",
        "Как включение механизмов самооценки агентов влияет на calibration confidence_score?",
        "Каковы архитектурные решения, позволяющие снизить латентность многоагентного цикла без потери качества верификации?",
        "Как зависимость от одной языковой модели для всех агентов ограничивает разнообразие генерируемых гипотез?",
        "Как формальная постановка задачи гипотезообразования соотносится с существующими бенчмарками научного рассуждения?"
    ]
}

# ── Phase 1: zero-shot generation ─────────────────────────────────────────────

SYSTEM_GEN = (
    "You are a research analyst. Your only task is to generate analytical hypotheses "
    "based on your knowledge. Do NOT search any database. Do NOT calculate scores. "
    "Return ONLY a JSON array of 3-5 objects, each with exactly two fields: "
    "\"id\" (string, e.g. \"h1\") and \"statement\" (string, one clear sentence). "
    "No explanations, no markdown, just the JSON array."
)

def generate_hypotheses_zeroshot(query: str) -> list[dict]:
    """Phase 1: pure LLM call, no tools, no formula knowledge."""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_GEN},
            {"role": "user", "content": f"Query: {query}"}
        ],
        temperature=0.7,
        max_tokens=600,
    )
    raw = resp.choices[0].message.content.strip()

    # strip markdown fences if present
    raw = re.sub(r"^```(?:json)?", "", raw, flags=re.MULTILINE).strip()
    raw = re.sub(r"```$", "", raw, flags=re.MULTILINE).strip()

    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return [{"id": str(h.get("id", f"h{i+1}")),
                     "statement": str(h.get("statement", ""))}
                    for i, h in enumerate(data) if h.get("statement")]
    except json.JSONDecodeError:
        # fallback: extract lines that look like hypotheses
        lines = [l.strip().lstrip("-•*0123456789. ") for l in raw.split("\n")
                 if len(l.strip()) > 30]
        return [{"id": f"h{i+1}", "statement": s} for i, s in enumerate(lines[:5])]
    return []


# ── Phase 2: identical external verification ───────────────────────────────────

def _search(query: str, alpha: float) -> list[dict]:
    """Wrapper: call the same hybrid_search tool used by MAS, but directly."""
    # hybrid_search is a crewai @tool, call its underlying function via .run()
    # or just replicate the logic from qdrant_tools directly
    from qdrant_client import QdrantClient
    from qdrant_client.models import SearchRequest, SparseVector, NamedSparseVector, NamedVector
    from src.tools.qdrant_tools import _get_embedding, _sparse_vector
    from src.config import QDRANT_URL, COLLECTION_NAME, TOP_K

    qdrant = QdrantClient(url=QDRANT_URL)
    embedding = _get_embedding(query)
    sparse = _sparse_vector(query)

    results = qdrant.search_batch(
        collection_name=COLLECTION_NAME,
        requests=[
            SearchRequest(vector=NamedVector(name="", vector=embedding),
                          limit=TOP_K, with_payload=True),
            SearchRequest(vector=NamedSparseVector(
                              name="text",
                              vector=SparseVector(**sparse)),
                          limit=TOP_K, with_payload=True),
        ]
    )
    dense_r, sparse_r = results[0], results[1]
    scores, payloads = {}, {}
    for rank, r in enumerate(dense_r):
        cid = r.payload["chunk_id"]
        scores[cid] = scores.get(cid, 0) + alpha * (1 / (rank + 1))
        payloads[cid] = r.payload
    for rank, r in enumerate(sparse_r):
        cid = r.payload["chunk_id"]
        scores[cid] = scores.get(cid, 0) + (1 - alpha) * (1 / (rank + 1))
        if cid not in payloads:
            payloads[cid] = r.payload

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:TOP_K]
    return [{"chunk_id": cid, "score": round(sc, 4),
             "content": payloads[cid].get("content", "")[:300]}
            for cid, sc in ranked if cid in payloads]


def _llm_count_relevant(statement: str, chunks: list[dict], mode: str) -> int:
    """
    Ask LLM to count how many chunks genuinely support or refute the hypothesis.
    This mirrors what MAS Verification Agent does: it reads chunks and applies
    semantic judgment, not mechanical len(results).
    mode = 'support' or 'refute'
    """
    excerpts = "\n".join(
        f"[{i+1}] {c['content'][:200]}" for i, c in enumerate(chunks[:8])
    )
    direction = "SUPPORT (confirm as true)" if mode == "support" else "REFUTE (contradict or limit)"
    prompt = (
        f"Hypothesis: \"{statement}\"\n\n"
        f"Retrieved text chunks:\n{excerpts}\n\n"
        f"How many of these chunks genuinely {direction} the hypothesis? "
        f"Count only chunks with clear, direct relevance. "
        f"Reply with a single integer between 0 and {len(chunks)}."
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=10,
    )
    raw = resp.choices[0].message.content.strip()
    # extract first integer found
    m = re.search(r"\d+", raw)
    count = int(m.group()) if m else 0
    return min(count, len(chunks))


def verify_hypothesis_external(statement: str) -> dict:
    """
    Phase 2: identical verification applied externally to both systems.

    Mirrors MAS Verification Agent behaviour:
      1. LLM reformulates two search queries (no formula knowledge)
      2. hybrid_search retrieves candidates
      3. LLM judges how many chunks genuinely support / refute  ← key fix
      4. Formula applied to LLM-judged counts, same as MAS
    """
    reformulate_prompt = (
        f"Hypothesis: \"{statement}\"\n\n"
        "Produce two short search queries (in the same language as the hypothesis):\n"
        "1. A query that would find SUPPORTING evidence (phrase the hypothesis as true)\n"
        "2. A query that would find REFUTING evidence (phrase the opposite/limitation)\n\n"
        "Return ONLY a JSON object: {\"support_query\": \"...\", \"refute_query\": \"...\"}"
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": reformulate_prompt}],
        temperature=0.1,
        max_tokens=150,
    )
    raw = resp.choices[0].message.content.strip()
    raw = re.sub(r"^```(?:json)?", "", raw, flags=re.MULTILINE).strip()
    raw = re.sub(r"```$", "", raw, flags=re.MULTILINE).strip()

    try:
        queries = json.loads(raw)
        q_pos = queries.get("support_query", statement)
        q_neg = queries.get("refute_query", f"problems with: {statement}")
    except json.JSONDecodeError:
        q_pos = statement
        q_neg = f"limitations and counterarguments: {statement}"

    raw_supporting = _search(q_pos, alpha=0.7)
    raw_refuting   = _search(q_neg, alpha=0.5)

    # LLM judges relevance — same as MAS agent does internally
    s = _llm_count_relevant(statement, raw_supporting, mode="support")
    r = _llm_count_relevant(statement, raw_refuting,   mode="refute")

    score = round(s / (s + LAMBDA_PENALTY * r) if (s + r) > 0 else 0.0, 4)

    if score >= CONFIRMED_THRESHOLD:
        status = "confirmed"
    elif score >= UNCERTAIN_THRESHOLD:
        status = "uncertain"
    else:
        status = "rejected"

    return {
        "statement": statement,
        "support_query": q_pos,
        "refute_query": q_neg,
        "supporting_count": s,
        "refuting_count": r,
        "confidence_score": score,
        "status": status,
    }


# ── Evaluation loop ────────────────────────────────────────────────────────────

def run_fair_baseline(query: str) -> dict:
    t0 = time.time()

    # Phase 1
    hypotheses = generate_hypotheses_zeroshot(query)

    # Phase 2: verify each hypothesis with the external pipeline
    verified = []
    for h in hypotheses:
        v = verify_hypothesis_external(h["statement"])
        v["id"] = h["id"]
        verified.append(v)

    confirmed  = [v for v in verified if v["status"] == "confirmed"]
    uncertain  = [v for v in verified if v["status"] == "uncertain"]
    rejected   = [v for v in verified if v["status"] == "rejected"]
    total      = len(verified)
    conf_rate  = round(len(confirmed) / total, 3) if total else 0.0
    avg_conf   = round(sum(v["confidence_score"] for v in confirmed) / len(confirmed), 3) \
                 if confirmed else 0.0

    return {
        "query": query,
        "hypotheses_raw": hypotheses,
        "verified": verified,
        "confirmed": confirmed,
        "uncertain": uncertain,
        "rejected": rejected,
        "total_hypotheses": total,
        "confirmation_rate": conf_rate,
        "avg_confidence_confirmed": avg_conf,
        "duration_s": round(time.time() - t0, 1),
    }


def evaluate_fair_baseline():
    out_dir = Path("./results/baseline_fair")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for level, queries in TEST_QUERIES.items():
        for i, query in enumerate(queries):
            tag = f"[{level.upper()} {i+1}/10]"
            print(f"\n{tag} {query[:65]}...")
            try:
                result = run_fair_baseline(query)
                fname = out_dir / f"{level}_{i+1:02d}.json"
                with open(fname, "w", encoding="utf-8") as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)

                row = {
                    "query":                   query,
                    "level":                   level,
                    "total_hypotheses":        result["total_hypotheses"],
                    "confirmed":               len(result["confirmed"]),
                    "uncertain":               len(result["uncertain"]),
                    "rejected":                len(result["rejected"]),
                    "confirmation_rate":       result["confirmation_rate"],
                    "avg_confidence_confirmed": result["avg_confidence_confirmed"],
                    "duration_s":              result["duration_s"],
                    "status":                  "ok",
                }
                summary_rows.append(row)
                print(f"  hyp={result['total_hypotheses']}  "
                      f"conf={len(result['confirmed'])}  "
                      f"unc={len(result['uncertain'])}  "
                      f"rej={len(result['rejected'])}  "
                      f"rate={result['confirmation_rate']:.3f}  "
                      f"{result['duration_s']:.1f}s")

            except Exception as e:
                print(f"  ERROR: {e}")
                summary_rows.append({
                    "query": query, "level": level, "status": f"error: {e}",
                    "total_hypotheses": 0, "confirmed": 0, "uncertain": 0,
                    "rejected": 0, "confirmation_rate": 0,
                    "avg_confidence_confirmed": 0, "duration_s": 0,
                })

    csv_path = Path("./results/baseline_fair_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    # ── Print comparison ────────────────────────────────────────────────────
    ok = [r for r in summary_rows if r["status"] == "ok"]
    print(f"\n{'='*60}")
    print("FAIR BASELINE RESULTS")
    print('='*60)
    if ok:
        avg_cr   = sum(r["confirmation_rate"] for r in ok) / len(ok)
        avg_hyp  = sum(r["total_hypotheses"]  for r in ok) / len(ok)
        avg_dur  = sum(r["duration_s"]         for r in ok) / len(ok)
        ok_count = sum(1 for r in ok if r["total_hypotheses"] > 0)
        print(f"Successful runs:        {len(ok)}/30")
        print(f"Runs with hypotheses:   {ok_count}/30  "
              f"(baseline had 15/30 with 0 hypotheses)")
        print(f"Avg hypotheses/query:   {avg_hyp:.1f}")
        print(f"Avg confirmation_rate:  {avg_cr:.3f}")
        print(f"Avg duration:           {avg_dur:.1f}s")
        print()
        print("Per-level breakdown:")
        for lvl in ["simple", "medium", "complex"]:
            lr = [r for r in ok if r["level"] == lvl]
            cr = sum(r["confirmation_rate"] for r in lr) / len(lr) if lr else 0
            print(f"  {lvl:<8}: avg confirmation_rate = {cr:.3f}")

    print(f"\nSaved: {csv_path}")

    # ── Load MAS results for side-by-side comparison ───────────────────────
    mas_path = Path("./results/summary.csv")
    if mas_path.exists():
        import csv as _csv
        with open(mas_path, encoding="utf-8") as f:
            mas_rows = list(_csv.DictReader(f))
        mas_ok  = [r for r in mas_rows if r.get("status") == "ok"]
        mas_avg = sum(float(r["confirmation_rate"]) for r in mas_ok) / len(mas_ok)
        print(f"\n{'='*60}")
        print("COMPARISON (same verification formula applied to both)")
        print('='*60)
        print(f"{'Metric':<35} {'MAS':>8} {'Fair Baseline':>14}")
        print(f"{'-'*60}")
        if ok:
            fair_avg = sum(r["confirmation_rate"] for r in ok) / len(ok)
            fair_hyp = sum(r["total_hypotheses"] for r in ok) / len(ok)
            mas_hyp  = sum(float(r["total_hypotheses"]) for r in mas_ok) / len(mas_ok)
            mas_runs_with_hyp = sum(1 for r in mas_ok if int(r["total_hypotheses"]) > 0)
            fair_runs_with_hyp= sum(1 for r in ok if r["total_hypotheses"] > 0)
            print(f"{'Avg confirmation_rate':<35} {mas_avg:>8.3f} {fair_avg:>14.3f}")
            print(f"{'Avg hypotheses/query':<35} {mas_hyp:>8.1f} {fair_hyp:>14.1f}")
            print(f"{'Runs with hypotheses':<35} {mas_runs_with_hyp:>8}/30 {fair_runs_with_hyp:>11}/30")
            delta = mas_avg - fair_avg
            print(f"\nMAS advantage: +{delta:.3f} ({delta/fair_avg*100:+.1f}%)")


if __name__ == "__main__":
    evaluate_fair_baseline()
