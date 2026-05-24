import sys
import os
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
os.environ["OTEL_SDK_DISABLED"] = "true"

import json
import time
import csv
from pathlib import Path
from datetime import datetime

from crewai import Agent, Task, Crew, Process, LLM

from src.tools.qdrant_tools import semantic_search, hybrid_search
from src.config import LLM_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL, LAMBDA_PENALTY, CONFIRMED_THRESHOLD, UNCERTAIN_THRESHOLD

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


def _parse_result(result) -> dict:
    if not isinstance(result, str):
        if hasattr(result, 'raw'):
            result = result.raw
        else:
            return result if isinstance(result, dict) else {"raw_output": str(result)}
    result = result.strip()
    if result.startswith("```"):
        parts = result.split("```")
        result = parts[1]
        if result.startswith("json"):
            result = result[4:]
    try:
        return json.loads(result)
    except json.JSONDecodeError:
        return {"raw_output": result}


def run_baseline(query: str) -> dict:
    start_time = datetime.now()

    llm = LLM(
        model=LLM_MODEL,
        temperature=0.5,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL
    )

    agent = Agent(
        role="Универсальный аналитик-исследователь",
        goal="Самостоятельно найти релевантные документы, сформулировать гипотезы, верифицировать их и создать итоговый отчёт.",
        backstory=(
            "Вы — универсальный аналитик, который выполняет весь цикл исследования в одиночку: "
            "поиск данных, генерация гипотез, их верификация и финальный отчёт. "
            "Алгоритм работы:\n"
            "1. Выполни hybrid_search по запросу для получения контекста\n"
            "2. Сформулируй 3-5 гипотез на основе найденных фрагментов\n"
            "3. Для каждой гипотезы выполни ещё один hybrid_search для верификации\n"
            f"4. Вычисли confidence_score = |S| / (|S| + {LAMBDA_PENALTY} * |R|)\n"
            f"5. Статусы: confirmed >= {CONFIRMED_THRESHOLD}, uncertain >= 0.45, rejected < 0.45\n"
            "6. Верни строгий JSON с полями: query, confirmed_hypotheses, uncertain_hypotheses, "
            "rejected_hypotheses, summary, metadata\n"
            "Каждая гипотеза содержит: id, statement, confidence_score, justification."
        ),
        tools=[semantic_search, hybrid_search],
        llm=llm,
        verbose=True,
        max_iter=8,
        memory=False
    )

    task = Task(
        description=(
            f"Аналитический запрос: '{query}'\n\n"
            "Выполни полный цикл: поиск → гипотезы → верификация → отчёт.\n"
            "Верни строгий JSON-отчёт с полями:\n"
            "- query (строка)\n"
            "- confirmed_hypotheses (список с id, statement, confidence_score, justification)\n"
            "- uncertain_hypotheses (аналогично)\n"
            "- rejected_hypotheses (список с id, statement, rejection_reason)\n"
            "- summary (3-5 предложений)\n"
            "- metadata (total_hypotheses, confirmed_count, timestamp)"
        ),
        expected_output=(
            "JSON-объект: query, confirmed_hypotheses, uncertain_hypotheses, "
            "rejected_hypotheses, summary, metadata"
        ),
        agent=agent
    )

    crew = Crew(
        agents=[agent],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
        memory=False
    )

    result = crew.kickoff(inputs={"query": query})
    report = _parse_result(result)

    duration = (datetime.now() - start_time).total_seconds()
    if isinstance(report, dict):
        report["execution_metadata"] = {
            "query": query,
            "duration_seconds": round(duration, 1),
            "mode": "baseline_single_agent",
            "timestamp": start_time.isoformat()
        }
    return report


def evaluate_baseline():
    results = []
    Path("./results/baseline").mkdir(parents=True, exist_ok=True)

    for level, queries in TEST_QUERIES.items():
        for i, query in enumerate(queries):
            print(f"\n[{level.upper()} {i+1}/10] {query[:60]}...")

            start = time.time()
            try:
                report = run_baseline(query)
                duration = round(time.time() - start, 1)

                confirmed = report.get("confirmed_hypotheses", [])
                uncertain = report.get("uncertain_hypotheses", [])
                rejected = report.get("rejected_hypotheses", [])
                total = len(confirmed) + len(uncertain) + len(rejected)
                confirmation_rate = len(confirmed) / total if total > 0 else 0

                avg_confidence = 0
                if confirmed:
                    avg_confidence = sum(
                        h.get("confidence_score", 0) for h in confirmed
                    ) / len(confirmed)

                results.append({
                    "query": query,
                    "level": level,
                    "duration_s": duration,
                    "total_hypotheses": total,
                    "confirmed": len(confirmed),
                    "uncertain": len(uncertain),
                    "rejected": len(rejected),
                    "confirmation_rate": round(confirmation_rate, 3),
                    "avg_confidence_confirmed": round(avg_confidence, 3),
                    "status": "ok"
                })

                fname = f"./results/baseline/{level}_{i+1:02d}.json"
                with open(fname, "w", encoding="utf-8") as f:
                    json.dump(report, f, ensure_ascii=False, indent=2)

            except Exception as e:
                duration = round(time.time() - start, 1)
                print(f"ОШИБКА: {e}")
                results.append({
                    "query": query,
                    "level": level,
                    "duration_s": duration,
                    "status": f"error: {e}"
                })

    with open("./results/baseline_summary.csv", "w", newline="", encoding="utf-8") as f:
        if results:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    print("\n" + "="*60)
    print("ИТОГИ BASELINE")
    print("="*60)
    ok = [r for r in results if r.get("status") == "ok"]
    if ok:
        avg_dur = sum(r["duration_s"] for r in ok) / len(ok)
        avg_cr = sum(r["confirmation_rate"] for r in ok) / len(ok)
        print(f"Успешных запросов: {len(ok)}/30")
        print(f"Среднее время: {avg_dur:.1f}с")
        print(f"Средний confirmation_rate: {avg_cr:.3f}")

    return results


if __name__ == "__main__":
    evaluate_baseline()
