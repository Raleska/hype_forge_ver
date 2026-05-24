import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import time
import csv
from src.pipeline.crew_v2 import run_analysis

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


def evaluate_all():
    results = []
    Path("./results").mkdir(exist_ok=True)

    for level, queries in TEST_QUERIES.items():
        for i, query in enumerate(queries):
            print(f"\n[{level.upper()} {i+1}/10] {query[:60]}...")

            trace_stem = f"{level}_{i+1:02d}"
            start = time.time()
            try:
                report = run_analysis(query, trace_stem=trace_stem, trace_dir="./results")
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
                    "feedback_iterations": report.get("execution_metadata", {}).get("feedback_iterations", 0),
                    "status": "ok"
                })

                fname = f"./results/{level}_{i+1:02d}.json"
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

    with open("./results/summary.csv", "w", newline="", encoding="utf-8") as f:
        if results:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    print("\n" + "="*60)
    print("ИТОГИ ЭКСПЕРИМЕНТА")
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
    evaluate_all()
