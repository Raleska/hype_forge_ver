"""
B1: прогон HypoForge v3 на тех же 30 запросах что v2.
Дополнительно к метрикам v2 фиксирует:
  - z3_proofs / z3_refutations  — количество формально доказанных/опровергнутых следствий
  - z3_consistent / unsat_core — совместность гипотез между собой
  - formalizability_score / avg
  - duration_v3 vs duration_v2

Результаты:
  results/v3/{level}_{i:02d}.json — полные отчёты
  results/v3/v3_summary.csv      — таблица 30 строк
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import json
import time
import csv
import signal
import threading
import os

# Полностью отключаем feedback loop для бенчмарка — ускоряем
os.environ['MAX_FEEDBACK_ITERATIONS'] = '0'

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from src.pipeline.crew_v3 import run_analysis_v3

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

OUT_DIR = Path("./results/v3")
DB_PATH = "data/theorems.db"


def _confidence_avg(hypotheses):
    if not hypotheses:
        return 0.0
    return sum(h.get('confidence_score', 0) for h in hypotheses) / len(hypotheses)


def _run_with_timeout(query, stem, db_path, timeout_s=300):
    """Запускает run_analysis_v3 в отдельном потоке с timeout."""
    result = {'report': None, 'error': None}

    def target():
        try:
            result['report'] = run_analysis_v3(
                query=query, trace_stem=stem,
                trace_dir=str(OUT_DIR), db_path=db_path,
            )
        except Exception as e:
            result['error'] = str(e)

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(timeout=timeout_s)
    if th.is_alive():
        result['error'] = f'TIMEOUT after {timeout_s}s'
    return result


def evaluate_all(skip_existing: bool = False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for level, queries in TEST_QUERIES.items():
        for i, query in enumerate(queries):
            n = i + 1
            stem = f"v3_{level}_{n:02d}"
            json_path = OUT_DIR / f"{level}_{n:02d}.json"

            if skip_existing and json_path.exists():
                with open(json_path, encoding='utf-8') as f:
                    report = json.load(f)
                print(f"[SKIP] {level} {n} — exists")
            else:
                print(f"\n[{level.upper()} {n}/10] {query[:70]}...")
                start = time.time()
                r = _run_with_timeout(query, stem, DB_PATH, timeout_s=240)
                duration = round(time.time() - start, 1)
                if r['error']:
                    print(f"  ERROR after {duration}s: {r['error']}")
                    rows.append({
                        'query': query, 'level': level, 'n': n,
                        'status': 'error', 'error': r['error'], 'duration_s': duration,
                    })
                    continue
                report = r['report']
                if not report:
                    print(f"  ERROR: empty report")
                    continue
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(report, f, ensure_ascii=False, indent=2)

            confirmed = report.get('confirmed_hypotheses', []) or []
            uncertain = report.get('uncertain_hypotheses', []) or []
            rejected  = report.get('rejected_hypotheses', []) or []
            total = len(confirmed) + len(uncertain) + len(rejected)

            z3_data = report.get('z3_verification', {}) or {}
            cons_data = report.get('z3_consistency', {}) or {}
            meta = report.get('execution_metadata', {}) or {}

            row = {
                'query': query,
                'level': level,
                'n': n,
                'status': 'ok',
                'duration_s': meta.get('duration_seconds', 0),
                'feedback_iterations': meta.get('feedback_iterations', 0),
                'total_hypotheses': total,
                'confirmed': len(confirmed),
                'uncertain': len(uncertain),
                'rejected': len(rejected),
                'confirmation_rate': round(len(confirmed) / total, 3) if total else 0,
                'avg_conf_confirmed': round(_confidence_avg(confirmed), 3),
                'avg_conf_uncertain': round(_confidence_avg(uncertain), 3),
                'avg_conf_all': round(
                    _confidence_avg(confirmed + uncertain + rejected), 3),
                'z3_proofs': z3_data.get('z3_proofs', 0),
                'z3_refutations': z3_data.get('z3_refutations', 0),
                'z3_consistent': cons_data.get('consistent'),
                'z3_consistency_checked': cons_data.get('z3_consistency_checked', False),
                'z3_formulas_count': cons_data.get('formulas_count', 0),
            }
            rows.append(row)

            print(
                f"  → confirmed={len(confirmed)}, z3_proofs={row['z3_proofs']}, "
                f"refut={row['z3_refutations']}, consist={row['z3_consistent']}, "
                f"dur={row['duration_s']}s"
            )

    csv_path = OUT_DIR / 'v3_summary.csv'
    if rows:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved: {csv_path}")

    return rows


def print_summary(rows):
    if not rows:
        print('No rows to summarize')
        return

    by_level = {}
    for r in rows:
        if r.get('status') != 'ok':
            continue
        by_level.setdefault(r['level'], []).append(r)

    print('\n' + '=' * 70)
    print('HypoForge v3: 30-query summary')
    print('=' * 70)

    for level in ['simple', 'medium', 'complex']:
        L = by_level.get(level, [])
        if not L:
            continue
        n = len(L)
        avg_conf  = sum(r['avg_conf_all'] for r in L) / n
        avg_dur   = sum(r['duration_s'] for r in L) / n
        sum_conf  = sum(r['confirmed'] for r in L)
        sum_unc   = sum(r['uncertain'] for r in L)
        sum_rej   = sum(r['rejected'] for r in L)
        sum_proof = sum(r['z3_proofs'] for r in L)
        sum_ref   = sum(r['z3_refutations'] for r in L)
        sum_form  = sum(r['z3_formulas_count'] for r in L)
        n_consist = sum(1 for r in L if r['z3_consistent'] is True)
        n_inconst = sum(1 for r in L if r['z3_consistent'] is False)

        print(
            f'\n{level.upper():8} (n={n}): avg_conf={avg_conf:.3f}, dur={avg_dur:.0f}s'
            f' | confirmed/uncertain/rejected = {sum_conf}/{sum_unc}/{sum_rej}'
            f'\n         Z3: formulas={sum_form}, proven={sum_proof}, refuted={sum_ref}'
            f' | consistent={n_consist}, inconsistent={n_inconst}'
        )

    total_proofs = sum(r['z3_proofs'] for r in rows if r.get('status') == 'ok')
    total_refs   = sum(r['z3_refutations'] for r in rows if r.get('status') == 'ok')
    total_form   = sum(r['z3_formulas_count'] for r in rows if r.get('status') == 'ok')

    print('\n' + '-' * 70)
    print(
        f'TOTAL Z3 PROVEN={total_proofs}  REFUTED={total_refs}  '
        f'(of {total_form} formal statements with Z3 formulas)'
    )
    print('=' * 70)


if __name__ == '__main__':
    skip = '--skip-existing' in sys.argv
    rows = evaluate_all(skip_existing=skip)
    print_summary(rows)
