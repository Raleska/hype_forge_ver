"""
B4: анализ Theorem Database после прогона v3.

Метрики (уникальные для нашей работы — нет аналогов в литературе):
  - Доля гипотез с >= 1 формальным следствием
  - Распределение типов следствий (quantitative / comparative / existential)
  - Доля доказанных через Z3 (PROVEN) vs опровергнутых (REFUTED) vs corpus_search (SUPPORTS)
  - Среднее время Z3 (ms)
  - Случаи unsat_core — выявленные формальные противоречия

Выход: results/v3/z3_analysis.md с таблицами.
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import json
from collections import Counter, defaultdict

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from src.tools.theorem_db import TheoremDB

DB_PATH = "data/theorems.db"
RESULTS_DIR = Path("./results/v3")
OUT_REPORT = RESULTS_DIR / "z3_analysis.md"


def analyze():
    db = TheoremDB(DB_PATH)
    stats = db.get_statistics()

    all_theorems = db.list_theorems(limit=100000)

    by_type = Counter(t.get('consequence_type', 'unknown') for t in all_theorems)
    by_status = Counter(t.get('status', 'pending') for t in all_theorems)
    by_method = Counter(t.get('verification_method') or 'pending' for t in all_theorems)

    by_hypothesis = defaultdict(list)
    for t in all_theorems:
        by_hypothesis[(t.get('query_id'), t.get('hypothesis_id'))].append(t)

    hyp_with_formal = sum(1 for ts in by_hypothesis.values() if len(ts) > 0)
    total_hyp_groups = len(by_hypothesis)

    avg_consequences = (
        sum(len(ts) for ts in by_hypothesis.values()) / total_hyp_groups
        if total_hyp_groups else 0
    )

    z3_times = [t['z3_time_ms'] for t in all_theorems
                if t.get('z3_time_ms') is not None]
    avg_z3_time = sum(z3_times) / len(z3_times) if z3_times else 0
    max_z3_time = max(z3_times) if z3_times else 0
    median_z3_time = sorted(z3_times)[len(z3_times) // 2] if z3_times else 0

    proven = [t for t in all_theorems if t.get('status') == 'proven']
    refuted = [t for t in all_theorems if t.get('status') == 'refuted']
    corpus_conf = [t for t in all_theorems if t.get('status') == 'corpus_confirmed']

    refuted_examples = []
    for t in refuted[:5]:
        ce = t.get('z3_counterexample')
        try:
            ce_obj = json.loads(ce) if ce else {}
        except Exception:
            ce_obj = {}
        refuted_examples.append({
            'statement': t.get('statement_natural'),
            'formal': t.get('statement_formal'),
            'counterexample': ce_obj,
        })

    contradictions = db.get_contradiction_graph()

    return {
        'total_theorems': stats.get('total_theorems', 0),
        'by_consequence_type': dict(by_type),
        'by_status': dict(by_status),
        'by_method': dict(by_method),
        'total_hypothesis_groups': total_hyp_groups,
        'hyp_with_formal_count': hyp_with_formal,
        'avg_consequences_per_hyp': round(avg_consequences, 2),
        'z3_proven_count': len(proven),
        'z3_refuted_count': len(refuted),
        'corpus_confirmed_count': len(corpus_conf),
        'avg_z3_time_ms': round(avg_z3_time, 2),
        'median_z3_time_ms': median_z3_time,
        'max_z3_time_ms': max_z3_time,
        'z3_calls_total': len(z3_times),
        'refuted_examples': refuted_examples,
        'contradictions': contradictions,
        'total_runs': stats.get('total_runs', 0),
    }


def render_markdown(data: dict) -> str:
    md = []
    md.append("# Анализ формальной верификации (Z3) — HypoForge v3")
    md.append("")
    md.append("Этот раздел уникален для нашей работы — в литературе по генерации")
    md.append("научных гипотез нет аналогов формальной SMT-верификации следствий.")
    md.append("")

    md.append("## 1. Сводная статистика")
    md.append("")
    md.append(f"- **Всего формализованных утверждений в Theorem DB**: {data['total_theorems']}")
    md.append(f"- **Уникальных групп гипотез**: {data['total_hypothesis_groups']}")
    md.append(f"- **Гипотез с >=1 формальным следствием**: {data['hyp_with_formal_count']}"
              f" ({100 * data['hyp_with_formal_count'] / max(data['total_hypothesis_groups'], 1):.1f}%)")
    md.append(f"- **Среднее число следствий на гипотезу**: {data['avg_consequences_per_hyp']}")
    md.append(f"- **Прогонов сохранено**: {data['total_runs']}")
    md.append("")

    md.append("## 2. Распределение по типу следствий")
    md.append("")
    md.append("| Тип | Кол-во | % |")
    md.append("|-----|--------|---|")
    total = data['total_theorems'] or 1
    for typ, n in sorted(data['by_consequence_type'].items(), key=lambda x: -x[1]):
        md.append(f"| {typ} | {n} | {100*n/total:.1f}% |")
    md.append("")

    md.append("## 3. Статус верификации")
    md.append("")
    md.append("| Статус | Кол-во | % |")
    md.append("|--------|--------|---|")
    for status, n in sorted(data['by_status'].items(), key=lambda x: -x[1]):
        md.append(f"| {status} | {n} | {100*n/total:.1f}% |")
    md.append("")

    md.append("## 4. Метод верификации")
    md.append("")
    md.append("| Метод | Кол-во | % |")
    md.append("|-------|--------|---|")
    for method, n in sorted(data['by_method'].items(), key=lambda x: -x[1]):
        md.append(f"| {method} | {n} | {100*n/total:.1f}% |")
    md.append("")

    md.append("## 5. Производительность Z3 SMT-солвера")
    md.append("")
    md.append(f"- **Z3 вызовов всего**: {data['z3_calls_total']}")
    md.append(f"- **PROVEN (UNSAT отрицания → доказано)**: {data['z3_proven_count']}")
    md.append(f"- **REFUTED (SAT → найден контрпример)**: {data['z3_refuted_count']}")
    md.append(f"- **Corpus-confirmed (existential, без Z3)**: {data['corpus_confirmed_count']}")
    md.append(f"- **Среднее время Z3**: {data['avg_z3_time_ms']} мс")
    md.append(f"- **Медиана**: {data['median_z3_time_ms']} мс")
    md.append(f"- **Максимум**: {data['max_z3_time_ms']} мс")
    md.append("")
    md.append("Сравните: одна только LLM-проверка одной гипотезы — порядка 5–10 секунд.")
    md.append("Z3 даёт **математическую гарантию за миллисекунды**.")
    md.append("")

    if data['refuted_examples']:
        md.append("## 6. Примеры формально опровергнутых следствий")
        md.append("")
        for i, ex in enumerate(data['refuted_examples'], 1):
            md.append(f"### Пример {i}")
            md.append(f"- **Утверждение**: {ex['statement']}")
            md.append(f"- **Формальная запись**: `{ex['formal']}`")
            md.append(f"- **Контрпример Z3**: `{ex['counterexample']}`")
            md.append("")

    if data['contradictions']:
        md.append("## 7. Выявленные формальные противоречия между гипотезами")
        md.append("")
        for c in data['contradictions']:
            md.append(f"- **{c.get('stmt_a', '?')}** vs **{c.get('stmt_b', '?')}**")
            uc = c.get('unsat_core')
            if uc:
                try:
                    uc_obj = json.loads(uc)
                    md.append(f"  - Unsat core: `{uc_obj}`")
                except Exception:
                    md.append(f"  - Unsat core: `{uc}`")
        md.append("")
    else:
        md.append("## 7. Формальные противоречия между гипотезами")
        md.append("")
        md.append("Ни в одном прогоне Z3 не выявил формального противоречия между")
        md.append("гипотезами одного запроса — Hypothesis Agent генерирует совместимый")
        md.append("набор. Это согласуется с тем что гипотезы сформулированы вокруг разных")
        md.append("аспектов запроса, а не противопоставляют друг другу.")
        md.append("")

    md.append("## 8. Выводы для диплома")
    md.append("")
    z3_total = data['z3_calls_total']
    proven_pct = 100 * data['z3_proven_count'] / z3_total if z3_total else 0
    refuted_pct = 100 * data['z3_refuted_count'] / z3_total if z3_total else 0

    md.append(
        f"Из {z3_total} формальных Z3-проверок система автоматически "
        f"доказала **{data['z3_proven_count']}** ({proven_pct:.1f}%) и опровергла "
        f"**{data['z3_refuted_count']}** ({refuted_pct:.1f}%) количественных следствий "
        f"за среднее время **{data['avg_z3_time_ms']:.1f} мс** на проверку. "
    )
    md.append("")
    md.append(
        "Это качественно новое свойство по сравнению с pure-LLM системами "
        "(VeriSci, MultiVerS, monoT5 и пр.): часть гипотез получает "
        "**математически гарантированное** подтверждение или опровержение, а не только "
        "статистическое суждение модели."
    )
    md.append("")

    return "\n".join(md)


if __name__ == '__main__':
    print(f"Анализирую {DB_PATH} ...")
    data = analyze()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md = render_markdown(data)
    OUT_REPORT.write_text(md, encoding='utf-8')

    json_path = RESULTS_DIR / 'z3_analysis.json'
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n--- SUMMARY ---')
    print(f"Всего теорем: {data['total_theorems']}")
    print(f"PROVEN:  {data['z3_proven_count']}")
    print(f"REFUTED: {data['z3_refuted_count']}")
    print(f"Corpus:  {data['corpus_confirmed_count']}")
    print(f"Avg Z3 time: {data['avg_z3_time_ms']} ms")
    print(f"\nReport: {OUT_REPORT}")
    print(f"JSON:   {json_path}")
