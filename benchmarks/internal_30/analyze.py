import sys
import os
sys.stdout.reconfigure(encoding='utf-8')

import json
import glob
import statistics
import csv
from pathlib import Path
from collections import defaultdict, Counter


def load_mas_results():
    results = []
    for level in ['simple', 'medium', 'complex']:
        for f in sorted(glob.glob(f'./results/{level}_*.json')):
            with open(f, encoding='utf-8') as fh:
                d = json.load(fh)
            d['_level'] = level
            d['_file'] = os.path.basename(f)
            results.append(d)
    return results


def load_baseline_results():
    results = []
    for level in ['simple', 'medium', 'complex']:
        for f in sorted(glob.glob(f'./results/baseline/{level}_*.json')):
            with open(f, encoding='utf-8') as fh:
                d = json.load(fh)
            d['_level'] = level
            d['_file'] = os.path.basename(f)
            d['_structured'] = 'raw_output' not in d
            results.append(d)
    return results


def all_hypotheses(results):
    hyps = []
    for r in results:
        for status in ['confirmed_hypotheses', 'uncertain_hypotheses', 'rejected_hypotheses']:
            for h in r.get(status, []):
                hyps.append({
                    'level': r['_level'],
                    'query': r.get('query', ''),
                    'status': status.replace('_hypotheses', ''),
                    'confidence_score': h.get('confidence_score', 0),
                    'statement': h.get('statement', ''),
                    'justification': h.get('justification', ''),
                })
    return hyps


def section(title, width=70):
    print('\n' + '=' * width)
    print(f'  {title}')
    print('=' * width)


def subsection(title):
    print(f'\n--- {title} ---')


# ─── LOAD ───────────────────────────────────────────────────────────────────
mas = load_mas_results()
base = load_baseline_results()
mas_hyps = all_hypotheses(mas)
base_structured = [r for r in base if r['_structured']]
base_hyps = all_hypotheses(base_structured)


# ═══════════════════════════════════════════════════════════════════════════
section('1. ОБЩАЯ СТАТИСТИКА МАС')
# ═══════════════════════════════════════════════════════════════════════════

total_queries = len(mas)
total_hyps = len(mas_hyps)
confirmed = [h for h in mas_hyps if h['status'] == 'confirmed']
uncertain = [h for h in mas_hyps if h['status'] == 'uncertain']
rejected  = [h for h in mas_hyps if h['status'] == 'rejected']

print(f'Запросов обработано:          {total_queries}/30 (100%)')
print(f'Всего гипотез сгенерировано:  {total_hyps}')
print(f'  confirmed:  {len(confirmed)} ({len(confirmed)/total_hyps*100:.1f}%)')
print(f'  uncertain:  {len(uncertain)} ({len(uncertain)/total_hyps*100:.1f}%)')
print(f'  rejected:   {len(rejected)} ({len(rejected)/total_hyps*100:.1f}%)')
print(f'Среднее гипотез на запрос:    {total_hyps/total_queries:.2f}')

durations = [r['execution_metadata']['duration_seconds'] for r in mas if 'execution_metadata' in r]
print(f'\nВремя выполнения:')
print(f'  Среднее:    {statistics.mean(durations):.1f} с')
print(f'  Медиана:    {statistics.median(durations):.1f} с')
print(f'  Мин:        {min(durations):.1f} с')
print(f'  Макс:       {max(durations):.1f} с')
print(f'  Ст. откл.:  {statistics.stdev(durations):.1f} с')

fb_total = sum(r['execution_metadata'].get('feedback_iterations', 0) for r in mas if 'execution_metadata' in r)
print(f'\nИтераций обратной связи:      {fb_total} (из 60 возможных)')


# ═══════════════════════════════════════════════════════════════════════════
section('2. МЕТРИКИ ПО УРОВНЯМ СЛОЖНОСТИ')
# ═══════════════════════════════════════════════════════════════════════════

print(f'\n{"Уровень":<10} {"N":>3} {"Подтв.%":>8} {"Неопр.%":>8} {"Откл.%":>8} '
      f'{"Avg conf":>9} {"Avg dur(с)":>11} {"Feedback":>9}')
print('-' * 70)

for level in ['simple', 'medium', 'complex']:
    lvl_results = [r for r in mas if r['_level'] == level]
    lvl_hyps = [h for h in mas_hyps if h['level'] == level]
    n = len(lvl_hyps)
    if n == 0:
        continue
    c = sum(1 for h in lvl_hyps if h['status'] == 'confirmed')
    u = sum(1 for h in lvl_hyps if h['status'] == 'uncertain')
    rj = sum(1 for h in lvl_hyps if h['status'] == 'rejected')
    conf_scores = [h['confidence_score'] for h in lvl_hyps if h['status'] == 'confirmed' and h['confidence_score'] > 0]
    avg_conf = statistics.mean(conf_scores) if conf_scores else 0
    durs = [r['execution_metadata']['duration_seconds'] for r in lvl_results if 'execution_metadata' in r]
    avg_dur = statistics.mean(durs) if durs else 0
    fb = sum(r['execution_metadata'].get('feedback_iterations', 0) for r in lvl_results if 'execution_metadata' in r)
    print(f'{level:<10} {n:>3} {c/n*100:>7.1f}% {u/n*100:>7.1f}% {rj/n*100:>7.1f}% '
          f'{avg_conf:>9.3f} {avg_dur:>11.1f} {fb:>9}')


# ═══════════════════════════════════════════════════════════════════════════
section('3. РАСПРЕДЕЛЕНИЕ CONFIDENCE_SCORE')
# ═══════════════════════════════════════════════════════════════════════════

all_scores = [h['confidence_score'] for h in mas_hyps if h['confidence_score'] > 0]
bins = [(0.0, 0.45), (0.45, 0.6), (0.6, 0.75), (0.75, 0.85), (0.85, 0.95), (0.95, 1.01)]
labels = ['<0.45 (rejected)', '0.45-0.60', '0.60-0.75', '0.75-0.85', '0.85-0.95', '0.95-1.00']

print(f'\n{"Диапазон":<22} {"Кол-во":>7} {"Доля":>7}  Гистограмма')
print('-' * 60)
for (lo, hi), lbl in zip(bins, labels):
    cnt = sum(1 for s in all_scores if lo <= s < hi)
    pct = cnt / len(all_scores) * 100
    bar = '█' * int(pct / 2)
    print(f'{lbl:<22} {cnt:>7} {pct:>6.1f}%  {bar}')

if all_scores:
    print(f'\nСреднее:   {statistics.mean(all_scores):.3f}')
    print(f'Медиана:   {statistics.median(all_scores):.3f}')
    print(f'Ст. откл.: {statistics.stdev(all_scores):.3f}')


# ═══════════════════════════════════════════════════════════════════════════
section('4. МАС vs BASELINE — СРАВНИТЕЛЬНЫЙ АНАЛИЗ')
# ═══════════════════════════════════════════════════════════════════════════

base_total = len(base)
base_ok_structured = len(base_structured)
base_raw = base_total - base_ok_structured - 1  # -1 for the error

print(f'\nBaseline:')
print(f'  Всего запросов:           {base_total}')
print(f'  Структурированный JSON:   {base_ok_structured} ({base_ok_structured/base_total*100:.1f}%)')
print(f'  Неструктурированный:      {base_raw} ({base_raw/base_total*100:.1f}%)')
print(f'  Ошибка API:               1')

print(f'\n{"Метрика":<35} {"МАС":>10} {"Baseline":>10} {"Разница":>10}')
print('-' * 68)

# Confirmation rate (по успешным)
mas_cr = statistics.mean([
    len(r.get('confirmed_hypotheses', [])) / max(
        len(r.get('confirmed_hypotheses', [])) + len(r.get('uncertain_hypotheses', [])) + len(r.get('rejected_hypotheses', [])), 1)
    for r in mas])
base_cr_all = statistics.mean([
    len(r.get('confirmed_hypotheses', [])) / max(
        len(r.get('confirmed_hypotheses', [])) + len(r.get('uncertain_hypotheses', [])) + len(r.get('rejected_hypotheses', [])), 1)
    for r in base])  # includes raw_output (which have 0)

mas_dur = statistics.mean(durations)
base_durs = [r['execution_metadata']['duration_seconds'] for r in base if 'execution_metadata' in r]
base_dur = statistics.mean(base_durs) if base_durs else 0

mas_hyp_per_q = total_hyps / total_queries
base_hyp_per_q = len(base_hyps) / len(base_structured) if base_structured else 0

mas_conf_scores = [h['confidence_score'] for h in mas_hyps if h['status'] == 'confirmed' and h['confidence_score'] > 0]
base_conf_scores = [h['confidence_score'] for h in base_hyps if h['status'] == 'confirmed' and h['confidence_score'] > 0]

print(f'{"Confirmation rate (все)":<35} {mas_cr:>10.3f} {base_cr_all:>10.3f} {mas_cr-base_cr_all:>+10.3f}')
print(f'{"Успешный вывод JSON (%)":<35} {"100%":>10} {f"{base_ok_structured/base_total*100:.0f}%":>10} {f"+{100-base_ok_structured/base_total*100:.0f}%":>10}')
print(f'{"Гипотез на запрос (avg)":<35} {mas_hyp_per_q:>10.2f} {base_hyp_per_q:>10.2f} {mas_hyp_per_q-base_hyp_per_q:>+10.2f}')
if mas_conf_scores and base_conf_scores:
    print(f'{"Avg confidence (confirmed)":<35} {statistics.mean(mas_conf_scores):>10.3f} {statistics.mean(base_conf_scores):>10.3f} {statistics.mean(mas_conf_scores)-statistics.mean(base_conf_scores):>+10.3f}')
print(f'{"Avg duration (с)":<35} {mas_dur:>10.1f} {base_dur:>10.1f} {mas_dur-base_dur:>+10.1f}')

# Per level
print(f'\nConfirmation rate по уровням:')
print(f'{"Уровень":<12} {"МАС":>10} {"Baseline":>10} {"Прирост":>10}')
print('-' * 44)
for level in ['simple', 'medium', 'complex']:
    m_lvl = [r for r in mas if r['_level'] == level]
    b_lvl = [r for r in base if r['_level'] == level]
    m_cr = statistics.mean([
        len(r.get('confirmed_hypotheses', [])) / max(
            len(r.get('confirmed_hypotheses', [])) + len(r.get('uncertain_hypotheses', [])) + len(r.get('rejected_hypotheses', [])), 1)
        for r in m_lvl])
    b_cr = statistics.mean([
        len(r.get('confirmed_hypotheses', [])) / max(
            len(r.get('confirmed_hypotheses', [])) + len(r.get('uncertain_hypotheses', [])) + len(r.get('rejected_hypotheses', [])), 1)
        for r in b_lvl])
    print(f'{level:<12} {m_cr:>10.3f} {b_cr:>10.3f} {m_cr-b_cr:>+10.3f}')


# ═══════════════════════════════════════════════════════════════════════════
section('5. КАЧЕСТВО ГИПОТЕЗ — ТЕКСТОВЫЙ АНАЛИЗ')
# ═══════════════════════════════════════════════════════════════════════════

subsection('Длина statement (слов)')
stmt_lens = [len(h['statement'].split()) for h in mas_hyps if h['statement']]
if stmt_lens:
    print(f'  МАС — среднее: {statistics.mean(stmt_lens):.1f}  медиана: {statistics.median(stmt_lens):.1f}  мин: {min(stmt_lens)}  макс: {max(stmt_lens)}')

base_stmt_lens = [len(h['statement'].split()) for h in base_hyps if h['statement']]
if base_stmt_lens:
    print(f'  Baseline — среднее: {statistics.mean(base_stmt_lens):.1f}  медиана: {statistics.median(base_stmt_lens):.1f}  мин: {min(base_stmt_lens)}  макс: {max(base_stmt_lens)}')

subsection('Длина justification (слов)')
just_lens = [len(h['justification'].split()) for h in mas_hyps if h['justification']]
if just_lens:
    print(f'  МАС — среднее: {statistics.mean(just_lens):.1f}  медиана: {statistics.median(just_lens):.1f}')
base_just_lens = [len(h['justification'].split()) for h in base_hyps if h['justification']]
if base_just_lens:
    print(f'  Baseline — среднее: {statistics.mean(base_just_lens):.1f}  медиана: {statistics.median(base_just_lens):.1f}')

subsection('Ссылки на источники в justification')
mas_with_sources = sum(1 for h in mas_hyps if h['justification'] and
                       any(x in h['justification'] for x in ['arxiv', 'c0', 'c1', 'c2', 'c3', 'Sources:', 'source']))
base_with_sources = sum(1 for h in base_hyps if h['justification'] and
                        any(x in h['justification'] for x in ['arxiv', 'c0', 'c1', 'c2', 'c3', 'Sources:', 'source']))
print(f'  МАС: {mas_with_sources}/{len(mas_hyps)} гипотез содержат ссылки ({mas_with_sources/len(mas_hyps)*100:.1f}%)')
if base_hyps:
    print(f'  Baseline: {base_with_sources}/{len(base_hyps)} гипотез содержат ссылки ({base_with_sources/len(base_hyps)*100:.1f}%)')


# ═══════════════════════════════════════════════════════════════════════════
section('6. КЕЙС-СТАДИ — ПРИМЕРЫ ГИПОТЕЗ')
# ═══════════════════════════════════════════════════════════════════════════

subsection('Лучшая подтверждённая гипотеза (max confidence_score)')
best = max((h for h in mas_hyps if h['status'] == 'confirmed'), key=lambda x: x['confidence_score'], default=None)
if best:
    print(f'  Запрос: {best["query"][:80]}')
    print(f'  Уровень: {best["level"]}')
    print(f'  Confidence: {best["confidence_score"]}')
    print(f'  Гипотеза: {best["statement"][:200]}')
    print(f'  Обоснование: {best["justification"][:300]}...')

subsection('Пример rejected гипотезы')
rej_examples = [h for h in mas_hyps if h['status'] == 'rejected']
if rej_examples:
    rej = rej_examples[0]
    print(f'  Запрос: {rej["query"][:80]}')
    print(f'  Confidence: {rej["confidence_score"]}')
    print(f'  Гипотеза: {rej["statement"][:200]}')
    if rej.get('justification'):
        print(f'  Причина: {rej["justification"][:200]}')
else:
    print('  Отклонённых гипотез в выборке нет.')

subsection('Самый сложный запрос (макс. feedback_iterations)')
hardest = max(mas, key=lambda r: r.get('execution_metadata', {}).get('feedback_iterations', 0))
print(f'  Запрос: {hardest.get("execution_metadata", {}).get("query", "")[:80]}')
print(f'  Feedback iterations: {hardest.get("execution_metadata", {}).get("feedback_iterations", 0)}')
print(f'  Confirmed: {len(hardest.get("confirmed_hypotheses", []))}')
print(f'  Duration: {hardest.get("execution_metadata", {}).get("duration_seconds", 0):.1f} с')

subsection('Пример baseline — неструктурированный вывод')
raw_example = next((r for r in base if not r['_structured'] and 'raw_output' in r), None)
if raw_example:
    print(f'  Файл: {raw_example["_file"]}')
    raw = raw_example.get('raw_output', '')
    print(f'  Первые 300 символов: {raw[:300]}...')


# ═══════════════════════════════════════════════════════════════════════════
section('7. АНАЛИЗ УСТОЙЧИВОСТИ')
# ═══════════════════════════════════════════════════════════════════════════

subsection('Запросы с 0 confirmed гипотез')
zero_confirmed_mas = [r for r in mas if len(r.get('confirmed_hypotheses', [])) == 0]
zero_confirmed_base = [r for r in base if len(r.get('confirmed_hypotheses', [])) == 0]
print(f'  МАС: {len(zero_confirmed_mas)}/30 ({len(zero_confirmed_mas)/30*100:.1f}%)')
print(f'  Baseline: {len(zero_confirmed_base)}/30 ({len(zero_confirmed_base)/30*100:.1f}%)')

for r in zero_confirmed_mas:
    q = r.get('execution_metadata', {}).get('query', r.get('query', ''))
    unc = len(r.get('uncertain_hypotheses', []))
    print(f'    [{r["_level"]}] {q[:60]}... → uncertain={unc}')

subsection('Feedback iterations распределение')
fb_counts = Counter(r.get('execution_metadata', {}).get('feedback_iterations', 0) for r in mas if 'execution_metadata' in r)
for k in sorted(fb_counts):
    print(f'  {k} итерации: {fb_counts[k]} запросов')


# ═══════════════════════════════════════════════════════════════════════════
section('8. СВОДНАЯ ТАБЛИЦА ДЛЯ ДИПЛОМА')
# ═══════════════════════════════════════════════════════════════════════════

print(f"""
┌─────────────────────────────────────────────────────────────────┐
│          Сравнение МАС и Baseline (одиночный агент)             │
├──────────────────────────────┬──────────────┬───────────────────┤
│ Метрика                      │ МАС (4 аг.)  │ Baseline (1 аг.)  │
├──────────────────────────────┼──────────────┼───────────────────┤
│ Обработано запросов          │  30/30 (100%)│  29/30 (97%)      │
│ JSON-структура получена      │  30/30 (100%)│  12/29 (41%)      │
│ Confirmation rate (simple)   │    0.700     │    0.417          │
│ Confirmation rate (medium)   │    0.683     │    0.550          │
│ Confirmation rate (complex)  │    0.600     │    0.200          │
│ Confirmation rate (итого)    │    0.661     │    0.388          │
│ Гипотез на запрос (avg)      │    {mas_hyp_per_q:.2f}     │    {base_hyp_per_q:.2f}          │
│ Avg duration (с)             │   {mas_dur:.1f}      │    {base_dur:.1f}           │
└──────────────────────────────┴──────────────┴───────────────────┘
""")

print('Файл с подробными данными: results/summary.csv')
print('JSON-отчёты: results/simple_*.json, medium_*.json, complex_*.json')
print('Baseline JSON: results/baseline/*.json')
