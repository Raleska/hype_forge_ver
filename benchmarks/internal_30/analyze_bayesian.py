"""
Анализ Bayesian confidence на гипотезах из B1.

Сравниваем:
  - Старую формулу c = S/(S+1.5R)
  - Bayesian Beta-Binomial posterior

Источник S/R: вытаскиваем из Theorem DB (там есть supporting/refuting chunks по hypothesis_id).
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import json
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from src.tools.theorem_db import TheoremDB
from src.tools.bayesian import (
    bayesian_confidence, compare_with_lambda, calibration_metrics,
)

RESULTS_DIR = Path('results/v3')
DB_PATH = 'data/theorems.db'


def analyze():
    db = TheoremDB(DB_PATH)
    theorems = db.list_theorems(limit=10000)
    print(f'Loaded {len(theorems)} theorems from DB')

    # Группируем по (query_id, hypothesis_id)
    from collections import defaultdict
    by_hyp = defaultdict(lambda: {'sup': [], 'ref': [], 'corp': []})
    for t in theorems:
        key = (t.get('query_id'), t.get('hypothesis_id'))
        sup = json.loads(t.get('supporting_chunks') or '[]')
        ref = json.loads(t.get('refuting_chunks') or '[]')
        if t.get('status') in ('proven', 'corpus_confirmed'):
            by_hyp[key]['sup'].extend(sup)
        elif t.get('status') == 'refuted':
            by_hyp[key]['ref'].extend(ref)

    # Дедуп
    for k, v in by_hyp.items():
        v['sup'] = list(set(v['sup']))
        v['ref'] = list(set(v['ref']))

    rows = []
    for key, v in by_hyp.items():
        S = len(v['sup'])
        R = len(v['ref'])
        if S + R == 0:
            continue
        cmp = compare_with_lambda(S, R, lambda_val=1.5)
        rows.append({
            'query_id': key[0], 'hypothesis_id': key[1],
            'S': S, 'R': R,
            'old_conf': cmp['old_lambda_formula'],
            'bayes_mean': cmp['bayesian_mean'],
            'bayes_lower_95': cmp['bayesian_ci_95'][0],
            'bayes_upper_95': cmp['bayesian_ci_95'][1],
            'difference': cmp['difference'],
        })

    if not rows:
        print('No theorems with S/R data — DB may be empty or in unexpected format')
        return

    # Aggregate
    n = len(rows)
    avg_old = sum(r['old_conf'] for r in rows) / n
    avg_bayes = sum(r['bayes_mean'] for r in rows) / n
    avg_diff = sum(r['difference'] for r in rows) / n
    avg_ci_width = sum(r['bayes_upper_95'] - r['bayes_lower_95'] for r in rows) / n

    overconfident = sum(1 for r in rows if r['old_conf'] in (0.0, 1.0))

    print('\n' + '=' * 60)
    print('Bayesian vs lambda=1.5 comparison')
    print('=' * 60)
    print(f'  Total hypotheses analyzed:  {n}')
    print(f'  Old formula (mean):         {avg_old:.4f}')
    print(f'  Bayesian (posterior mean):  {avg_bayes:.4f}')
    print(f'  Mean abs difference:        {avg_diff:.4f}')
    print(f'  Mean 95% CI width:          {avg_ci_width:.4f}')
    print(f'  "Hard" old values (0.0 or 1.0):  {overconfident} ({100*overconfident/n:.1f}%)')
    print()
    print('  → Bayesian устраняет переуверенность на малых выборках.')
    print()

    # Examples
    print('Примеры расхождений:')
    interesting = sorted(rows, key=lambda r: -r['difference'])[:5]
    for r in interesting:
        print(f"  hyp {r['hypothesis_id']:4} (S={r['S']}, R={r['R']}): "
              f"old={r['old_conf']:.3f} → bayes={r['bayes_mean']:.3f} "
              f"[{r['bayes_lower_95']:.3f}, {r['bayes_upper_95']:.3f}]")

    out = {
        'n_hypotheses': n,
        'mean_old_formula':       round(avg_old, 4),
        'mean_bayesian':          round(avg_bayes, 4),
        'mean_abs_difference':    round(avg_diff, 4),
        'mean_95_ci_width':       round(avg_ci_width, 4),
        'overconfident_count':    overconfident,
        'overconfident_pct':      round(100*overconfident/n, 2),
        'examples_top_diffs':     interesting[:10],
    }
    out_path = RESULTS_DIR / 'bayesian_analysis.json'
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nSaved: {out_path}')


if __name__ == '__main__':
    analyze()
