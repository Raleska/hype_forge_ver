"""Полный trace одного запроса для слайдов диплома."""
import sys, json
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Find target query
target_q = 'снизить латентность многоагентного цикла'
for f in sorted(Path('results/v3').glob('*.json')):
    try:
        d = json.load(open(f, encoding='utf-8'))
    except Exception:
        continue
    meta = d.get('execution_metadata', {}) or {}
    q = meta.get('query', '')
    if target_q in q:
        print('=' * 80)
        print(f'FILE: {f.name}')
        print('=' * 80)
        print(f'\nQUERY: {q}')
        print(f'Duration: {meta.get("duration_seconds")}s')
        print(f'Feedback iterations: {meta.get("feedback_iterations")}')

        print('\n--- ГИПОТЕЗЫ ---')
        for sec in ['confirmed_hypotheses', 'uncertain_hypotheses', 'rejected_hypotheses']:
            hyps = d.get(sec, []) or []
            if not hyps:
                continue
            print(f'\n{sec.upper()}:')
            for i, h in enumerate(hyps):
                txt = h.get('hypothesis') or h.get('statement') or ''
                print(f'  [{i+1}] {txt[:240]}')
                print(f'      confidence: {h.get("confidence_score")}')
                jus = h.get('justification', '')
                if jus:
                    print(f'      justification: {jus[:280]}')
                print()

        print('\n--- Z3 VERIFICATION PER HYPOTHESIS ---')
        z3 = (d.get('z3_verification') or {}).get('per_hypothesis', {})
        for hid, items in z3.items():
            print(f'\n  {hid}:')
            for st in items:
                line = (f'    {st.get("statement_id")} [{st.get("type"):12}] '
                        f'-> {st.get("verdict"):20} ({st.get("method")}, {st.get("time_ms")}ms)')
                print(line)
                ev = st.get('evidence', {})
                if ev:
                    print(f'      evidence: {ev}')

        print('\n--- Z3 CONSISTENCY ---')
        cons = d.get('z3_consistency', {}) or {}
        print(f'  Checked: {cons.get("z3_consistency_checked")}')
        print(f'  Consistent: {cons.get("consistent")}')
        print(f'  Formulas count: {cons.get("formulas_count")}')
        print(f'  Time: {cons.get("time_ms")}ms')
        if cons.get('unsat_core'):
            print(f'  Unsat core: {cons["unsat_core"]}')

        # Stats
        meta2 = d.get('metadata', {}) or {}
        print(f'\n--- METADATA ---')
        print(f'  z3_proofs: {meta2.get("z3_proofs")}')
        print(f'  z3_refutations: {meta2.get("z3_refutations")}')
        print(f'  z3_consistent: {meta2.get("z3_consistent")}')
        break
