"""
Z3 SMT Solver обёртка для формальной верификации количественных следствий.

Поддерживает 5 типов проверок:
1. Числовое неравенство:    "ratio > 0.5"      + evidence: 0.73 → PROVEN
2. Сравнение двух величин:  "a > b"            + a=0.661, b=0.388 → PROVEN
3. Диапазон:                "λ in [1.3, 1.7]"  + λ=1.5 → PROVEN
4. Непротиворечивость:      {A>B, B>A}          → UNSAT (противоречие)
5. Статистика:              "p < 0.05"          + p=0.008 → PROVEN

Логика: добавляем ОТРИЦАНИЕ утверждения и проверяем выполнимость.
- UNSAT отрицания = утверждение ДОКАЗАНО (PROVEN)
- SAT отрицания   = утверждение ОПРОВЕРГНУТО, есть контрпример (REFUTED)
- UNKNOWN         = солвер не справился, нужен fallback на текстовый поиск
"""
import re
import time
from typing import Dict, List, Optional, Tuple
from z3 import (
    Solver, Real, Int, Bool, And, Or, Not, Implies,
    sat, unsat, unknown, set_param,
)

set_param('timeout', 5000)


def _extract_numbers(text: str) -> List[float]:
    """Извлекает все числа из текста (включая проценты, десятичные дроби)."""
    pattern = r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?(?:%)?'
    matches = re.findall(pattern, text)
    numbers = []
    for m in matches:
        try:
            if m.endswith('%'):
                numbers.append(float(m[:-1]) / 100.0)
            else:
                numbers.append(float(m))
        except ValueError:
            pass
    return numbers


def verify_inequality(
    formula: str,
    variable_name: str,
    evidence_value: float,
    timeout_ms: int = 5000,
) -> Dict:
    """
    Числовое неравенство: вида "var > threshold", "var >= threshold", "var < threshold".

    Args:
        formula: строка вида "ratio > 0.5"
        variable_name: имя переменной ("ratio")
        evidence_value: найденное в корпусе значение (0.73)
        timeout_ms: таймаут Z3

    Returns:
        dict с verdict, method, time_ms, z3_result, counterexample
    """
    t0 = time.time()
    solver = Solver()
    solver.set('timeout', timeout_ms)

    var = Real(variable_name)
    solver.add(var == evidence_value)

    threshold_match = re.search(
        r'([><]=?|==)\s*([-+]?\d*\.?\d+)',
        formula
    )
    if not threshold_match:
        return {
            'verdict': 'UNKNOWN', 'method': 'Z3_SMT', 'z3_result': 'PARSE_ERROR',
            'time_ms': 0, 'counterexample': None,
            'error': f'Cannot parse formula: {formula}',
        }

    op = threshold_match.group(1)
    threshold = float(threshold_match.group(2))

    if   op == '>':  claim = var > threshold
    elif op == '>=': claim = var >= threshold
    elif op == '<':  claim = var < threshold
    elif op == '<=': claim = var <= threshold
    elif op == '==': claim = var == threshold
    else:            claim = var > threshold

    solver.add(Not(claim))
    result = solver.check()
    elapsed_ms = int((time.time() - t0) * 1000)

    if result == unsat:
        return {
            'verdict': 'PROVEN', 'method': 'Z3_SMT', 'z3_result': 'UNSAT',
            'time_ms': elapsed_ms, 'counterexample': None,
            'formula': formula, 'evidence': {variable_name: evidence_value},
        }
    elif result == sat:
        return {
            'verdict': 'REFUTED', 'method': 'Z3_SMT', 'z3_result': 'SAT',
            'time_ms': elapsed_ms,
            'counterexample': {variable_name: evidence_value, 'threshold': threshold, 'op': op},
            'formula': formula, 'evidence': {variable_name: evidence_value},
        }
    else:
        return {
            'verdict': 'UNKNOWN', 'method': 'Z3_SMT', 'z3_result': 'UNKNOWN',
            'time_ms': elapsed_ms, 'counterexample': None,
            'formula': formula, 'evidence': {variable_name: evidence_value},
        }


def verify_comparison(
    var_a_name: str,
    var_b_name: str,
    op: str,
    value_a: float,
    value_b: float,
    timeout_ms: int = 5000,
) -> Dict:
    """
    Сравнение двух величин: a > b, a >= b и т.д.
    Например, "CR(MAS) > CR(baseline)" с evidence 0.661, 0.388.
    """
    t0 = time.time()
    solver = Solver()
    solver.set('timeout', timeout_ms)

    a = Real(var_a_name)
    b = Real(var_b_name)
    solver.add(a == value_a)
    solver.add(b == value_b)

    if   op == '>':  claim = a > b
    elif op == '>=': claim = a >= b
    elif op == '<':  claim = a < b
    elif op == '<=': claim = a <= b
    elif op == '==': claim = a == b
    else:            claim = a > b

    solver.add(Not(claim))
    result = solver.check()
    elapsed_ms = int((time.time() - t0) * 1000)

    base = {
        'method': 'Z3_SMT',
        'time_ms': elapsed_ms,
        'formula': f'{var_a_name} {op} {var_b_name}',
        'evidence': {var_a_name: value_a, var_b_name: value_b},
    }

    if result == unsat:
        return {**base, 'verdict': 'PROVEN', 'z3_result': 'UNSAT', 'counterexample': None}
    elif result == sat:
        return {**base, 'verdict': 'REFUTED', 'z3_result': 'SAT',
                'counterexample': {var_a_name: value_a, var_b_name: value_b}}
    else:
        return {**base, 'verdict': 'UNKNOWN', 'z3_result': 'UNKNOWN', 'counterexample': None}


def verify_range(
    variable_name: str,
    evidence_value: float,
    lower: float,
    upper: float,
    timeout_ms: int = 5000,
) -> Dict:
    """
    Диапазонная проверка: λ ∈ [lower, upper].
    """
    t0 = time.time()
    solver = Solver()
    solver.set('timeout', timeout_ms)

    var = Real(variable_name)
    solver.add(var == evidence_value)
    claim = And(var >= lower, var <= upper)
    solver.add(Not(claim))

    result = solver.check()
    elapsed_ms = int((time.time() - t0) * 1000)

    base = {
        'method': 'Z3_SMT', 'time_ms': elapsed_ms,
        'formula': f'{variable_name} ∈ [{lower}, {upper}]',
        'evidence': {variable_name: evidence_value, 'range': [lower, upper]},
    }
    if result == unsat:
        return {**base, 'verdict': 'PROVEN', 'z3_result': 'UNSAT', 'counterexample': None}
    elif result == sat:
        return {**base, 'verdict': 'REFUTED', 'z3_result': 'SAT',
                'counterexample': {variable_name: evidence_value}}
    else:
        return {**base, 'verdict': 'UNKNOWN', 'z3_result': 'UNKNOWN', 'counterexample': None}


def check_consistency(formulas: List[Tuple[str, str]], timeout_ms: int = 5000) -> Dict:
    """
    Проверка непротиворечивости набора утверждений.

    Args:
        formulas: [(name, formula), ...] — список именованных формул
                  Формат formula: "var > 0.5", "a > b" и т.д.

    Returns:
        dict с z3_result (SAT/UNSAT), unsat_core при противоречии
    """
    t0 = time.time()
    solver = Solver()
    solver.set('timeout', timeout_ms)

    var_pool: Dict[str, object] = {}

    def get_var(name: str):
        if name not in var_pool:
            var_pool[name] = Real(name)
        return var_pool[name]

    tracked: Dict[str, object] = {}

    for name, formula in formulas:
        m = re.match(
            r'\s*([a-zA-Z_]\w*)\s*([><]=?|==)\s*([-+]?\d*\.?\d+|[a-zA-Z_]\w*)\s*$',
            formula
        )
        if not m:
            continue
        lhs_name = m.group(1)
        op = m.group(2)
        rhs = m.group(3)

        lhs = get_var(lhs_name)
        try:
            rhs_value = float(rhs)
            rhs_expr = rhs_value
        except ValueError:
            rhs_expr = get_var(rhs)

        if   op == '>':  expr = lhs > rhs_expr
        elif op == '>=': expr = lhs >= rhs_expr
        elif op == '<':  expr = lhs < rhs_expr
        elif op == '<=': expr = lhs <= rhs_expr
        elif op == '==': expr = lhs == rhs_expr
        else:            expr = lhs > rhs_expr

        solver.assert_and_track(expr, name)
        tracked[name] = formula

    result = solver.check()
    elapsed_ms = int((time.time() - t0) * 1000)

    if result == sat:
        return {
            'consistent': True, 'z3_result': 'SAT',
            'time_ms': elapsed_ms, 'unsat_core': None,
            'formulas_count': len(formulas),
        }
    elif result == unsat:
        core = solver.unsat_core()
        core_names = [str(c) for c in core]
        return {
            'consistent': False, 'z3_result': 'UNSAT',
            'time_ms': elapsed_ms,
            'unsat_core': [tracked.get(n, n) for n in core_names],
            'unsat_core_names': core_names,
            'formulas_count': len(formulas),
        }
    else:
        return {
            'consistent': None, 'z3_result': 'UNKNOWN',
            'time_ms': elapsed_ms, 'unsat_core': None,
            'formulas_count': len(formulas),
        }


def auto_verify(
    statement_natural: str,
    statement_formal: str,
    evidence_chunks: List[Dict],
    timeout_ms: int = 5000,
) -> Dict:
    """
    Универсальная функция: пытается распознать тип формулы и применить нужный verifier.
    Извлекает числа из chunks автоматически.

    Args:
        statement_natural: "Доля контраргументов > 50%"
        statement_formal: "ratio > 0.5"
        evidence_chunks: [{'content': '...', 'chunk_id': '...'}, ...]

    Returns:
        Z3-verdict dict или {'verdict': 'NO_NUMBERS_FOUND'}.
    """
    all_numbers = []
    for chunk in evidence_chunks:
        text = chunk.get('content', '') or chunk.get('abstract', '') or ''
        nums = _extract_numbers(text)
        for n in nums:
            all_numbers.append({'value': n, 'chunk_id': chunk.get('chunk_id', '?')})

    if not all_numbers:
        return {
            'verdict': 'NO_NUMBERS_FOUND',
            'method': 'Z3_SMT_skipped',
            'reason': 'No numerical evidence found in chunks',
            'time_ms': 0,
        }

    cmp_match = re.match(
        r'\s*([a-zA-Z_]\w*)\s*([><]=?|==)\s*([a-zA-Z_]\w*)\s*$',
        statement_formal,
    )
    if cmp_match:
        a_name, op, b_name = cmp_match.groups()
        if len(all_numbers) >= 2:
            value_a = all_numbers[0]['value']
            value_b = all_numbers[1]['value']
            return verify_comparison(a_name, b_name, op, value_a, value_b, timeout_ms)

    ineq_match = re.match(
        r'\s*([a-zA-Z_]\w*)\s*([><]=?|==)\s*[-+]?\d',
        statement_formal,
    )
    if ineq_match:
        var_name = ineq_match.group(1)
        for cand in all_numbers:
            v = cand['value']
            if -10 <= v <= 100:
                return verify_inequality(statement_formal, var_name, v, timeout_ms)
        return verify_inequality(statement_formal, var_name, all_numbers[0]['value'], timeout_ms)

    return {
        'verdict': 'UNKNOWN',
        'method': 'Z3_SMT_skipped',
        'reason': f'Could not parse formula type: {statement_formal}',
        'time_ms': 0,
    }


if __name__ == '__main__':
    print('Test 1: Inequality (ratio > 0.5, evidence=0.73)')
    r = verify_inequality('ratio > 0.5', 'ratio', 0.73)
    print(f'  → {r["verdict"]} ({r["z3_result"]}, {r["time_ms"]}ms)')

    print('\nTest 2: Comparison (cr_mas > cr_base, 0.661 > 0.388)')
    r = verify_comparison('cr_mas', 'cr_base', '>', 0.661, 0.388)
    print(f'  → {r["verdict"]} ({r["z3_result"]}, {r["time_ms"]}ms)')

    print('\nTest 3: Range (λ ∈ [1.3, 1.7], evidence=1.5)')
    r = verify_range('lambda_p', 1.5, 1.3, 1.7)
    print(f'  → {r["verdict"]} ({r["z3_result"]}, {r["time_ms"]}ms)')

    print('\nTest 4: Refutation (d > 0.8, evidence=0.697)')
    r = verify_inequality('d > 0.8', 'd', 0.697)
    print(f'  → {r["verdict"]} ({r["z3_result"]}, {r["time_ms"]}ms)')

    print('\nTest 5: Consistency (3 formulas)')
    r = check_consistency([
        ('h2_claim', 'cr_mas > cr_base'),
        ('h4_claim', 'cr_base >= cr_mas'),
    ])
    print(f'  → consistent={r["consistent"]} ({r["z3_result"]}, {r["time_ms"]}ms)')
    if not r['consistent']:
        print(f'  Unsat core: {r["unsat_core"]}')
