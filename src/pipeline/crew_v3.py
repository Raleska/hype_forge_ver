"""
HypoForge v3 orchestrator.

Расширяет crew.run_analysis(): после задач LLM-агентов выполняется
постобработка через Z3 SMT-солвер, обновляется Theorem Database
и публикуются события в EventBus.
"""
import sys, os
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
os.environ["OTEL_SDK_DISABLED"] = "true"

import json
import logging
import re
import time
import uuid
from datetime import datetime
from typing import Dict, List

from crewai import Crew, Process

from src.pipeline.tasks_v3 import create_tasks_v3
from src.config import MAX_FEEDBACK_ITERATIONS
from src.pipeline.tracer import AgentTracer

from src.tools.z3_verifier import (
    verify_inequality, verify_comparison, check_consistency, auto_verify,
)
from src.tools.theorem_db import TheoremDB
from src.tools.event_bus import publish

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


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


def _get_task_output(crew_result, task_index: int) -> Dict:
    """Достать структурированный output i-й задачи из CrewOutput."""
    try:
        tasks = getattr(crew_result, 'tasks_output', None) or []
        if task_index < len(tasks):
            raw = getattr(tasks[task_index], 'raw', None) or str(tasks[task_index])
            return _parse_result(raw)
    except Exception:
        pass
    return {}


def _extract_numbers_from_chunks(chunks: List[Dict]) -> List[Dict]:
    """Извлечь все числа из текстов chunks."""
    pattern = r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?(?:%)?'
    out = []
    for c in chunks:
        text = c.get('content', '') or c.get('abstract', '') or ''
        for m in re.findall(pattern, text):
            try:
                if m.endswith('%'):
                    val = float(m[:-1]) / 100.0
                else:
                    val = float(m)
                out.append({'value': val, 'chunk_id': c.get('chunk_id', '?')})
            except ValueError:
                continue
    return out


def _parse_verification_text(text: str, formalization: List[Dict]) -> List[Dict]:
    """
    Резервный парсер: если Verification Agent вернул не JSON а текст,
    пытаемся извлечь chunk_ids из паттернов вида:
        S = ['chunk_a', 'chunk_b', ...]
        R = ['chunk_c', ...]
        h1: supporting=['...'], refuting=['...']
    """
    if not text or not isinstance(text, str):
        return []

    # 1. Парсинг json-блоков ```json ... ```
    fenced = re.findall(r'```(?:json)?\s*(\[.*?\]|\{.*?\})\s*```', text, re.DOTALL)
    for blob in fenced:
        try:
            obj = json.loads(blob)
            if isinstance(obj, list):
                return obj
            if isinstance(obj, dict):
                return [obj]
        except Exception:
            pass

    # 2. Эвристика: ищем все массивы chunk_id, ассоциируем по порядку с гипотезами
    array_pattern = re.compile(
        r"""['"]?(?:S|R|supporting_chunks|refuting_chunks)['"]?\s*[:=]\s*\[([^\]]*)\]""",
        re.IGNORECASE | re.DOTALL,
    )
    arrays = []
    for m in array_pattern.finditer(text):
        body = m.group(1)
        ids = re.findall(r'["\']([^"\']+)["\']', body)
        arrays.append(ids)

    if not arrays:
        return []

    hyp_ids = [hf.get('hypothesis_id') or hf.get('id', f'h{i+1}')
               for i, hf in enumerate(formalization or [])]

    # Ассоциируем массивы попарно (S, R) по гипотезам
    out = []
    for i, hid in enumerate(hyp_ids):
        s_idx = i * 2
        r_idx = i * 2 + 1
        sup = arrays[s_idx] if s_idx < len(arrays) else []
        ref = arrays[r_idx] if r_idx < len(arrays) else []
        if sup or ref:
            out.append({
                'id': hid,
                'supporting_chunks': sup,
                'refuting_chunks': ref,
                'confidence_score': len(sup) / max(len(sup) + 1.5 * len(ref), 1),
                'status': 'parsed_from_text',
            })
    return out


def _fetch_chunks_content(chunk_ids: List[str]) -> List[Dict]:
    """Подтягивает реальный текст чанков из Qdrant по их chunk_id."""
    if not chunk_ids:
        return []
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Filter, FieldCondition, MatchAny
        from src.config import QDRANT_URL, COLLECTION_NAME
        qdrant = QdrantClient(url=QDRANT_URL, timeout=10)
        ids = [str(c) for c in chunk_ids if c]
        if not ids:
            return []
        result, _ = qdrant.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=Filter(must=[FieldCondition(key='chunk_id', match=MatchAny(any=ids))]),
            limit=len(ids) * 3,
            with_payload=True,
            with_vectors=False,
        )
        out = []
        for r in result:
            out.append({
                'chunk_id': r.payload.get('chunk_id', '?'),
                'content': r.payload.get('content', '') or r.payload.get('abstract', ''),
            })
        return out
    except Exception:
        return []


def _z3_postprocess(
    formalization: List[Dict],
    verification: List[Dict],
    db: TheoremDB,
    query_id: str,
) -> Dict:
    """
    Для каждой гипотезы:
    1. Берём formal_statements
    2. Для quantitative/comparative подтягиваем КОНТЕНТ chunk_id из Qdrant
       и ищем там числа (а не в строках самих ID)
    3. Запускаем Z3
    4. Сохраняем в Theorem DB

    Returns: {'z3_proofs': N, 'z3_refutations': N, 'per_hypothesis': {h_id: [...]}}
    """
    proofs, refutations = 0, 0
    per_hypothesis: Dict[str, List[Dict]] = {}

    by_id: Dict[str, Dict] = {}
    if isinstance(verification, list):
        for v in verification:
            if isinstance(v, dict) and 'id' in v:
                by_id[v['id']] = v

    for hyp_form in formalization or []:
        hyp_id = hyp_form.get('hypothesis_id') or hyp_form.get('id', '?')
        statements = hyp_form.get('formal_statements', []) or []
        v_data = by_id.get(hyp_id, {})
        sup_chunks = v_data.get('supporting_chunks', []) or []
        ref_chunks = v_data.get('refuting_chunks', []) or []

        sup_chunk_ids = [c if isinstance(c, str) else c.get('chunk_id', '')
                         for c in sup_chunks]
        sup_chunk_objs = _fetch_chunks_content(sup_chunk_ids)
        if not sup_chunk_objs:
            sup_chunk_objs = [
                c if isinstance(c, dict)
                else {'chunk_id': str(c), 'content': str(c)}
                for c in sup_chunks
            ]

        per_hypothesis[hyp_id] = []

        for fs in statements:
            theorem_id = db.save_theorem({
                'hypothesis_id': hyp_id,
                'query_id': query_id,
                'statement_natural': fs.get('statement_natural', ''),
                'statement_formal': fs.get('statement_formal'),
                'z3_code': fs.get('z3_code'),
                'consequence_type': fs.get('type', 'unknown'),
                'variables': fs.get('variables', {}),
                'falsifiable_by': fs.get('falsifiable_by'),
            })

            strategy = fs.get('verification_strategy', 'corpus_search')
            formal = fs.get('statement_formal', '')

            publish('verification.z3_started',
                    hypothesis_id=hyp_id, formal=formal, strategy=strategy)

            if strategy in ('z3_numeric', 'z3_comparative') and formal:
                result = auto_verify(
                    statement_natural=fs.get('statement_natural', ''),
                    statement_formal=formal,
                    evidence_chunks=sup_chunk_objs,
                )
                verdict = result.get('verdict')

                if verdict == 'PROVEN':
                    proofs += 1
                    status = 'proven'
                elif verdict == 'REFUTED':
                    refutations += 1
                    status = 'refuted'
                else:
                    status = 'unknown' if verdict == 'UNKNOWN' else 'pending'

                db.update_verification(theorem_id, {
                    'status': status,
                    'method': result.get('method', 'Z3_SMT'),
                    'z3_result': result.get('z3_result'),
                    'time_ms': result.get('time_ms', 0),
                    'counterexample': result.get('counterexample'),
                    'evidence': result.get('evidence', {}),
                    'supporting_chunks': sup_chunks,
                    'refuting_chunks': ref_chunks,
                    'confidence_contribution': 1.0 if verdict == 'PROVEN' else 0.0,
                })

                per_hypothesis[hyp_id].append({
                    'statement_id': fs.get('id', '?'),
                    'type': fs.get('type'),
                    'verdict': verdict,
                    'method': result.get('method', 'Z3_SMT'),
                    'time_ms': result.get('time_ms', 0),
                    'evidence': result.get('evidence', {}),
                    'theorem_db_id': theorem_id,
                })

                publish('verification.z3_result',
                        hypothesis_id=hyp_id, formal=formal, verdict=verdict,
                        time_ms=result.get('time_ms', 0),
                        z3_result=result.get('z3_result'))
            else:
                supports = bool(sup_chunks)
                status = 'corpus_confirmed' if supports else 'pending'
                verdict = 'SUPPORTS' if supports else 'NEI'
                db.update_verification(theorem_id, {
                    'status': status,
                    'method': 'corpus_search',
                    'supporting_chunks': sup_chunks,
                    'refuting_chunks': ref_chunks,
                    'confidence_contribution': 0.4 if supports else 0.0,
                })
                per_hypothesis[hyp_id].append({
                    'statement_id': fs.get('id', '?'),
                    'type': fs.get('type'),
                    'verdict': verdict,
                    'method': 'corpus_search',
                    'theorem_db_id': theorem_id,
                })

                publish('verification.corpus_result',
                        hypothesis_id=hyp_id, search_query=fs.get('search_query'),
                        verdict=verdict)

    return {
        'z3_proofs': proofs,
        'z3_refutations': refutations,
        'per_hypothesis': per_hypothesis,
    }


def _z3_consistency_check(formalization: List[Dict]) -> Dict:
    """Собрать все Z3-формулы и проверить совместность через Z3."""
    formulas = []
    for hyp in formalization or []:
        hyp_id = hyp.get('hypothesis_id') or hyp.get('id', '?')
        for fs in hyp.get('formal_statements', []) or []:
            formal = fs.get('statement_formal', '')
            if formal and fs.get('type') in ('quantitative', 'comparative'):
                if re.match(r'\s*[a-zA-Z_]\w*\s*[><]=?\s*[-+]?\d*\.?\d+\s*$', formal):
                    formulas.append((f'{hyp_id}_{fs.get("id","f?")}', formal))
                elif re.match(r'\s*[a-zA-Z_]\w*\s*[><]=?\s*[a-zA-Z_]\w*\s*$', formal):
                    formulas.append((f'{hyp_id}_{fs.get("id","f?")}', formal))

    if len(formulas) < 2:
        return {
            'z3_consistency_checked': False,
            'reason': 'less than 2 formalized statements',
            'formulas_count': len(formulas),
        }

    result = check_consistency(formulas)
    return {
        'z3_consistency_checked': True,
        'consistent': result.get('consistent'),
        'z3_result': result.get('z3_result'),
        'time_ms': result.get('time_ms'),
        'unsat_core': result.get('unsat_core'),
        'formulas_count': len(formulas),
    }


def run_analysis_v3(
    query: str,
    trace_stem: str = None,
    trace_dir: str = "./results",
    db_path: str = "data/theorems.db",
) -> dict:
    """
    Запускает HypoForge v3: 6-этапный пайплайн + Z3 постобработка + Theorem DB.
    """
    start_time = datetime.now()
    query_id = f'q_{uuid.uuid4().hex[:8]}'
    feedback_iterations = 0
    db = TheoremDB(db_path)

    publish('pipeline.started', query=query, query_id=query_id)

    tracer = AgentTracer(query, save_dir=trace_dir) if trace_stem else None

    # Маппим имя агента -> event-name этапа для UI (data, hypothesis, formalization, ...)
    PHASE_BY_ROLE = [
        ('Аналитик данных',           'data'),
        ('Исследователь-аналитик',    'hypothesis'),
        ('Логик-формализатор',        'formalization'),
        ('Логик-аналитик',            'consistency'),
        ('Критик-верификатор',        'verification'),
        ('Аналитик-редактор',         'justification'),
    ]

    def _phase_for(agent_repr: str) -> str:
        if not agent_repr:
            return 'phase'
        s = str(agent_repr)
        for key, name in PHASE_BY_ROLE:
            if key in s:
                return name
        return 'phase'

    phase_index = {'i': 0}

    def _publishing_task_callback(task_output):
        """Публикует phase.started/completed events + делегирует tracer."""
        try:
            phase = _phase_for(getattr(task_output, 'agent', ''))
            phase_index['i'] += 1
            raw = getattr(task_output, 'raw', None) or str(task_output)
            preview = str(raw)[:300]
            publish('phase.completed',
                    query_id=query_id,
                    phase=phase,
                    step_index=phase_index['i'],
                    output_preview=preview,
                    output_len=len(str(raw)))
        except Exception:
            pass
        if tracer:
            tracer.task_callback(task_output)

    def _publishing_step_callback(step_output):
        """Публикует tool_call events + делегирует tracer."""
        try:
            if hasattr(step_output, 'tool'):
                publish('agent.tool_call',
                        query_id=query_id,
                        tool=str(getattr(step_output, 'tool', '')),
                        input=str(getattr(step_output, 'tool_input', ''))[:200])
        except Exception:
            pass
        if tracer:
            tracer.step_callback(step_output)

    def _run_crew(q: str):
        agents, tasks = create_tasks_v3(q)
        kwargs = dict(
            agents=agents, tasks=tasks,
            process=Process.sequential, verbose=True, memory=False,
            task_callback=_publishing_task_callback,
            step_callback=_publishing_step_callback,
        )
        crew = Crew(**kwargs)

        if tracer:
            with tracer.capture_stdout():
                return crew.kickoff(inputs={"query": q})
        return crew.kickoff(inputs={"query": q})

    crew_result = _run_crew(query)
    report = _parse_result(crew_result)

    formalization_out = _get_task_output(crew_result, 2)
    verification_out  = _get_task_output(crew_result, 4)

    if isinstance(formalization_out, dict) and 'raw_output' in formalization_out:
        formalization_list = []
    elif isinstance(formalization_out, list):
        formalization_list = formalization_out
    else:
        formalization_list = []

    if isinstance(verification_out, list):
        verification_list = verification_out
    elif isinstance(verification_out, dict) and 'raw_output' in verification_out:
        verification_list = _parse_verification_text(
            verification_out['raw_output'], formalization_list)
    elif isinstance(verification_out, dict):
        verification_list = [verification_out]
    else:
        verification_list = []

    publish('z3.postprocess.started', hypotheses=len(formalization_list))
    z3_summary = _z3_postprocess(formalization_list, verification_list, db, query_id)
    publish('z3.postprocess.done',
            proofs=z3_summary['z3_proofs'],
            refutations=z3_summary['z3_refutations'])

    consistency_check = _z3_consistency_check(formalization_list)
    publish('consistency.z3_checked', **{k: v for k, v in consistency_check.items()
                                          if not isinstance(v, list)})

    if isinstance(report, dict):
        report['z3_verification'] = z3_summary
        report['z3_consistency'] = consistency_check
        meta = report.get('metadata', {}) or {}
        meta['z3_proofs'] = z3_summary['z3_proofs']
        meta['z3_refutations'] = z3_summary['z3_refutations']
        meta['z3_consistent'] = consistency_check.get('consistent')
        report['metadata'] = meta

    confirmed_count = len(report.get("confirmed_hypotheses", []) or [])
    uncertain_count = len(report.get("uncertain_hypotheses", []) or [])
    rejected_count  = len(report.get("rejected_hypotheses", []) or [])

    duration = (datetime.now() - start_time).total_seconds()

    db.save_run({
        'query_id': query_id,
        'query_text': query,
        'total_hypotheses': confirmed_count + uncertain_count + rejected_count,
        'confirmed_count': confirmed_count,
        'uncertain_count': uncertain_count,
        'rejected_count': rejected_count,
        'z3_proofs': z3_summary['z3_proofs'],
        'z3_refutations': z3_summary['z3_refutations'],
        'consistency_score': None if consistency_check.get('consistent') is None
                              else (1.0 if consistency_check['consistent'] else 0.0),
        'total_time_ms': int(duration * 1000),
    })

    if isinstance(report, dict):
        report["execution_metadata"] = {
            "query": query, "query_id": query_id,
            "duration_seconds": round(duration, 1),
            "feedback_iterations": feedback_iterations,
            "timestamp": start_time.isoformat()
        }

    if tracer:
        tracer.save(trace_stem)

    publish('pipeline.completed', query_id=query_id,
            duration_s=round(duration, 1),
            confirmed=confirmed_count, z3_proofs=z3_summary['z3_proofs'])

    logger.info(
        f"v3 анализ завершён за {duration:.1f}с. "
        f"Confirmed: {confirmed_count}, Z3 proofs: {z3_summary['z3_proofs']}, "
        f"refutations: {z3_summary['z3_refutations']}"
    )
    return report


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "Как работает механизм attention в трансформерах?"
    report = run_analysis_v3(q, trace_stem="v3_test", trace_dir="./results")
    print(json.dumps(report, ensure_ascii=False, indent=2))
