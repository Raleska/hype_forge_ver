"""
Smoke-tests для v3 после реструктуризации.
Проверяют что все ключевые модули импортируются и базовые функции работают.
"""
import pytest


def test_imports_pipeline():
    """Все модули pipeline импортируются."""
    from src.pipeline.crew_v2 import run_analysis
    from src.pipeline.crew_v3 import run_analysis_v3
    from src.pipeline.tasks_v2 import create_tasks
    from src.pipeline.tasks_v3 import create_tasks_v3
    from src.pipeline.tracer import AgentTracer
    assert callable(run_analysis_v3)
    assert callable(create_tasks_v3)


def test_imports_tools():
    """Tools импортируются."""
    from src.tools.qdrant_tools import semantic_search, hybrid_search
    from src.tools.z3_verifier import (verify_inequality, verify_comparison,
                                       check_consistency, auto_verify)
    from src.tools.theorem_db import TheoremDB
    from src.tools.event_bus import bus, publish
    assert TheoremDB is not None


def test_imports_agents():
    """Все 6 агентов создаются."""
    from src.agents.data_agent import create_data_agent
    from src.agents.hypothesis_agent import create_hypothesis_agent
    from src.agents.formalization_agent import create_formalization_agent
    from src.agents.consistency_agent import create_consistency_agent
    from src.agents.verification_agent import create_verification_agent
    from src.agents.justification_agent import create_justification_agent
    # Не создаём реальные агенты (требует API key) — только проверяем импорт
    assert all(callable(f) for f in [
        create_data_agent, create_hypothesis_agent, create_formalization_agent,
        create_consistency_agent, create_verification_agent, create_justification_agent
    ])


def test_z3_inequality_proof():
    """Z3: ratio>0.5, evidence=0.73 → PROVEN."""
    from src.tools.z3_verifier import verify_inequality
    result = verify_inequality('ratio > 0.5', 'ratio', 0.73)
    assert result['verdict'] == 'PROVEN'
    assert result['z3_result'] == 'UNSAT'


def test_z3_comparison_proof():
    """Z3: 0.661 > 0.388 → PROVEN."""
    from src.tools.z3_verifier import verify_comparison
    result = verify_comparison('a', 'b', '>', 0.661, 0.388)
    assert result['verdict'] == 'PROVEN'


def test_z3_refutation():
    """Z3: d>0.8, evidence=0.697 → REFUTED."""
    from src.tools.z3_verifier import verify_inequality
    result = verify_inequality('d > 0.8', 'd', 0.697)
    assert result['verdict'] == 'REFUTED'
    assert result['counterexample'] is not None


def test_z3_consistency_check():
    """Z3 consistency: {a>b, b>=a} → UNSAT (противоречие)."""
    from src.tools.z3_verifier import check_consistency
    result = check_consistency([
        ('claim_a', 'a > b'),
        ('claim_b', 'b >= a'),
    ])
    assert result['consistent'] is False
    assert result['z3_result'] == 'UNSAT'
    assert len(result['unsat_core']) >= 1


def test_theorem_db_save_and_find():
    """Theorem DB: save → find_similar."""
    import tempfile
    from src.tools.theorem_db import TheoremDB

    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
        db_path = f.name

    db = TheoremDB(db_path)
    tid = db.save_theorem({
        'hypothesis_id': 'h_test',
        'query_id': 'q_test',
        'statement_natural': 'test stmt',
        'statement_formal': 'x > 1',
        'consequence_type': 'quantitative',
    })
    assert tid > 0

    db.update_verification(tid, {
        'status': 'proven', 'method': 'Z3_SMT', 'z3_result': 'UNSAT', 'time_ms': 1,
    })
    similar = db.find_similar('x > 1')
    assert similar is not None
    assert similar['status'] == 'proven'


def test_fastapi_app_loads():
    """FastAPI приложение собирается, роуты доступны."""
    from src.api.main import app
    paths = [r.path for r in app.routes if hasattr(r, 'path')]
    assert '/api/query' in paths
    assert '/api/stats' in paths
    assert '/api/theorems' in paths
