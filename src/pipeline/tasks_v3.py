"""
Расширенный пайплайн HypoForge v3:
Data → Hypothesis → Formalization → Consistency → Verification → Justification.

Verification Agent сохраняет результат как и раньше, но дополнительно вызывается
post-обработка через Z3 (tools.z3_verifier) и Theorem DB.
Эта пост-обработка реализована в crew_v3.run_analysis_v3().
"""
from crewai import Task

from src.agents.data_agent import create_data_agent
from src.agents.hypothesis_agent import create_hypothesis_agent
from src.agents.formalization_agent import create_formalization_agent
from src.agents.consistency_agent import create_consistency_agent
from src.agents.verification_agent import create_verification_agent
from src.agents.justification_agent import create_justification_agent


def create_tasks_v3(query: str):
    data_agent          = create_data_agent()
    hypothesis_agent    = create_hypothesis_agent()
    formalization_agent = create_formalization_agent()
    consistency_agent   = create_consistency_agent()
    verification_agent  = create_verification_agent()
    justification_agent = create_justification_agent()

    task_data = Task(
        description=(
            f"Аналитический запрос: '{query}'\n\n"
            "1. Выполни semantic_search и hybrid_search\n"
            "2. Объедини результаты, удали дубликаты\n"
            "3. Если фрагментов меньше 5 — переформулируй и повтори\n"
            "4. Верни JSON с query, coverage_assessment, chunks"
        ),
        expected_output=(
            "JSON с полями query, coverage_assessment, chunks "
            "(chunk_id, content, source, page, relevance_score)"
        ),
        agent=data_agent,
    )

    task_hypothesis = Task(
        description=(
            f"На основе фрагментов по запросу '{query}', сформулируй 3-5 гипотез.\n"
            "Каждая гипотеза: id, statement, mechanism, expected_consequences, "
            "verification_approach, novelty_flag."
        ),
        expected_output="JSON-массив из 3-5 гипотез.",
        agent=hypothesis_agent,
        context=[task_data],
    )

    task_formalization = Task(
        description=(
            "Для КАЖДОЙ гипотезы выведи 2-4 формальных следствия через modus tollens "
            "(«если гипотеза верна, то должно быть истинно X»).\n\n"
            "Для каждого следствия определи тип:\n"
            "  - quantitative — есть число/порог. statement_formal вида 'var > 0.5'\n"
            "  - comparative — сравнение двух величин. statement_formal вида 'a > b'\n"
            "  - existential — утверждает существование примеров. "
            "Сформируй search_query для корпусного поиска.\n\n"
            "Также рассчитай formalizability_score [0..1] для каждой гипотезы.\n\n"
            "verification_strategy:\n"
            "  - 'z3_numeric' для quantitative с числом\n"
            "  - 'z3_comparative' для comparative\n"
            "  - 'corpus_search' для existential"
        ),
        expected_output=(
            "JSON-массив объектов: hypothesis_id, original_statement, hypothesis_type "
            "('quantitative'|'qualitative'|'mixed'), formalizability_score, "
            "formal_statements (id, type, statement_natural, statement_formal, "
            "z3_code, variables, falsifiable_by, verification_strategy, search_query)."
        ),
        agent=formalization_agent,
        context=[task_hypothesis],
    )

    task_consistency = Task(
        description=(
            "Проверь попарную согласованность гипотез.\n\n"
            "Для каждой пары (h_i, h_j), i<j:\n"
            "1. Могут ли обе быть истинны одновременно? (текстовое суждение)\n"
            "2. Если у обеих есть Z3-формулы — отметь их для формальной проверки.\n\n"
            "Верни consistency_score = 1 - conflicts/total_pairs."
        ),
        expected_output=(
            "JSON: total_pairs, consistent_pairs, conflicts (массив пар "
            "с reason), consistency_score, z3_checks_pending (список пар "
            "для последующей Z3-проверки)."
        ),
        agent=consistency_agent,
        context=[task_hypothesis, task_formalization],
    )

    task_verification = Task(
        description=(
            "Для каждой гипотезы из списка выполни ДВОЙНУЮ верификацию:\n\n"
            "1. ПОДТВЕРЖДАЮЩИЙ запрос → hybrid_search(alpha=0.7)\n"
            "2. ОПРОВЕРГАЮЩИЙ запрос  → hybrid_search(alpha=0.5)\n"
            "3. Подсчитай |S| и |R|; confidence_score = |S| / (|S| + 1.5*|R|)\n"
            "4. Статус: confirmed >= 0.75, uncertain >= 0.45, rejected < 0.45\n\n"
            "Если у гипотезы есть формальные следствия с числами — попробуй "
            "найти конкретные численные значения в supporting_chunks "
            "(например 'CR=0.661') и упомяни их в verification_notes.\n"
            "Z3-проверка количественных следствий выполнится постпроцессом."
        ),
        expected_output=(
            "JSON-массив: id, statement, supporting_chunks, refuting_chunks, "
            "confidence_score, status, verification_notes."
        ),
        agent=verification_agent,
        context=[task_data, task_hypothesis, task_formalization, task_consistency],
    )

    task_justification = Task(
        description=(
            "Синтезируй финальный отчёт.\n\n"
            "1. Раздели гипотезы по статусам.\n"
            "2. Ранжируй по confidence_score.\n"
            "3. Для каждой confirmed/uncertain напиши justification со ссылками.\n"
            "4. Упомяни результаты Z3-верификации (PROVEN/REFUTED) и "
            "consistency_check (если есть конфликты).\n"
            "5. summary 3-5 предложений.\n"
            "6. metadata: total_hypotheses, confirmed_count, z3_proofs, "
            "z3_refutations, consistency_score, timestamp."
        ),
        expected_output=(
            "JSON: query, confirmed_hypotheses, uncertain_hypotheses, "
            "rejected_hypotheses, consistency, summary, metadata."
        ),
        agent=justification_agent,
        context=[task_data, task_hypothesis, task_formalization,
                 task_consistency, task_verification],
    )

    return (
        [data_agent, hypothesis_agent, formalization_agent,
         consistency_agent, verification_agent, justification_agent],
        [task_data, task_hypothesis, task_formalization,
         task_consistency, task_verification, task_justification],
    )
