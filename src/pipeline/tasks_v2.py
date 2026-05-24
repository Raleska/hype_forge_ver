from crewai import Task
from src.agents.data_agent import create_data_agent
from src.agents.hypothesis_agent import create_hypothesis_agent
from src.agents.verification_agent import create_verification_agent
from src.agents.justification_agent import create_justification_agent


def create_tasks(query: str):
    data_agent = create_data_agent()
    hypothesis_agent = create_hypothesis_agent()
    verification_agent = create_verification_agent()
    justification_agent = create_justification_agent()

    task_data = Task(
        description=(
            f"Аналитический запрос: '{query}'\n\n"
            "1. Выполни semantic_search с этим запросом\n"
            "2. Выполни hybrid_search с этим запросом\n"
            "3. Объедини результаты, удали дубликаты по chunk_id\n"
            "4. Если релевантных фрагментов меньше 5 — переформулируй запрос и повтори\n"
            "5. Верни JSON с полями: query, coverage_assessment, chunks"
        ),
        expected_output=(
            "JSON-объект с полями query (строка), "
            "coverage_assessment ('sufficient' или 'insufficient'), "
            "chunks (список фрагментов с chunk_id, content, source, page, relevance_score)"
        ),
        agent=data_agent
    )

    task_hypothesis = Task(
        description=(
            f"На основе фрагментов документов, найденных по запросу '{query}', "
            "сформулируй 3-5 нетривиальных аналитических гипотез.\n\n"
            "Гипотезы должны:\n"
            "- Опираться на факты из предоставленных фрагментов\n"
            "- Быть проверяемыми эмпирически\n"
            "- Содержать ненулевую новизну (не пересказывать очевидное)\n"
            "- Быть сформулированы на том же языке, что и запрос"
        ),
        expected_output=(
            "JSON-массив из 3-5 объектов с полями: "
            "id, statement, mechanism, expected_consequences, "
            "verification_approach, novelty_flag"
        ),
        agent=hypothesis_agent,
        context=[task_data]
    )

    task_verification = Task(
        description=(
            "Для каждой гипотезы из списка выполни двойную верификацию:\n\n"
            "ДЛЯ КАЖДОЙ ГИПОТЕЗЫ:\n"
            "1. Сформулируй ПОДТВЕРЖДАЮЩИЙ запрос (фраза, которая ПОДТВЕРЖДАЕТ гипотезу)\n"
            "2. Выполни hybrid_search с этим запросом, alpha=0.7\n"
            "3. Сформулируй ОПРОВЕРГАЮЩИЙ запрос (фраза, которая ОПРОВЕРГАЕТ гипотезу)\n"
            "4. Выполни hybrid_search с этим запросом, alpha=0.5\n"
            "5. Вычисли confidence_score = |S| / (|S| + 1.5 * |R|)\n"
            "6. Присвой статус: confirmed >= 0.75, uncertain >= 0.45, rejected < 0.45\n\n"
            "Верни JSON-массив с результатами верификации."
        ),
        expected_output=(
            "JSON-массив объектов с полями: "
            "id, statement, supporting_chunks (list), refuting_chunks (list), "
            "confidence_score (float), status (string), verification_notes (string)"
        ),
        agent=verification_agent,
        context=[task_data, task_hypothesis]
    )

    task_justification = Task(
        description=(
            "Синтезируй финальный аналитический отчёт.\n\n"
            "1. Раздели гипотезы по статусам: confirmed, uncertain, rejected\n"
            "2. Ранжируй confirmed и uncertain по убыванию confidence_score\n"
            "3. Для каждой подтверждённой/неопределённой гипотезы напиши justification "
            "(2-3 предложения с явными ссылками на источники из supporting_chunks)\n"
            "4. Для каждой отклонённой гипотезы укажи rejection_reason\n"
            "5. Напиши summary — 3-5 предложений о главных выводах по запросу\n\n"
            "Верни строгий JSON."
        ),
        expected_output=(
            "JSON-объект: query, confirmed_hypotheses (ranked list), "
            "uncertain_hypotheses, rejected_hypotheses, summary, "
            "metadata (total, confirmed_count, timestamp)"
        ),
        agent=justification_agent,
        context=[task_data, task_hypothesis, task_verification]
    )

    return (
        [data_agent, hypothesis_agent, verification_agent, justification_agent],
        [task_data, task_hypothesis, task_verification, task_justification]
    )
