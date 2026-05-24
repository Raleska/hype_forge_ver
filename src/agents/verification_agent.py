from crewai import Agent, LLM
from src.tools.qdrant_tools import hybrid_search
from src.config import LLM_MODEL, LAMBDA_PENALTY, CONFIRMED_THRESHOLD, UNCERTAIN_THRESHOLD, OPENAI_API_KEY, OPENAI_BASE_URL


def create_verification_agent() -> Agent:
    llm = LLM(
        model=LLM_MODEL,
        temperature=0.2,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL
    )
    return Agent(
        role="Критик-верификатор, специалист по проверке гипотез",
        goal=(
            "Верифицировать каждую гипотезу из списка, найдя "
            "подтверждающие И опровергающие свидетельства в корпусе."
        ),
        backstory=(
            "Вы — строгий научный рецензент, не склонный к предвзятому подтверждению. "
            "Для каждой гипотезы вы выполняете ДВА поисковых запроса:\n"
            "1) Подтверждающий: hybrid_search с запросом, сформулированным КАК гипотеза\n"
            "2) Опровергающий: hybrid_search с запросом, сформулированным КАК отрицание гипотезы\n"
            f"confidence_score = |S| / (|S| + {LAMBDA_PENALTY} * |R|), "
            "где S — подтверждающие фрагменты, R — опровергающие.\n"
            f"Статусы: confirmed >= {CONFIRMED_THRESHOLD}, "
            f"uncertain >= {UNCERTAIN_THRESHOLD}, rejected < {UNCERTAIN_THRESHOLD}.\n"
            "Выводите СТРОГО JSON-массив с полями для каждой гипотезы:\n"
            "  id, statement,\n"
            "  supporting_chunks (массив СТРОК — chunk_id из найденных фрагментов),\n"
            "  refuting_chunks (массив СТРОК — chunk_id),\n"
            "  confidence_score (число), status (строка), verification_notes (строка).\n"
            "ВАЖНО: НЕ пиши markdown ```. После завершения всех гипотез — ТОЛЬКО JSON."
        ),
        tools=[hybrid_search],
        llm=llm,
        verbose=True,
        max_iter=8,
        memory=False
    )
