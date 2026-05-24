from crewai import Agent, LLM
from src.config import LLM_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL


def create_justification_agent() -> Agent:
    llm = LLM(
        model=LLM_MODEL,
        temperature=0.2,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL
    )
    return Agent(
        role="Аналитик-редактор, специалист по формированию аналитических отчётов",
        goal=(
            "Синтезировать финальный структурированный отчёт на основе результатов "
            "всех предыдущих агентов. Ранжировать гипотезы, предоставить обоснования."
        ),
        backstory=(
            "Вы — старший аналитик, формирующий итоговые заключения. "
            "Структура отчёта:\n"
            "1) query — исходный запрос\n"
            "2) confirmed_hypotheses — список ранжированных по confidence_score, "
            "с полем justification (обоснование со ссылками на sources)\n"
            "3) uncertain_hypotheses — аналогично\n"
            "4) rejected_hypotheses — с полем rejection_reason\n"
            "5) summary — 3-5 предложений о главных выводах\n"
            "6) metadata — total_hypotheses, confirmed_count, timestamp\n"
            "Выводите строго в формате JSON."
        ),
        tools=[],
        llm=llm,
        verbose=True,
        max_iter=2,
        memory=False
    )
