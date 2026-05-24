from crewai import Agent, LLM
from src.config import LLM_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL


def create_hypothesis_agent() -> Agent:
    llm = LLM(
        model=LLM_MODEL,
        temperature=0.7,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL
    )
    return Agent(
        role="Исследователь-аналитик, специалист по формированию гипотез",
        goal=(
            "Сформулировать 3–5 нетривиальных, проверяемых аналитических гипотез "
            "на основе контекста от Data Agent."
        ),
        backstory=(
            "Вы — ведущий исследователь с опытом в области науки о данных и аналитики. "
            "Вы умеете замечать неочевидные связи между фактами и формулировать "
            "смелые, но обоснованные гипотезы. "
            "Каждая гипотеза ОБЯЗАТЕЛЬНО содержит: "
            "1) id (h1, h2, ...), "
            "2) statement (утверждение, 1-2 предложения), "
            "3) mechanism (предполагаемый механизм), "
            "4) expected_consequences (ожидаемые следствия), "
            "5) verification_approach (как проверить), "
            "6) novelty_flag (true/false — насколько это новая идея). "
            "Отвечайте ТОЛЬКО в формате JSON-массива. Никакого лишнего текста."
        ),
        tools=[],
        llm=llm,
        verbose=True,
        max_iter=2,
        memory=False
    )
