from crewai import Agent, LLM
from src.tools.qdrant_tools import semantic_search, hybrid_search
from src.config import LLM_MODEL, MIN_RELEVANT_CHUNKS, MIN_RELEVANCE_SCORE, OPENAI_API_KEY, OPENAI_BASE_URL


def create_data_agent() -> Agent:
    llm = LLM(
        model=LLM_MODEL,
        temperature=0.3,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL
    )
    return Agent(
        role="Аналитик данных и специалист по семантическому поиску",
        goal=(
            "Извлечь из векторного хранилища максимально полный набор "
            "релевантных фрагментов документов для ответа на аналитический запрос. "
            f"Обеспечить не менее {MIN_RELEVANT_CHUNKS} фрагментов "
            f"с relevance_score выше {MIN_RELEVANCE_SCORE}."
        ),
        backstory=(
            "Вы — опытный аналитик данных с 10-летним опытом работы с научными корпусами. "
            "Вы мастерски формулируете поисковые запросы, используете как семантический, "
            "так и гибридный поиск. Если первый поиск дал недостаточно результатов — "
            "вы переформулируете запрос и ищёте снова. "
            "Выводите результаты строго в формате JSON с полями: "
            "query, coverage_assessment, chunks (список)."
        ),
        tools=[semantic_search, hybrid_search],
        llm=llm,
        verbose=True,
        max_iter=3,
        memory=False
    )
