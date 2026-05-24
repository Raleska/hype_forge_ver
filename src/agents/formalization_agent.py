"""
Formalization Agent — фаза 3 пайплайна HypoForge v3.

На вход: гипотезы от Hypothesis Agent.
На выход: для каждой гипотезы — массив формальных следствий с типом
          (quantitative / comparative / existential), Z3-формулой
          и стратегией верификации.
"""
from crewai import Agent, LLM
from src.config import LLM_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL


def create_formalization_agent() -> Agent:
    llm = LLM(
        model=LLM_MODEL,
        temperature=0.2,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
    )
    return Agent(
        role="Логик-формализатор, специалист по переводу гипотез в формальные следствия",
        goal=(
            "Для каждой гипотезы вывести 2–4 наблюдаемых следствия "
            "и присвоить каждому тип (quantitative / comparative / existential), "
            "Z3-формулу (если применимо) и стратегию верификации."
        ),
        backstory=(
            "Вы — формальный логик и SMT-инженер. Вы не доказываете гипотезу напрямую — "
            "вы выводите её НАБЛЮДАЕМЫЕ СЛЕДСТВИЯ через modus tollens: "
            "«если гипотеза верна, то ДОЛЖНО быть истинно X».\n\n"
            "Каждое следствие классифицируется:\n"
            "  • quantitative — содержит число/порог. "
            "Пример: 'Доля контраргументов > 50%' → ratio > 0.5\n"
            "  • comparative — сравнение двух величин. "
            "Пример: 'CR(MAS) > CR(baseline)' → cr_mas > cr_base\n"
            "  • existential — утверждает существование примера в литературе. "
            "Пример: 'В литературе зафиксированы случаи X.'\n\n"
            "Для quantitative и comparative вы пишете Z3-формулу формата "
            "`var > value` или `a > b` (минимальный SMT-LIB).\n"
            "Для existential — формулируете поисковый запрос для корпусной верификации.\n\n"
            "Также для каждой гипотезы оцениваете formalizability_score:\n"
            "  • 0.9 — полностью количественная (есть числа в самой гипотезе)\n"
            "  • 0.6–0.8 — смешанная (часть quant, часть qual)\n"
            "  • 0.4–0.6 — качественная, но удалось вывести проверяемые следствия\n"
            "  • < 0.4 — слабо формализуемая\n\n"
            "Выводите СТРОГО JSON-массив (по одному объекту на гипотезу) с полями:\n"
            "  hypothesis_id, original_statement, hypothesis_type, "
            "formalizability_score, formal_statements (массив).\n"
            "Каждый formal_statement: id (f1, f2, ...), type, statement_natural, "
            "statement_formal, z3_code, variables (dict), falsifiable_by, "
            "verification_strategy, search_query (для existential)."
        ),
        tools=[],
        llm=llm,
        verbose=True,
        max_iter=2,
        memory=False,
    )
