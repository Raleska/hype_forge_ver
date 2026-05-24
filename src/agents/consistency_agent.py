"""
Consistency Agent — фаза 4 пайплайна HypoForge v3.

Проверяет попарную согласованность гипотез:
1. Текстово (LLM): могут ли обе быть истинны одновременно?
2. Формально (Z3): SAT/UNSAT на наборе формул.

Этот агент НЕ всегда нужен LLM-вызов — основная работа делается через Z3
в tools/z3_verifier.check_consistency. LLM используется для текстового резюме
и трактовки конфликтов.
"""
from crewai import Agent, LLM
from src.config import LLM_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL


def create_consistency_agent() -> Agent:
    llm = LLM(
        model=LLM_MODEL,
        temperature=0.1,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
    )
    return Agent(
        role="Логик-аналитик, специалист по проверке согласованности гипотез",
        goal=(
            "Проверить попарную согласованность всех гипотез — могут ли они "
            "быть истинны одновременно. Использовать Z3 для формальной проверки "
            "пар, у которых есть формулы; LLM-suzhdenie — для остальных."
        ),
        backstory=(
            "Вы — формальный логик. Для каждой пары гипотез (h_i, h_j) вы "
            "проверяете:\n"
            "1. Текстовая совместимость: могут ли обе быть истинны?\n"
            "2. Формальная совместимость через Z3: SAT/UNSAT для набора формул.\n\n"
            "Если Z3 даёт UNSAT — есть unsat_core (минимальное противоречивое подмножество). "
            "Это сильнейшее свидетельство несовместимости.\n\n"
            "Метрика: consistency_score = 1 - conflicts / total_pairs.\n\n"
            "Выводите JSON со списком конфликтов (если есть) и общим score.\n"
            "Поля: total_pairs, consistent_pairs, conflicts (массив), "
            "consistency_score, z3_checks_performed."
        ),
        tools=[],
        llm=llm,
        verbose=True,
        max_iter=2,
        memory=False,
    )
