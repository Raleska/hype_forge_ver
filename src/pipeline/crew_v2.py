import sys
import os
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
os.environ["OTEL_SDK_DISABLED"] = "true"

import json
import logging
from datetime import datetime

from crewai import Crew, Process

from src.pipeline.tasks_v2 import create_tasks
from src.config import MAX_FEEDBACK_ITERATIONS
from src.pipeline.tracer import AgentTracer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(name)s %(levelname)s %(message)s'
)
logger = logging.getLogger(__name__)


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


def run_analysis(query: str, trace_stem: str = None, trace_dir: str = "./results") -> dict:
    """
    Запускает МАС-анализ запроса.
    trace_stem — если задан, сохраняет трейс в {trace_dir}/{trace_stem}_trace.{json,txt}
    """
    start_time = datetime.now()
    feedback_iterations = 0

    tracer = AgentTracer(query, save_dir=trace_dir) if trace_stem else None

    def _run_crew(q: str):
        agents, tasks = create_tasks(q)

        kwargs = dict(
            agents=agents,
            tasks=tasks,
            process=Process.sequential,
            verbose=True,
            memory=False,
        )
        if tracer:
            kwargs["task_callback"] = tracer.task_callback
            kwargs["step_callback"] = tracer.step_callback

        crew = Crew(**kwargs)

        if tracer:
            with tracer.capture_stdout():
                result = crew.kickoff(inputs={"query": q})
        else:
            result = crew.kickoff(inputs={"query": q})

        return result

    result = _run_crew(query)
    report = _parse_result(result)

    confirmed_count = len(report.get("confirmed_hypotheses", []))
    while confirmed_count == 0 and feedback_iterations < MAX_FEEDBACK_ITERATIONS:
        feedback_iterations += 1
        logger.info(f"Нет подтверждённых гипотез. Итерация обратной связи #{feedback_iterations}")

        expanded_query = f"{query} обзор методов подходы анализ"
        result = _run_crew(expanded_query)
        report = _parse_result(result)
        confirmed_count = len(report.get("confirmed_hypotheses", []))

    duration = (datetime.now() - start_time).total_seconds()
    if isinstance(report, dict):
        report["execution_metadata"] = {
            "query": query,
            "duration_seconds": round(duration, 1),
            "feedback_iterations": feedback_iterations,
            "timestamp": start_time.isoformat()
        }

    if tracer:
        json_path, txt_path = tracer.save(trace_stem)
        logger.info(f"Трейс сохранён: {txt_path}")

    logger.info(
        f"Анализ завершён за {duration:.1f}с. "
        f"Подтверждено: {confirmed_count}. Итераций ОС: {feedback_iterations}"
    )
    return report


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "Как RAG улучшает качество ответов LLM?"
    report = run_analysis(q, trace_stem="test_run", trace_dir="./results")
    print(json.dumps(report, ensure_ascii=False, indent=2))
