import json
import pytest
from unittest.mock import patch, MagicMock


MOCK_REPORT = {
    "query": "Тестовый запрос",
    "confirmed_hypotheses": [
        {
            "rank": 1,
            "id": "h1",
            "statement": "Тестовая гипотеза",
            "confidence_score": 0.81,
            "justification": "Подтверждается источником [doc1]",
            "sources": ["doc1.pdf"]
        }
    ],
    "uncertain_hypotheses": [],
    "rejected_hypotheses": [],
    "summary": "Тестовый вывод.",
    "metadata": {
        "total_hypotheses": 1,
        "confirmed_count": 1,
        "timestamp": "2024-05-15T12:00:00"
    }
}


def test_run_analysis_returns_dict():
    with patch("src.pipeline.crew_v2.Crew") as MockCrew, \
         patch("src.pipeline.crew_v2.create_tasks") as mock_tasks, \
         patch("src.pipeline.crew_v2.ChatOpenAI"):

        mock_tasks.return_value = ([], [])
        instance = MockCrew.return_value
        instance.kickoff.return_value = json.dumps(MOCK_REPORT)

        from src.pipeline.crew_v2 import run_analysis
        result = run_analysis("Тестовый запрос")

    assert isinstance(result, dict)
    assert "confirmed_hypotheses" in result
    assert "execution_metadata" in result


def test_run_analysis_adds_metadata():
    with patch("src.pipeline.crew_v2.Crew") as MockCrew, \
         patch("src.pipeline.crew_v2.create_tasks") as mock_tasks, \
         patch("src.pipeline.crew_v2.ChatOpenAI"):

        mock_tasks.return_value = ([], [])
        instance = MockCrew.return_value
        instance.kickoff.return_value = json.dumps(MOCK_REPORT)

        from src.pipeline.crew_v2 import run_analysis
        result = run_analysis("Тестовый запрос")

    meta = result["execution_metadata"]
    assert "duration_seconds" in meta
    assert "feedback_iterations" in meta
    assert meta["query"] == "Тестовый запрос"


def test_feedback_loop_triggers_on_zero_confirmed():
    empty_report = {
        "confirmed_hypotheses": [],
        "uncertain_hypotheses": [],
        "rejected_hypotheses": []
    }
    # Второй вызов возвращает отчёт с confirmed гипотезой
    filled_report = MOCK_REPORT.copy()

    call_count = 0

    def side_effect(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return json.dumps(empty_report if call_count == 1 else filled_report)

    with patch("src.pipeline.crew_v2.Crew") as MockCrew, \
         patch("src.pipeline.crew_v2.create_tasks") as mock_tasks, \
         patch("src.pipeline.crew_v2.ChatOpenAI"):

        mock_tasks.return_value = ([], [])
        instance = MockCrew.return_value
        instance.kickoff.side_effect = side_effect

        from src.pipeline.crew_v2 import run_analysis
        result = run_analysis("Тестовый запрос")

    assert result["execution_metadata"]["feedback_iterations"] == 1
