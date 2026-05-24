import pytest
from unittest.mock import patch, MagicMock


def test_data_agent_creation():
    with patch("src.agents.data_agent.ChatOpenAI"):
        from src.agents.data_agent import create_data_agent
        agent = create_data_agent()

    assert agent.role is not None
    assert "семантическому поиску" in agent.role
    assert len(agent.tools) == 2


def test_hypothesis_agent_no_tools():
    with patch("src.agents.hypothesis_agent.ChatOpenAI"):
        from src.agents.hypothesis_agent import create_hypothesis_agent
        agent = create_hypothesis_agent()

    assert agent.tools == []
    assert "гипотез" in agent.role.lower()


def test_verification_agent_has_hybrid_search():
    with patch("src.agents.verification_agent.ChatOpenAI"):
        from src.agents.verification_agent import create_verification_agent
        agent = create_verification_agent()

    assert len(agent.tools) == 1
    assert "верификатор" in agent.role.lower()


def test_justification_agent_no_tools():
    with patch("src.agents.justification_agent.ChatOpenAI"):
        from src.agents.justification_agent import create_justification_agent
        agent = create_justification_agent()

    assert agent.tools == []
    assert "отчёт" in agent.goal.lower()
