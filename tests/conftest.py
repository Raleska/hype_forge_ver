import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
from unittest.mock import MagicMock, patch


@pytest.fixture
def mock_qdrant():
    """Мок Qdrant клиента для юнит-тестов без реального сервера."""
    with patch("src.tools.qdrant_tools.qdrant") as mock:
        yield mock


@pytest.fixture
def mock_openai():
    """Мок OpenAI клиента."""
    with patch("src.tools.qdrant_tools.openai_client") as mock:
        mock.embeddings.create.return_value = MagicMock(
            data=[MagicMock(embedding=[0.1] * 1536)]
        )
        yield mock


@pytest.fixture
def sample_search_result():
    return [
        MagicMock(
            payload={
                "chunk_id": "doc1_c0",
                "content": "BERT is a transformer-based model...",
                "source": "bert_paper.pdf",
                "page": 0
            },
            score=0.92
        ),
        MagicMock(
            payload={
                "chunk_id": "doc1_c1",
                "content": "The attention mechanism allows...",
                "source": "bert_paper.pdf",
                "page": 1
            },
            score=0.85
        )
    ]
