import pytest
from unittest.mock import MagicMock, patch


def test_semantic_search_returns_results(mock_qdrant, mock_openai, sample_search_result):
    mock_qdrant.search.return_value = sample_search_result

    from src.tools.qdrant_tools import semantic_search
    results = semantic_search("What is BERT?")

    assert len(results) >= 1
    assert "chunk_id" in results[0]
    assert "content" in results[0]
    assert "relevance_score" in results[0]
    mock_qdrant.search.assert_called_once()


def test_semantic_search_empty_corpus(mock_qdrant, mock_openai):
    mock_qdrant.search.return_value = []

    from src.tools.qdrant_tools import semantic_search
    results = semantic_search("nonexistent topic xyz")

    assert results == []


def test_hybrid_search_has_relevance_score(mock_qdrant, mock_openai, sample_search_result):
    mock_qdrant.search_batch.return_value = [sample_search_result, sample_search_result]

    from src.tools.qdrant_tools import hybrid_search
    results = hybrid_search("transformer attention mechanism")

    assert all("relevance_score" in r for r in results)


def test_deduplication_removes_duplicates(mock_qdrant, mock_openai, sample_search_result):
    # Оба поиска возвращают одни и те же chunk_id
    mock_qdrant.search_batch.return_value = [sample_search_result, sample_search_result]

    from src.tools.qdrant_tools import hybrid_search
    results = hybrid_search("duplicate test")

    chunk_ids = [r["chunk_id"] for r in results]
    assert len(chunk_ids) == len(set(chunk_ids)), "Найдены дублирующиеся chunk_id"


def test_sparse_vector_structure():
    from src.tools.qdrant_tools import _sparse_vector
    result = _sparse_vector("hello world hello")

    assert "indices" in result
    assert "values" in result
    assert len(result["indices"]) == len(result["values"])
    assert all(isinstance(v, float) for v in result["values"])
