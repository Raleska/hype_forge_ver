"""
Novelty Score — оценка новизны сгенерированной гипотезы.

Идея: сравнить эмбеддинг гипотезы с эмбеддингами всех чанков корпуса.
Если максимальная similarity низкая → гипотеза НЕ пересказ корпуса (novel).
Если высокая → гипотеза ≈ пересказ существующих утверждений (trivial).

Метрика:
    novelty_score = 1 - max(cosine(h_emb, c_emb) for c in corpus_chunks)

Категории:
    novel       (>= 0.4):   качественно новая гипотеза, не дублирует корпус
    combined    (0.20-0.40): комбинация существующих идей
    trivial     (< 0.20):   близкий пересказ конкретного фрагмента

Альтернативные метрики (для оценки разнообразия группы гипотез):
    diversity_score = средний попарный distance между гипотезами одного запроса
"""
from typing import List, Dict, Tuple
import math


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(x*x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def novelty_score(
    hypothesis_embedding: List[float],
    corpus_embeddings: List[List[float]],
) -> Tuple[float, int, float]:
    """
    Returns: (novelty_score, closest_chunk_idx, max_similarity).
    novelty_score in [0, 1]: 1 = полностью новая, 0 = пересказ.
    """
    if not corpus_embeddings:
        return 1.0, -1, 0.0
    sims = [_cosine(hypothesis_embedding, c) for c in corpus_embeddings]
    max_sim = max(sims)
    idx = sims.index(max_sim)
    return 1.0 - max_sim, idx, max_sim


def categorize_novelty(score: float) -> str:
    if score >= 0.40:
        return 'novel'
    elif score >= 0.20:
        return 'combined'
    else:
        return 'trivial'


def diversity_score(hyp_embeddings: List[List[float]]) -> float:
    """
    Среднее попарное cosine distance между гипотезами одного запроса.
    Высокое значение → гипотезы разнообразны.
    Низкое → гипотезы дублируют друг друга.
    """
    if len(hyp_embeddings) < 2:
        return 0.0
    distances = []
    for i in range(len(hyp_embeddings)):
        for j in range(i + 1, len(hyp_embeddings)):
            distances.append(1.0 - _cosine(hyp_embeddings[i], hyp_embeddings[j]))
    return sum(distances) / len(distances)


def evaluate_hypothesis_set(
    hypotheses: List[Dict],
    corpus_embeddings: List[List[float]],
    embed_fn,
) -> Dict:
    """
    Полная оценка набора гипотез:
      novelty per hypothesis + diversity (set-level).
    """
    if not hypotheses:
        return {'per_hypothesis': [], 'avg_novelty': 0.0,
                'diversity_score': 0.0, 'novelty_distribution': {}}

    per = []
    hyp_embs = []
    for h in hypotheses:
        text = h.get('statement') or h.get('hypothesis') or ''
        if not text:
            continue
        emb = embed_fn(text)
        hyp_embs.append(emb)
        sc, closest, max_sim = novelty_score(emb, corpus_embeddings)
        per.append({
            'hypothesis_id': h.get('id', ''),
            'statement_preview': text[:100],
            'novelty_score': round(sc, 4),
            'category': categorize_novelty(sc),
            'closest_chunk_idx': closest,
            'max_similarity': round(max_sim, 4),
        })

    avg_nov = sum(p['novelty_score'] for p in per) / max(len(per), 1)
    div = diversity_score(hyp_embs)

    distribution = {'novel': 0, 'combined': 0, 'trivial': 0}
    for p in per:
        distribution[p['category']] += 1

    return {
        'per_hypothesis': per,
        'avg_novelty': round(avg_nov, 4),
        'diversity_score': round(div, 4),
        'novelty_distribution': distribution,
    }


if __name__ == '__main__':
    print('Test novelty score module...')

    # Тестовый случай: гипотеза vs корпус
    h_emb = [1.0, 0.0, 0.0]  # вектор A
    corpus = [
        [0.9, 0.1, 0.0],   # очень похож на h
        [0.0, 1.0, 0.0],   # ортогонален
        [0.0, 0.0, 1.0],   # ортогонален
    ]
    nov, idx, max_sim = novelty_score(h_emb, corpus)
    print(f'Novelty: {nov:.4f}, closest: {idx}, max_sim: {max_sim:.4f}')
    assert 0 < nov < 0.2, 'Близкий вектор должен дать низкую novelty'

    print(f'Category: {categorize_novelty(nov)}')

    # Diversity
    hyps = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    div = diversity_score(hyps)
    print(f'Diversity (orthogonal): {div:.4f}')
    assert div > 0.9, 'Ортогональные векторы должны дать высокий diversity'

    print('OK')
