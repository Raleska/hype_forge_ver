"""
Анализ novelty всех 30 запросов из B1.

Для каждой гипотезы из results/v3/{level}_{n}.json:
  1. Получить эмбеддинг гипотезы
  2. Сравнить со всеми чанками корпуса analytical_knowledge
  3. Посчитать novelty_score и категорию

Результат: results/v3/novelty_analysis.json + .md
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import json
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from qdrant_client import QdrantClient
from src.tools.qdrant_tools import _get_embedding
from src.tools.novelty import (
    novelty_score, categorize_novelty, diversity_score,
)
from src.config import QDRANT_URL, COLLECTION_NAME

RESULTS_DIR = Path('results/v3')


def load_corpus_embeddings(qdrant: QdrantClient, max_n: int = 500):
    """Получить все эмбеддинги из collection (default vector)."""
    all_points, _ = qdrant.scroll(
        collection_name=COLLECTION_NAME,
        limit=max_n, with_payload=False, with_vectors=True,
    )
    embs = []
    for p in all_points:
        v = p.vector
        if isinstance(v, dict):
            v = v.get('') or v.get('default')
        if v:
            embs.append(v)
    return embs


def get_hypotheses_from_v3_json(path: Path):
    data = json.load(open(path, encoding='utf-8'))
    hyps = []
    for section in ['confirmed_hypotheses', 'uncertain_hypotheses', 'rejected_hypotheses']:
        for h in data.get(section, []) or []:
            text = h.get('hypothesis') or h.get('statement') or ''
            if text:
                hyps.append({
                    'statement': text,
                    'status': section.replace('_hypotheses', ''),
                    'confidence_score': h.get('confidence_score'),
                })
    return hyps, data.get('execution_metadata', {}).get('query', '')


def analyze():
    qdrant = QdrantClient(url=QDRANT_URL, timeout=30)
    print('Loading corpus embeddings...')
    corpus_embs = load_corpus_embeddings(qdrant)
    print(f'  Loaded {len(corpus_embs)} embeddings from {COLLECTION_NAME}')

    all_results = []
    json_files = sorted(RESULTS_DIR.glob('*.json'))
    json_files = [f for f in json_files
                  if 'trace' not in f.name and 'analysis' not in f.name and 'novelty' not in f.name]

    for jf in json_files:
        hyps, query = get_hypotheses_from_v3_json(jf)
        if not hyps:
            continue

        per_hyp = []
        hyp_embs = []
        for h in hyps:
            try:
                emb = _get_embedding(h['statement'])
                hyp_embs.append(emb)
                sc, closest_idx, max_sim = novelty_score(emb, corpus_embs)
                per_hyp.append({
                    'statement_preview': h['statement'][:120],
                    'status': h['status'],
                    'confidence_score': h.get('confidence_score'),
                    'novelty_score': round(sc, 4),
                    'category': categorize_novelty(sc),
                    'max_similarity': round(max_sim, 4),
                })
            except Exception as e:
                print(f'  err: {e}')

        div = diversity_score(hyp_embs) if len(hyp_embs) > 1 else 0
        avg_nov = (sum(p['novelty_score'] for p in per_hyp) / len(per_hyp)) if per_hyp else 0

        result = {
            'file': jf.name,
            'query': query[:120],
            'level': jf.stem.split('_')[0],
            'hypotheses': per_hyp,
            'avg_novelty': round(avg_nov, 4),
            'diversity_score': round(div, 4),
            'distribution': {
                'novel':   sum(1 for p in per_hyp if p['category'] == 'novel'),
                'combined':sum(1 for p in per_hyp if p['category'] == 'combined'),
                'trivial': sum(1 for p in per_hyp if p['category'] == 'trivial'),
            },
        }
        all_results.append(result)
        print(f'  {jf.stem}: avg_nov={avg_nov:.3f}, div={div:.3f}, '
              f'novel={result["distribution"]["novel"]}, '
              f'combined={result["distribution"]["combined"]}, '
              f'trivial={result["distribution"]["trivial"]}')

    # Aggregate
    levels = {'simple': [], 'medium': [], 'complex': []}
    all_hyps = []
    for r in all_results:
        if r['level'] in levels:
            levels[r['level']].append(r)
        all_hyps.extend(r['hypotheses'])

    summary = {
        'total_hypotheses': len(all_hyps),
        'avg_novelty_overall': round(
            sum(p['novelty_score'] for p in all_hyps) / max(len(all_hyps), 1), 4),
        'distribution_overall': {
            'novel':    sum(1 for p in all_hyps if p['category'] == 'novel'),
            'combined': sum(1 for p in all_hyps if p['category'] == 'combined'),
            'trivial':  sum(1 for p in all_hyps if p['category'] == 'trivial'),
        },
        'by_level': {}
    }
    for level, queries in levels.items():
        if queries:
            l_hyps = [p for q in queries for p in q['hypotheses']]
            summary['by_level'][level] = {
                'n_queries': len(queries),
                'n_hypotheses': len(l_hyps),
                'avg_novelty': round(sum(p['novelty_score'] for p in l_hyps) / max(len(l_hyps),1), 4),
                'avg_diversity': round(sum(q['diversity_score'] for q in queries) / max(len(queries),1), 4),
                'distribution': {
                    'novel':    sum(1 for p in l_hyps if p['category'] == 'novel'),
                    'combined': sum(1 for p in l_hyps if p['category'] == 'combined'),
                    'trivial':  sum(1 for p in l_hyps if p['category'] == 'trivial'),
                }
            }

    out_json = RESULTS_DIR / 'novelty_analysis.json'
    out_json.write_text(json.dumps({
        'summary': summary,
        'per_query': all_results,
    }, ensure_ascii=False, indent=2), encoding='utf-8')

    md = ['# Анализ новизны гипотез — HypoForge v3', '',
          '## Сводная статистика', '',
          f'- Всего гипотез: **{summary["total_hypotheses"]}**',
          f'- Средняя novelty: **{summary["avg_novelty_overall"]}**',
          f'- Distribution: novel={summary["distribution_overall"]["novel"]}, '
          f'combined={summary["distribution_overall"]["combined"]}, '
          f'trivial={summary["distribution_overall"]["trivial"]}', '',
          '## По уровню сложности', '',
          '| Level | Queries | Hyps | Avg Novelty | Avg Diversity | Novel | Combined | Trivial |',
          '|-------|---------|------|-------------|---------------|-------|----------|---------|']
    for level, d in summary['by_level'].items():
        md.append(f'| {level} | {d["n_queries"]} | {d["n_hypotheses"]} | '
                  f'{d["avg_novelty"]} | {d["avg_diversity"]} | '
                  f'{d["distribution"]["novel"]} | {d["distribution"]["combined"]} | '
                  f'{d["distribution"]["trivial"]} |')
    md.append('')
    md.append('**Категории:**')
    md.append('- `novel` (≥0.40): качественно новая гипотеза, не пересказ корпуса')
    md.append('- `combined` (0.20-0.40): комбинация существующих идей')
    md.append('- `trivial` (<0.20): близкий пересказ конкретного фрагмента')
    md.append('')
    md.append('**Avg Diversity** — средняя cosine distance между гипотезами одного запроса. ')
    md.append('Высокое значение → разнообразный набор. Низкое → дубликаты.')

    out_md = RESULTS_DIR / 'novelty_analysis.md'
    out_md.write_text('\n'.join(md), encoding='utf-8')

    print('\n' + '=' * 60)
    print('Novelty Analysis Summary')
    print('=' * 60)
    print(f'  Total hypotheses:    {summary["total_hypotheses"]}')
    print(f'  Avg novelty:         {summary["avg_novelty_overall"]}')
    print(f'  Distribution: novel={summary["distribution_overall"]["novel"]}, '
          f'combined={summary["distribution_overall"]["combined"]}, '
          f'trivial={summary["distribution_overall"]["trivial"]}')
    for level, d in summary['by_level'].items():
        print(f'  {level:8} avg_nov={d["avg_novelty"]:.3f}, div={d["avg_diversity"]:.3f}')
    print()
    print(f'Saved: {out_json}, {out_md}')


if __name__ == '__main__':
    analyze()
