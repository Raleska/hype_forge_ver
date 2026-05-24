import sys, os
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
os.environ["OTEL_SDK_DISABLED"] = "true"

import json, random, time
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance, SparseVectorParams, SparseIndexParams,
    PointStruct, SparseVector
)
from src.tools.qdrant_tools import _get_embedding, _sparse_vector
from src.config import QDRANT_URL, EMBEDDING_DIM

SCIFACT_CORPUS  = r'data/scifact/data/corpus.jsonl'
SCIFACT_CLAIMS  = r'data/scifact/data/claims_train.jsonl'
COLLECTION_NAME = 'scifact'
MAX_DOCS        = 5183   # индексируем весь корпус для честного Recall@K
BATCH_SIZE      = 50

random.seed(42)


def load_corpus():
    docs = {}
    with open(SCIFACT_CORPUS, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            docs[d['doc_id']] = d
    return docs


def load_labeled_claims():
    claims = []
    with open(SCIFACT_CLAIMS, encoding='utf-8') as f:
        for line in f:
            c = json.loads(line)
            if c.get('evidence'):
                claims.append(c)
    return claims


def get_claim_label(claim):
    """SUPPORT / CONTRADICT / NEI — берём первый label из evidence."""
    for doc_id, ev_list in claim['evidence'].items():
        for ev in ev_list:
            return ev['label'], int(doc_id)
    return 'NEI', None


def select_docs(claims, corpus, max_docs):
    """
    Честная выборка: случайные max_docs документов из корпуса.
    Gold docs специально НЕ гарантируются — это даёт честный Recall@K.
    """
    all_ids = list(corpus.keys())
    random.shuffle(all_ids)
    selected = all_ids[:max_docs]

    # Для справки: сколько gold docs попало случайно
    referenced = set()
    for c in claims:
        for doc_id in c['evidence'].keys():
            referenced.add(int(doc_id))
    gold_in_selected = sum(1 for d in selected if d in referenced)
    print(f'Gold docs in random sample: {gold_in_selected}/{len(referenced)} '
          f'({gold_in_selected/len(referenced):.1%} coverage)')
    print(f'Total docs to index: {len(selected)}')
    return selected


def prepare_collection(qdrant):
    existing = [c.name for c in qdrant.get_collections().collections]
    if COLLECTION_NAME in existing:
        print(f'Collection {COLLECTION_NAME!r} already exists — skipping creation.')
        count = qdrant.count(COLLECTION_NAME).count
        print(f'  Points: {count}')
        if count > 100:
            return False  # already indexed
        qdrant.delete_collection(COLLECTION_NAME)

    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={'': VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE)},
        sparse_vectors_config={'text': SparseVectorParams(index=SparseIndexParams(on_disk=False))}
    )
    print(f'Collection {COLLECTION_NAME!r} created.')
    return True


def index_docs(qdrant, corpus, doc_ids):
    batch, total = [], 0
    for i, doc_id in enumerate(doc_ids):
        doc = corpus[doc_id]
        text = doc['title'] + ' ' + ' '.join(doc['abstract'])

        try:
            dense  = _get_embedding(text[:4000])
            sparse = _sparse_vector(text[:2000])
        except Exception as e:
            print(f'  Embedding error for {doc_id}: {e}')
            continue

        batch.append(PointStruct(
            id=doc_id,
            vector={
                '': dense,
                'text': SparseVector(indices=sparse['indices'], values=sparse['values'])
            },
            payload={
                'doc_id': doc_id,
                'title': doc['title'],
                'abstract': ' '.join(doc['abstract'])[:1000],
                'chunk_id': f'scifact_{doc_id}',
            }
        ))

        if len(batch) >= BATCH_SIZE:
            qdrant.upsert(collection_name=COLLECTION_NAME, points=batch)
            total += len(batch)
            print(f'  Indexed {total}/{len(doc_ids)} docs...')
            batch = []
            time.sleep(0.3)

    if batch:
        qdrant.upsert(collection_name=COLLECTION_NAME, points=batch)
        total += len(batch)

    print(f'Done. Total indexed: {total}')


if __name__ == '__main__':
    qdrant = QdrantClient(url=QDRANT_URL)
    print('Loading corpus...')
    corpus = load_corpus()
    print(f'Corpus size: {len(corpus)} docs')

    claims = load_labeled_claims()
    print(f'Labeled claims: {len(claims)}')

    doc_ids = select_docs(claims, corpus, MAX_DOCS)

    need_index = prepare_collection(qdrant)
    if need_index:
        print(f'Indexing {len(doc_ids)} documents...')
        index_docs(qdrant, corpus, doc_ids)
    else:
        print('Already indexed, skipping.')

    print('\nSciFact collection ready.')
