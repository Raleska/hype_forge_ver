"""
B3: загрузка BEIR-датасетов в Qdrant для retrieval-бенчмарка.

Поддерживаемые датасеты:
  - nfcorpus  (3.6k med abstracts, 323 queries)
  - trec-covid (171k abstracts, 50 queries) — берём subsample 50k
  - scifact   (5.2k bio abstracts, 300 queries) — уже есть, переиспользуем

Использует BEIR API (datasets autoinstall).
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import os
import json
import time
import argparse
import zipfile
import urllib.request

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance, SparseVectorParams, SparseIndexParams,
    PointStruct, SparseVector,
)
from src.tools.qdrant_tools import _get_embedding, _sparse_vector
from src.config import QDRANT_URL, EMBEDDING_DIM


BEIR_DATASETS = {
    "nfcorpus": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip",
    "trec-covid": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/trec-covid.zip",
    "scifact": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
}

DATA_ROOT = Path("./data/beir")
BATCH_SIZE = 50


def download_dataset(name: str) -> Path:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    url = BEIR_DATASETS[name]
    zip_path = DATA_ROOT / f"{name}.zip"
    extract_path = DATA_ROOT / name

    if extract_path.exists() and (extract_path / "corpus.jsonl").exists():
        print(f"[{name}] already extracted at {extract_path}")
        return extract_path

    if not zip_path.exists():
        print(f"[{name}] downloading from {url}")
        urllib.request.urlretrieve(url, zip_path)
        print(f"  saved {zip_path.stat().st_size / 1e6:.1f} MB")

    print(f"[{name}] extracting...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_ROOT)
    print(f"  done -> {extract_path}")
    return extract_path


def load_corpus(dataset_dir: Path, max_docs: int = None):
    corpus_path = dataset_dir / "corpus.jsonl"
    docs = {}
    with open(corpus_path, encoding='utf-8') as f:
        for i, line in enumerate(f):
            d = json.loads(line)
            docs[d['_id']] = {
                'title': d.get('title', ''),
                'text': d.get('text', ''),
            }
            if max_docs and len(docs) >= max_docs:
                break
    return docs


def load_queries(dataset_dir: Path):
    qpath = dataset_dir / "queries.jsonl"
    queries = {}
    with open(qpath, encoding='utf-8') as f:
        for line in f:
            q = json.loads(line)
            queries[q['_id']] = q.get('text', '')
    return queries


def load_qrels(dataset_dir: Path, split: str = "test"):
    qrels_path = dataset_dir / "qrels" / f"{split}.tsv"
    qrels = {}
    with open(qrels_path, encoding='utf-8') as f:
        next(f)
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 3:
                continue
            qid, did, rel = parts[0], parts[1], int(parts[2])
            if rel > 0:
                qrels.setdefault(qid, set()).add(did)
    return qrels


def ensure_collection(qdrant: QdrantClient, name: str, recreate: bool = False):
    existing = [c.name for c in qdrant.get_collections().collections]
    if name in existing:
        if recreate:
            qdrant.delete_collection(name)
        else:
            count = qdrant.count(name).count
            if count > 100:
                print(f"  collection '{name}' already has {count} points, skipping ingest")
                return False
            qdrant.delete_collection(name)
    qdrant.create_collection(
        collection_name=name,
        vectors_config={'': VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE)},
        sparse_vectors_config={'text': SparseVectorParams(index=SparseIndexParams(on_disk=False))}
    )
    print(f"  collection '{name}' created")
    return True


def ingest(name: str, max_docs: int = None, recreate: bool = False):
    dataset_dir = download_dataset(name)
    docs = load_corpus(dataset_dir, max_docs=max_docs)
    print(f"[{name}] corpus loaded: {len(docs)} docs")

    qdrant = QdrantClient(url=QDRANT_URL)
    collection = f"beir_{name.replace('-', '_')}"
    if not ensure_collection(qdrant, collection, recreate=recreate):
        return collection, len(docs)

    batch = []
    total = 0
    skipped = 0
    for i, (doc_id, doc) in enumerate(docs.items()):
        text = (doc['title'] + ' ' + doc['text']).strip()
        if len(text) < 50:
            skipped += 1
            continue

        try:
            dense = _get_embedding(text[:4000])
            sparse = _sparse_vector(text[:2000])
        except Exception as e:
            print(f"  embed err for {doc_id}: {e}")
            continue

        batch.append(PointStruct(
            id=i + 1,
            vector={
                '': dense,
                'text': SparseVector(indices=sparse['indices'], values=sparse['values']),
            },
            payload={
                'doc_id': doc_id,
                'title': doc['title'][:200],
                'abstract': doc['text'][:1500],
                'chunk_id': f'{name}_{doc_id}',
            }
        ))

        if len(batch) >= BATCH_SIZE:
            qdrant.upsert(collection_name=collection, points=batch)
            total += len(batch)
            print(f"  indexed {total}/{len(docs)} docs...")
            batch = []
            time.sleep(0.2)

    if batch:
        qdrant.upsert(collection_name=collection, points=batch)
        total += len(batch)

    print(f"[{name}] done. Indexed {total}, skipped {skipped} short.")
    return collection, total


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+',
                        default=['nfcorpus', 'scifact', 'trec-covid'],
                        help='Which BEIR datasets to ingest')
    parser.add_argument('--max-docs', type=int, default=None,
                        help='Cap docs per dataset (e.g. 50000 for trec-covid)')
    parser.add_argument('--recreate', action='store_true',
                        help='Drop and recreate collections')
    args = parser.parse_args()

    for name in args.datasets:
        if name not in BEIR_DATASETS:
            print(f"Unknown dataset: {name}")
            continue
        max_docs = args.max_docs
        if name == 'trec-covid' and not max_docs:
            max_docs = 50000
        try:
            collection, n = ingest(name, max_docs=max_docs, recreate=args.recreate)
            print(f"  -> Qdrant collection '{collection}' has ~{n} docs")
        except Exception as e:
            print(f"[{name}] FAILED: {e}")
