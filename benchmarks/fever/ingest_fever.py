"""
B2: загрузка FEVER в Qdrant для бенчмарка fact-verification.

FEVER — классический бенчмарк (Thorne et al., 2018). 185k claims на основе
Wikipedia.

Используем:
  - HuggingFace `fever/fever` для claims dev
  - HuggingFace `fever/fever` config 'wiki_pages' для evidence

Альтернативно — через ir_datasets, но beir/fever тоже доступен.
Проще скачать прямые JSONL с Wikipedia evidence:
https://fever.ai/dataset/fever.html

ENV:
  FEVER_CLAIMS_PATH (default: data/fever/shared_task_dev.jsonl)
  FEVER_WIKI_PATH   (default: data/fever/wiki-pages/)

Использование:
  python benchmarks/fever/ingest_fever.py --max-evidence 50000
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
import urllib.request
import zipfile

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance, SparseVectorParams, SparseIndexParams,
    PointStruct, SparseVector,
)
from src.tools.qdrant_tools import _get_embedding, _sparse_vector
from src.config import QDRANT_URL, EMBEDDING_DIM


DATA_DIR = Path("./data/fever")
COLLECTION = "fever"
BATCH_SIZE = 50

CLAIMS_URL = "https://fever.ai/download/fever/shared_task_dev.jsonl"
WIKI_URL   = "https://fever.ai/download/fever/wiki-pages.zip"


def download(url: str, target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        print(f"  already have {target}")
        return
    print(f"Downloading {url} ...")
    urllib.request.urlretrieve(url, target)
    print(f"  saved {target.stat().st_size / 1e6:.1f} MB")


def ensure_data():
    claims_path = DATA_DIR / "shared_task_dev.jsonl"
    wiki_zip    = DATA_DIR / "wiki-pages.zip"
    wiki_dir    = DATA_DIR / "wiki-pages"

    download(CLAIMS_URL, claims_path)

    if not wiki_dir.exists() or not list(wiki_dir.glob("*.jsonl")):
        download(WIKI_URL, wiki_zip)
        print(f"Extracting {wiki_zip} ...")
        with zipfile.ZipFile(wiki_zip) as z:
            z.extractall(DATA_DIR)
        print(f"  done -> {wiki_dir}")
    return claims_path, wiki_dir


def load_claims(path: Path, max_n: int = None):
    claims = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            c = json.loads(line)
            claims.append(c)
            if max_n and len(claims) >= max_n:
                break
    return claims


def load_evidence_pages(wiki_dir: Path, needed_titles: set, max_evidence: int):
    """
    Загружает страницы Википедии — только те, что упоминаются в evidence.
    Остальные пропускает чтобы не индексировать ненужное.
    """
    docs = {}
    files = sorted(wiki_dir.glob("*.jsonl"))
    print(f"  scanning {len(files)} wiki shard files...")
    for fpath in files:
        with open(fpath, encoding='utf-8') as f:
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                title = d.get('id', '')
                if not title or title not in needed_titles:
                    continue
                text = d.get('text', '')
                if not text:
                    continue
                docs[title] = text
                if len(docs) >= max_evidence:
                    return docs
    return docs


def collect_needed_titles(claims):
    needed = set()
    for c in claims:
        ev = c.get('evidence') or []
        for ev_set in ev:
            for piece in ev_set:
                if isinstance(piece, list) and len(piece) >= 3:
                    title = piece[2]
                    if isinstance(title, str):
                        needed.add(title)
    return needed


def ensure_collection(qdrant: QdrantClient, recreate: bool = False):
    existing = [c.name for c in qdrant.get_collections().collections]
    if COLLECTION in existing:
        if recreate:
            qdrant.delete_collection(COLLECTION)
        else:
            count = qdrant.count(COLLECTION).count
            if count > 100:
                print(f"  collection '{COLLECTION}' has {count} points — skip")
                return False
            qdrant.delete_collection(COLLECTION)
    qdrant.create_collection(
        collection_name=COLLECTION,
        vectors_config={'': VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE)},
        sparse_vectors_config={'text': SparseVectorParams(index=SparseIndexParams(on_disk=False))}
    )
    return True


def ingest(max_claims: int = 1000, max_evidence: int = 50000, recreate: bool = False):
    claims_path, wiki_dir = ensure_data()
    claims = load_claims(claims_path, max_n=max_claims)
    print(f"Claims loaded: {len(claims)}")

    needed_titles = collect_needed_titles(claims)
    print(f"Wiki titles referenced by these claims: {len(needed_titles)}")

    docs = load_evidence_pages(wiki_dir, needed_titles, max_evidence=max_evidence)
    print(f"Wiki pages loaded: {len(docs)}")

    qdrant = QdrantClient(url=QDRANT_URL)
    if not ensure_collection(qdrant, recreate=recreate):
        return COLLECTION, len(docs)

    batch = []
    total = 0
    for i, (title, text) in enumerate(docs.items()):
        try:
            dense = _get_embedding(text[:4000])
            sparse = _sparse_vector(text[:2000])
        except Exception as e:
            print(f"  embed err for {title}: {e}")
            continue

        batch.append(PointStruct(
            id=i,
            vector={
                '': dense,
                'text': SparseVector(indices=sparse['indices'], values=sparse['values']),
            },
            payload={
                'doc_id': title,
                'title': title,
                'abstract': text[:1500],
                'chunk_id': f'fever_{title}',
            }
        ))
        if len(batch) >= BATCH_SIZE:
            qdrant.upsert(collection_name=COLLECTION, points=batch)
            total += len(batch)
            print(f"  {total}/{len(docs)} indexed")
            batch = []
            time.sleep(0.2)
    if batch:
        qdrant.upsert(collection_name=COLLECTION, points=batch)
        total += len(batch)

    print(f"FEVER collection ready. Indexed: {total}")
    return COLLECTION, total


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-claims', type=int, default=1000)
    parser.add_argument('--max-evidence', type=int, default=50000)
    parser.add_argument('--recreate', action='store_true')
    args = parser.parse_args()
    ingest(args.max_claims, args.max_evidence, args.recreate)
