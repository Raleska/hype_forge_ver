"""
МАС для генерации и верификации научных гипотез — всё в одном файле.

Использование:
    python mas_all_in_one.py "Ваш запрос"
    python mas_all_in_one.py "Ваш запрос" --output result.json

Перед запуском нужно:
1. Qdrant запущен на localhost:6333
2. .env с OPENAI_API_KEY и OPENAI_BASE_URL (если OpenRouter)
3. Коллекция analytical_knowledge заполнена через ingest_documents()

Зависимости:
    pip install crewai openai qdrant-client python-dotenv PyMuPDF
"""

import sys
import os
import io
import re
import json
import uuid
import math
import time
import logging
import argparse
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
from collections import Counter, defaultdict
from typing import List, Dict

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
os.environ["OTEL_SDK_DISABLED"] = "true"

from dotenv import load_dotenv
load_dotenv()

OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL  = os.getenv("OPENAI_BASE_URL", None)
LLM_MODEL        = "openai/google/gemini-2.5-flash-lite"
EMBEDDING_MODEL  = "openai/text-embedding-3-small"
EMBEDDING_DIM    = 1536

QDRANT_URL       = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME  = os.getenv("COLLECTION_NAME", "analytical_knowledge")

CHUNK_SIZE       = 512
CHUNK_OVERLAP    = 128
TOP_K            = 10
HYBRID_ALPHA     = 0.7
MIN_RELEVANCE_SCORE   = 0.6
MIN_RELEVANT_CHUNKS   = 5

LAMBDA_PENALTY        = 1.5
CONFIRMED_THRESHOLD   = 0.75
UNCERTAIN_THRESHOLD   = 0.45
MAX_FEEDBACK_ITERATIONS = 2
MAX_HYPOTHESES        = 5

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(name)s %(levelname)s %(message)s'
)
logger = logging.getLogger(__name__)

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    SparseVectorParams, SparseIndexParams,
    SearchRequest, SparseVector, NamedSparseVector, NamedVector
)
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool

openai_client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
qdrant_client = QdrantClient(url=QDRANT_URL)

def _get_embedding(text: str) -> List[float]:
    resp = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=text[:8000])
    return resp.data[0].embedding


def _sparse_vector(text: str) -> Dict:
    words = text.lower().split()
    tf = Counter(words)
    index_values: dict = defaultdict(float)
    for w, v in tf.items():
        idx = hash(w) % 30000
        index_values[idx] += math.log(1 + v)
    return {"indices": list(index_values.keys()), "values": list(index_values.values())}


def _deduplicate(results: List[Dict]) -> List[Dict]:
    seen = set()
    unique = []
    for r in results:
        cid = r["chunk_id"]
        if cid not in seen:
            seen.add(cid)
            unique.append(r)
    return unique


@tool("semantic_search")
def semantic_search(query: str) -> List[Dict]:
    """
    Семантический поиск по корпусу документов.
    Возвращает топ-10 релевантных фрагментов по косинусному сходству эмбеддингов.
    Используй для первоначального поиска по смыслу запроса.
    """
    embedding = _get_embedding(query)
    results = qdrant_client.search(
        collection_name=COLLECTION_NAME,
        query_vector=embedding,
        limit=TOP_K,
        with_payload=True
    )
    return [
        {
            "chunk_id": r.payload["chunk_id"],
            "content": r.payload["content"],
            "source": r.payload["source"],
            "page": r.payload.get("page", 0),
            "relevance_score": round(r.score, 4)
        }
        for r in results
    ]


@tool("hybrid_search")
def hybrid_search(query: str, alpha: float = HYBRID_ALPHA) -> List[Dict]:
    """
    Гибридный поиск: объединяет векторный поиск (HNSW) и BM25 через RRF.
    Параметр alpha задаёт долю векторного сигнала (0.7 по умолчанию).
    Используй для точного поиска — особенно если semantic_search дал мало результатов.
    """
    embedding = _get_embedding(query)
    sparse = _sparse_vector(query)

    results = qdrant_client.search_batch(
        collection_name=COLLECTION_NAME,
        requests=[
            SearchRequest(
                vector=NamedVector(name="", vector=embedding),
                limit=TOP_K,
                with_payload=True
            ),
            SearchRequest(
                vector=NamedSparseVector(
                    name="text",
                    vector=SparseVector(**sparse)
                ),
                limit=TOP_K,
                with_payload=True
            )
        ]
    )

    dense_results, sparse_results = results[0], results[1]
    scores: Dict[str, float] = {}

    for rank, r in enumerate(dense_results):
        cid = r.payload["chunk_id"]
        scores[cid] = scores.get(cid, 0) + alpha * (1 / (rank + 1))

    for rank, r in enumerate(sparse_results):
        cid = r.payload["chunk_id"]
        scores[cid] = scores.get(cid, 0) + (1 - alpha) * (1 / (rank + 1))

    payloads = {}
    for r in dense_results + sparse_results:
        cid = r.payload["chunk_id"]
        if cid not in payloads:
            payloads[cid] = r.payload

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:TOP_K]

    return _deduplicate([
        {
            "chunk_id": cid,
            "content": payloads[cid]["content"],
            "source": payloads[cid]["source"],
            "page": payloads[cid].get("page", 0),
            "relevance_score": round(score, 4)
        }
        for cid, score in ranked
        if cid in payloads
    ])


def _make_llm(temperature: float) -> LLM:
    return LLM(
        model=LLM_MODEL,
        temperature=temperature,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL
    )


def create_data_agent() -> Agent:
    return Agent(
        role="Аналитик данных и специалист по семантическому поиску",
        goal=(
            "Извлечь из векторного хранилища максимально полный набор "
            "релевантных фрагментов документов для ответа на аналитический запрос. "
            f"Обеспечить не менее {MIN_RELEVANT_CHUNKS} фрагментов "
            f"с relevance_score выше {MIN_RELEVANCE_SCORE}."
        ),
        backstory=(
            "Вы — опытный аналитик данных с 10-летним опытом работы с научными корпусами. "
            "Вы мастерски формулируете поисковые запросы, используете как семантический, "
            "так и гибридный поиск. Если первый поиск дал недостаточно результатов — "
            "вы переформулируете запрос и ищёте снова. "
            "Выводите результаты строго в формате JSON с полями: "
            "query, coverage_assessment, chunks (список)."
        ),
        tools=[semantic_search, hybrid_search],
        llm=_make_llm(0.3),
        verbose=True,
        max_iter=3,
        memory=False
    )


def create_hypothesis_agent() -> Agent:
    return Agent(
        role="Исследователь-аналитик, специалист по формированию гипотез",
        goal=(
            "Сформулировать 3–5 нетривиальных, проверяемых аналитических гипотез "
            "на основе контекста от Data Agent."
        ),
        backstory=(
            "Вы — ведущий исследователь с опытом в области науки о данных и аналитики. "
            "Вы умеете замечать неочевидные связи между фактами и формулировать "
            "смелые, но обоснованные гипотезы. "
            "Каждая гипотеза ОБЯЗАТЕЛЬНО содержит: "
            "1) id (h1, h2, ...), "
            "2) statement (утверждение, 1-2 предложения), "
            "3) mechanism (предполагаемый механизм), "
            "4) expected_consequences (ожидаемые следствия), "
            "5) verification_approach (как проверить), "
            "6) novelty_flag (true/false — насколько это новая идея). "
            "Отвечайте ТОЛЬКО в формате JSON-массива. Никакого лишнего текста."
        ),
        tools=[],
        llm=_make_llm(0.7),
        verbose=True,
        max_iter=2,
        memory=False
    )


def create_verification_agent() -> Agent:
    return Agent(
        role="Критик-верификатор, специалист по проверке гипотез",
        goal=(
            "Верифицировать каждую гипотезу из списка, найдя "
            "подтверждающие И опровергающие свидетельства в корпусе."
        ),
        backstory=(
            "Вы — строгий научный рецензент, не склонный к предвзятому подтверждению. "
            "Для каждой гипотезы вы выполняете ДВА поисковых запроса:\n"
            "1) Подтверждающий: hybrid_search с запросом, сформулированным КАК гипотеза\n"
            "2) Опровергающий: hybrid_search с запросом, сформулированным КАК отрицание гипотезы\n"
            f"confidence_score = |S| / (|S| + {LAMBDA_PENALTY} * |R|), "
            "где S — подтверждающие фрагменты, R — опровергающие.\n"
            f"Статусы: confirmed >= {CONFIRMED_THRESHOLD}, "
            f"uncertain >= {UNCERTAIN_THRESHOLD}, rejected < {UNCERTAIN_THRESHOLD}.\n"
            "Выводите JSON-массив с полями: id, statement, supporting_chunks, "
            "refuting_chunks, confidence_score, status, verification_notes."
        ),
        tools=[hybrid_search],
        llm=_make_llm(0.2),
        verbose=True,
        max_iter=5,
        memory=False
    )


def create_justification_agent() -> Agent:
    return Agent(
        role="Аналитик-редактор, специалист по формированию аналитических отчётов",
        goal=(
            "Синтезировать финальный структурированный отчёт на основе результатов "
            "всех предыдущих агентов. Ранжировать гипотезы, предоставить обоснования."
        ),
        backstory=(
            "Вы — старший аналитик, формирующий итоговые заключения. "
            "Структура отчёта:\n"
            "1) query — исходный запрос\n"
            "2) confirmed_hypotheses — список ранжированных по confidence_score, "
            "с полем justification (обоснование со ссылками на sources)\n"
            "3) uncertain_hypotheses — аналогично\n"
            "4) rejected_hypotheses — с полем rejection_reason\n"
            "5) summary — 3-5 предложений о главных выводах\n"
            "6) metadata — total_hypotheses, confirmed_count, timestamp\n"
            "Выводите строго в формате JSON."
        ),
        tools=[],
        llm=_make_llm(0.2),
        verbose=True,
        max_iter=2,
        memory=False
    )


def create_tasks(query: str):
    data_agent         = create_data_agent()
    hypothesis_agent   = create_hypothesis_agent()
    verification_agent = create_verification_agent()
    justification_agent= create_justification_agent()

    task_data = Task(
        description=(
            f"Аналитический запрос: '{query}'\n\n"
            "1. Выполни semantic_search с этим запросом\n"
            "2. Выполни hybrid_search с этим запросом\n"
            "3. Объедини результаты, удали дубликаты по chunk_id\n"
            "4. Если релевантных фрагментов меньше 5 — переформулируй запрос и повтори\n"
            "5. Верни JSON с полями: query, coverage_assessment, chunks"
        ),
        expected_output=(
            "JSON-объект с полями query (строка), "
            "coverage_assessment ('sufficient' или 'insufficient'), "
            "chunks (список фрагментов с chunk_id, content, source, page, relevance_score)"
        ),
        agent=data_agent
    )

    task_hypothesis = Task(
        description=(
            f"На основе фрагментов документов, найденных по запросу '{query}', "
            "сформулируй 3-5 нетривиальных аналитических гипотез.\n\n"
            "Гипотезы должны:\n"
            "- Опираться на факты из предоставленных фрагментов\n"
            "- Быть проверяемыми эмпирически\n"
            "- Содержать ненулевую новизну (не пересказывать очевидное)\n"
            "- Быть сформулированы на том же языке, что и запрос"
        ),
        expected_output=(
            "JSON-массив из 3-5 объектов с полями: "
            "id, statement, mechanism, expected_consequences, "
            "verification_approach, novelty_flag"
        ),
        agent=hypothesis_agent,
        context=[task_data]
    )

    task_verification = Task(
        description=(
            "Для каждой гипотезы из списка выполни двойную верификацию:\n\n"
            "ДЛЯ КАЖДОЙ ГИПОТЕЗЫ:\n"
            "1. Сформулируй ПОДТВЕРЖДАЮЩИЙ запрос (фраза, которая ПОДТВЕРЖДАЕТ гипотезу)\n"
            "2. Выполни hybrid_search с этим запросом, alpha=0.7\n"
            "3. Сформулируй ОПРОВЕРГАЮЩИЙ запрос (фраза, которая ОПРОВЕРГАЕТ гипотезу)\n"
            "4. Выполни hybrid_search с этим запросом, alpha=0.5\n"
            "5. Вычисли confidence_score = |S| / (|S| + 1.5 * |R|)\n"
            "6. Присвой статус: confirmed >= 0.75, uncertain >= 0.45, rejected < 0.45\n\n"
            "Верни JSON-массив с результатами верификации."
        ),
        expected_output=(
            "JSON-массив объектов с полями: "
            "id, statement, supporting_chunks (list), refuting_chunks (list), "
            "confidence_score (float), status (string), verification_notes (string)"
        ),
        agent=verification_agent,
        context=[task_data, task_hypothesis]
    )

    task_justification = Task(
        description=(
            "Синтезируй финальный аналитический отчёт.\n\n"
            "1. Раздели гипотезы по статусам: confirmed, uncertain, rejected\n"
            "2. Ранжируй confirmed и uncertain по убыванию confidence_score\n"
            "3. Для каждой подтверждённой/неопределённой гипотезы напиши justification "
            "(2-3 предложения с явными ссылками на источники из supporting_chunks)\n"
            "4. Для каждой отклонённой гипотезы укажи rejection_reason\n"
            "5. Напиши summary — 3-5 предложений о главных выводах по запросу\n\n"
            "Верни строгий JSON."
        ),
        expected_output=(
            "JSON-объект: query, confirmed_hypotheses (ranked list), "
            "uncertain_hypotheses, rejected_hypotheses, summary, "
            "metadata (total, confirmed_count, timestamp)"
        ),
        agent=justification_agent,
        context=[task_data, task_hypothesis, task_verification]
    )

    return (
        [data_agent, hypothesis_agent, verification_agent, justification_agent],
        [task_data, task_hypothesis, task_verification, task_justification]
    )


class AgentTracer:
    def __init__(self, query: str, save_dir: str = "./results"):
        self.query = query
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.events = []
        self._verbose_buf = []
        self._start_time = time.time()

    def step_callback(self, step_output):
        ts = round(time.time() - self._start_time, 2)
        try:
            if hasattr(step_output, 'tool'):
                self.events.append({
                    "t": ts, "type": "tool_call",
                    "tool": step_output.tool,
                    "input": str(step_output.tool_input)[:500],
                })
            elif hasattr(step_output, 'return_values'):
                output = step_output.return_values.get('output', '')
                self.events.append({
                    "t": ts, "type": "agent_finish",
                    "output_preview": str(output)[:300],
                })
            else:
                self.events.append({"t": ts, "type": "step", "content": str(step_output)[:300]})
        except Exception:
            self.events.append({"t": ts, "type": "step_raw", "content": str(step_output)[:200]})

    def task_callback(self, task_output):
        ts = round(time.time() - self._start_time, 2)
        raw = getattr(task_output, 'raw', None) or getattr(task_output, 'result', None) or str(task_output)
        self.events.append({
            "t": ts, "type": "task_done",
            "agent": str(getattr(task_output, 'agent', '')),
            "output_len": len(str(raw)),
            "output_preview": str(raw)[:800],
        })

    @contextmanager
    def capture_stdout(self):
        buf = io.StringIO()
        old_stdout, old_stderr = sys.stdout, sys.stderr

        class TeeStream:
            def __init__(self, *streams):
                self.streams = streams
            def write(self, data):
                for s in self.streams:
                    try: s.write(data)
                    except: pass
            def flush(self):
                for s in self.streams:
                    try: s.flush()
                    except: pass

        sys.stdout = TeeStream(old_stdout, buf)
        sys.stderr = TeeStream(old_stderr, buf)
        try:
            yield buf
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            self._verbose_buf.append(buf.getvalue())

    def save(self, filename_stem: str):
        total_time = round(time.time() - self._start_time, 2)
        trace_data = {
            "query": self.query,
            "total_duration_s": total_time,
            "timestamp": datetime.now().isoformat(),
            "events": self.events,
            "verbose_log": "\n".join(self._verbose_buf),
        }
        json_path = self.save_dir / f"{filename_stem}_trace.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(trace_data, f, ensure_ascii=False, indent=2)
        return str(json_path)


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
    Запускает полный МАС-анализ: поиск → генерация → верификация → синтез.
    trace_stem — если задан, сохраняет трейс в {trace_dir}/{trace_stem}_trace.json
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
                return crew.kickoff(inputs={"query": q})
        return crew.kickoff(inputs={"query": q})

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
        tracer.save(trace_stem)

    logger.info(
        f"Анализ завершён за {duration:.1f}с. "
        f"Подтверждено: {confirmed_count}. Итераций ОС: {feedback_iterations}"
    )
    return report

def create_collection():
    """Создаёт коллекцию в Qdrant если её нет."""
    existing = [c.name for c in qdrant_client.get_collections().collections]
    if COLLECTION_NAME in existing:
        print(f"Коллекция {COLLECTION_NAME} уже существует")
        return
    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        sparse_vectors_config={
            "text": SparseVectorParams(index=SparseIndexParams(on_disk=False))
        },
        hnsw_config={"m": 16, "ef_construct": 200}
    )
    print(f"Коллекция {COLLECTION_NAME} создана")


def chunk_text(text: str) -> List[str]:
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i:i + CHUNK_SIZE]))
        i += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def ingest_documents(data_dir: str = "./data/raw/"):
    """Загружает PDF-файлы из папки в Qdrant."""
    try:
        import fitz
    except ImportError:
        print("Установите PyMuPDF: pip install PyMuPDF")
        return

    create_collection()
    pdf_files = list(Path(data_dir).glob("*.pdf"))
    print(f"Найдено {len(pdf_files)} PDF файлов")

    points = []
    for pdf_path in pdf_files:
        print(f"Обрабатываю: {pdf_path.name}")
        doc = fitz.open(str(pdf_path))
        text = "".join(page.get_text() for page in doc)
        chunks = chunk_text(text)

        for i, chunk in enumerate(chunks):
            if len(chunk.strip()) < 50:
                continue
            embedding = _get_embedding(chunk)
            sparse = _sparse_vector(chunk)
            points.append(PointStruct(
                id=str(uuid.uuid4()),
                vector={"": embedding, "text": SparseVector(**sparse)},
                payload={
                    "chunk_id": f"{pdf_path.stem}_c{i}",
                    "content": chunk,
                    "source": pdf_path.name,
                    "page": i,
                    "char_count": len(chunk)
                }
            ))
            if len(points) >= 100:
                qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)
                print(f"  Загружено {len(points)} фрагментов")
                points = []

    if points:
        qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)
    total = qdrant_client.count(COLLECTION_NAME).count
    print(f"\nГотово! Всего в коллекции: {total} фрагментов")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="МАС генерации и верификации гипотез")
    subparsers = parser.add_subparsers(dest="command")

    # Основная команда: запрос
    run_parser = subparsers.add_parser("run", help="Запустить анализ")
    run_parser.add_argument("query", type=str, help="Аналитический запрос")
    run_parser.add_argument("--output", type=str, default=None, help="Путь для сохранения JSON")
    run_parser.add_argument("--trace", type=str, default=None, help="Сохранить трейс (имя файла без расширения)")

    # Команда загрузки документов
    ingest_parser = subparsers.add_parser("ingest", help="Загрузить документы в Qdrant")
    ingest_parser.add_argument("--dir", type=str, default="./data/raw/", help="Папка с PDF-файлами")

    # Обратная совместимость: если передан просто запрос без subcommand
    args, unknown = parser.parse_known_args()

    if args.command == "ingest":
        ingest_documents(args.dir)
    elif args.command == "run":
        print(f"\n{'='*60}")
        print(f"Запрос: {args.query}")
        print(f"{'='*60}\n")
        report = run_analysis(args.query, trace_stem=args.trace)
        print("\n" + "="*60)
        print("ФИНАЛЬНЫЙ ОТЧЁТ")
        print("="*60)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            print(f"\nОтчёт сохранён в {args.output}")
    else:
        # Если вызван как: python mas_all_in_one.py "запрос"
        if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
            query = sys.argv[1]
            output = sys.argv[2] if len(sys.argv) > 2 else None
            print(f"\n{'='*60}")
            print(f"Запрос: {query}")
            print(f"{'='*60}\n")
            report = run_analysis(query)
            print("\n" + "="*60)
            print("ФИНАЛЬНЫЙ ОТЧЁТ")
            print("="*60)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            if output:
                with open(output, "w", encoding="utf-8") as f:
                    json.dump(report, f, ensure_ascii=False, indent=2)
        else:
            parser.print_help()
