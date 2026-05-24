"""
FastAPI backend для HypoForge v3.

Эндпоинты:
  POST /api/query         — запустить анализ (фоновая задача)
  GET  /api/results/{id}  — получить результаты по query_id
  GET  /api/theorems      — список теорем
  GET  /api/theorems/{id} — детали теоремы
  GET  /api/stats         — статистика теорем
  WS   /ws/events         — WebSocket для real-time событий
"""
import asyncio
import json
import sys
import threading
import uuid
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.tools.event_bus import bus
from src.tools.theorem_db import TheoremDB

app = FastAPI(title="HypoForge v3 API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = "data/theorems.db"
RESULTS = {}  # query_id -> report


class QueryRequest(BaseModel):
    query: str
    trace_stem: Optional[str] = None


@app.on_event("startup")
async def on_startup():
    bus.set_loop(asyncio.get_event_loop())


@app.post("/api/query")
async def run_query(req: QueryRequest, background: BackgroundTasks):
    """Запускает анализ в фоне. Возвращает query_id; результат — через WS или GET /api/results."""
    query_id = f"q_{uuid.uuid4().hex[:8]}"

    def _run():
        from src.pipeline.crew_v3 import run_analysis_v3
        try:
            report = run_analysis_v3(
                query=req.query,
                trace_stem=req.trace_stem or query_id,
                trace_dir="./results",
                db_path=DB_PATH,
            )
            RESULTS[query_id] = report
        except Exception as e:
            RESULTS[query_id] = {"error": str(e)}

    threading.Thread(target=_run, daemon=True).start()
    return {"query_id": query_id, "status": "started"}


@app.get("/api/results/{query_id}")
async def get_results(query_id: str):
    if query_id not in RESULTS:
        raise HTTPException(status_code=404, detail="Result not ready or unknown query_id")
    return RESULTS[query_id]


@app.get("/api/theorems")
async def list_theorems(
    hypothesis_id: Optional[str] = None,
    query_id: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 100,
):
    db = TheoremDB(DB_PATH)
    return {"theorems": db.list_theorems(hypothesis_id, query_id, status, limit)}


@app.get("/api/theorems/{theorem_id}")
async def get_theorem(theorem_id: int):
    db = TheoremDB(DB_PATH)
    items = db.list_theorems(limit=1)
    for t in db.list_theorems(limit=10000):
        if t['id'] == theorem_id:
            return t
    raise HTTPException(status_code=404, detail="Theorem not found")


@app.get("/api/stats")
async def get_stats():
    db = TheoremDB(DB_PATH)
    return db.get_statistics()


@app.get("/api/contradictions")
async def get_contradictions():
    db = TheoremDB(DB_PATH)
    return {"contradictions": db.get_contradiction_graph()}


@app.get("/api/events/history")
async def event_history(limit: int = 200):
    return {"events": bus.history(limit=limit)}


@app.get("/api/benchmark_results")
async def benchmark_results():
    """Сводка всех результатов экспериментов для UI (Results tab)."""
    import csv as _csv
    out = {
        "scifact_nli": None,
        "scifact_nli_v5b": None,
        "beir_retrieval": [],
        "z3": None,
        "novelty": None,
        "bayesian": None,
        "internal_30": None,
    }

    # SciFact v4 full dev
    p = Path("results/scifact/scifact_v4_full_dev_summary.json")
    if p.exists():
        out["scifact_nli"] = json.loads(p.read_text(encoding='utf-8'))

    # SciFact v5b
    p = Path("results/scifact/scifact_v5_dev_summary.json")
    if p.exists():
        out["scifact_nli_v5b"] = json.loads(p.read_text(encoding='utf-8'))

    # BEIR retrieval
    p = Path("results/beir/retrieval_results.csv")
    if p.exists():
        with open(p, encoding='utf-8') as f:
            for r in _csv.DictReader(f):
                for k in list(r.keys()):
                    try:
                        if k != 'dataset':
                            r[k] = float(r[k])
                    except (ValueError, TypeError):
                        pass
                out["beir_retrieval"].append(r)

    # Z3 analysis
    p = Path("results/v3/z3_analysis.json")
    if p.exists():
        out["z3"] = json.loads(p.read_text(encoding='utf-8'))

    # Novelty analysis
    p = Path("results/v3/novelty_analysis.json")
    if p.exists():
        out["novelty"] = json.loads(p.read_text(encoding='utf-8')).get('summary', {})

    # Bayesian analysis
    p = Path("results/v3/bayesian_analysis.json")
    if p.exists():
        out["bayesian"] = json.loads(p.read_text(encoding='utf-8'))

    # Internal 30 queries
    summary = {
        "n_queries_completed": 0,
        "by_level": {},
    }
    for level in ['simple', 'medium', 'complex']:
        files = list(Path("results/v3").glob(f"{level}_*.json"))
        files = [f for f in files if 'trace' not in f.name and 'analysis' not in f.name]
        if not files:
            continue
        confirmed = uncertain = rejected = 0
        z3p = z3r = 0
        durs = []
        for f in files:
            try:
                d = json.loads(f.read_text(encoding='utf-8'))
            except Exception:
                continue
            confirmed += len(d.get("confirmed_hypotheses") or [])
            uncertain += len(d.get("uncertain_hypotheses") or [])
            rejected  += len(d.get("rejected_hypotheses") or [])
            z3 = d.get("z3_verification") or {}
            z3p += z3.get("z3_proofs", 0)
            z3r += z3.get("z3_refutations", 0)
            meta = d.get("execution_metadata") or {}
            if meta.get("duration_seconds"):
                durs.append(meta["duration_seconds"])
        summary["by_level"][level] = {
            "n_queries": len(files),
            "confirmed": confirmed,
            "uncertain": uncertain,
            "rejected": rejected,
            "z3_proofs": z3p,
            "z3_refutations": z3r,
            "avg_duration_s": round(sum(durs)/len(durs), 1) if durs else 0,
        }
        summary["n_queries_completed"] += len(files)
    out["internal_30"] = summary

    return out


@app.websocket("/ws/events")
async def ws_events(websocket: WebSocket):
    await websocket.accept()
    queue = bus.subscribe()
    try:
        while True:
            event = await queue.get()
            await websocket.send_text(json.dumps(event, ensure_ascii=False, default=str))
    except WebSocketDisconnect:
        pass
    finally:
        bus.unsubscribe(queue)


@app.get("/")
async def root():
    return {
        "name": "HypoForge v3 API",
        "endpoints": [
            "POST /api/query",
            "GET /api/results/{id}",
            "GET /api/theorems",
            "GET /api/stats",
            "WS /ws/events",
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
