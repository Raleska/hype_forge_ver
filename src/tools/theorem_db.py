"""
Theorem Database — SQLite-хранилище формализованных утверждений.

Хранит все формальные следствия гипотез, их статус верификации, Z3-результаты
и связи между теоремами. Позволяет:
- переиспользовать уже доказанные утверждения
- анализировать статистику по типам/статусам
- визуализировать граф противоречий
"""
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS theorems (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    hypothesis_id TEXT NOT NULL,
    query_id TEXT NOT NULL,

    statement_natural TEXT NOT NULL,
    statement_formal TEXT,
    z3_code TEXT,
    consequence_type TEXT NOT NULL,

    variables_json TEXT,
    falsifiable_by TEXT,

    status TEXT DEFAULT 'pending',
    verification_method TEXT,
    z3_result TEXT,
    z3_time_ms INTEGER,
    z3_counterexample TEXT,

    evidence_json TEXT,
    supporting_chunks TEXT,
    refuting_chunks TEXT,
    confidence_contribution REAL,

    domain TEXT,
    source_corpus TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    verified_at TIMESTAMP,
    iterations_used INTEGER DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_theorems_status ON theorems(status);
CREATE INDEX IF NOT EXISTS idx_theorems_type ON theorems(consequence_type);
CREATE INDEX IF NOT EXISTS idx_theorems_hypothesis ON theorems(hypothesis_id);
CREATE INDEX IF NOT EXISTS idx_theorems_query ON theorems(query_id);
CREATE INDEX IF NOT EXISTS idx_theorems_formal ON theorems(statement_formal);

CREATE TABLE IF NOT EXISTS theorem_relations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    theorem_a_id INTEGER REFERENCES theorems(id),
    theorem_b_id INTEGER REFERENCES theorems(id),
    relation_type TEXT NOT NULL,
    z3_verified INTEGER DEFAULT 0,
    unsat_core TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS verification_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query_id TEXT NOT NULL,
    query_text TEXT NOT NULL,
    total_hypotheses INTEGER,
    confirmed_count INTEGER,
    uncertain_count INTEGER,
    rejected_count INTEGER,
    z3_proofs INTEGER,
    z3_refutations INTEGER,
    consistency_score REAL,
    total_time_ms INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


class TheoremDB:
    def __init__(self, db_path: str = "data/theorems.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _conn(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self):
        with self._conn() as conn:
            conn.executescript(SCHEMA_SQL)

    def save_theorem(self, theorem: Dict) -> int:
        """Сохранить теорему (статус по умолчанию pending). Возвращает id."""
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO theorems (
                    hypothesis_id, query_id, statement_natural, statement_formal,
                    z3_code, consequence_type, variables_json, falsifiable_by,
                    status, domain, source_corpus
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    theorem.get('hypothesis_id', ''),
                    theorem.get('query_id', ''),
                    theorem.get('statement_natural', ''),
                    theorem.get('statement_formal'),
                    theorem.get('z3_code'),
                    theorem.get('consequence_type', 'unknown'),
                    json.dumps(theorem.get('variables', {}), ensure_ascii=False),
                    theorem.get('falsifiable_by'),
                    theorem.get('status', 'pending'),
                    theorem.get('domain'),
                    theorem.get('source_corpus'),
                )
            )
            return cur.lastrowid

    def update_verification(self, theorem_id: int, result: Dict):
        """Обновить статус и Z3-результат после верификации."""
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE theorems SET
                    status = ?,
                    verification_method = ?,
                    z3_result = ?,
                    z3_time_ms = ?,
                    z3_counterexample = ?,
                    evidence_json = ?,
                    supporting_chunks = ?,
                    refuting_chunks = ?,
                    confidence_contribution = ?,
                    iterations_used = ?,
                    verified_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (
                    result.get('status', 'pending'),
                    result.get('method'),
                    result.get('z3_result'),
                    result.get('time_ms'),
                    json.dumps(result.get('counterexample')) if result.get('counterexample') else None,
                    json.dumps(result.get('evidence', {}), ensure_ascii=False),
                    json.dumps(result.get('supporting_chunks', [])),
                    json.dumps(result.get('refuting_chunks', [])),
                    result.get('confidence_contribution'),
                    result.get('iterations_used', 0),
                    theorem_id,
                )
            )

    def find_similar(self, statement_formal: str) -> Optional[Dict]:
        """
        Найти уже проверенную теорему с такой же formal-формулой.
        Если PROVEN — можно переиспользовать результат.
        """
        if not statement_formal:
            return None
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT * FROM theorems
                WHERE statement_formal = ?
                  AND status IN ('proven', 'refuted')
                ORDER BY verified_at DESC LIMIT 1
                """,
                (statement_formal,)
            ).fetchone()
            return dict(row) if row else None

    def add_relation(
        self,
        theorem_a_id: int,
        theorem_b_id: int,
        relation_type: str,
        z3_verified: bool = False,
        unsat_core: Optional[List[str]] = None,
    ) -> int:
        """relation_type: consistent | contradictory | implies | independent"""
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO theorem_relations
                (theorem_a_id, theorem_b_id, relation_type, z3_verified, unsat_core)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    theorem_a_id, theorem_b_id, relation_type,
                    1 if z3_verified else 0,
                    json.dumps(unsat_core) if unsat_core else None,
                )
            )
            return cur.lastrowid

    def save_run(self, run: Dict) -> int:
        """Сохранить итоги одного прогона МАС."""
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO verification_runs (
                    query_id, query_text, total_hypotheses,
                    confirmed_count, uncertain_count, rejected_count,
                    z3_proofs, z3_refutations, consistency_score, total_time_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.get('query_id', ''),
                    run.get('query_text', ''),
                    run.get('total_hypotheses', 0),
                    run.get('confirmed_count', 0),
                    run.get('uncertain_count', 0),
                    run.get('rejected_count', 0),
                    run.get('z3_proofs', 0),
                    run.get('z3_refutations', 0),
                    run.get('consistency_score'),
                    run.get('total_time_ms'),
                )
            )
            return cur.lastrowid

    def get_statistics(self) -> Dict:
        """Сводная статистика: счётчики по типам, статусам, методам."""
        with self._conn() as conn:
            total = conn.execute('SELECT COUNT(*) FROM theorems').fetchone()[0]
            by_type = {r['consequence_type']: r['cnt']
                       for r in conn.execute(
                           'SELECT consequence_type, COUNT(*) AS cnt FROM theorems GROUP BY consequence_type')}
            by_status = {r['status']: r['cnt']
                         for r in conn.execute(
                             'SELECT status, COUNT(*) AS cnt FROM theorems GROUP BY status')}
            by_method = {r['verification_method'] or 'pending': r['cnt']
                         for r in conn.execute(
                             'SELECT verification_method, COUNT(*) AS cnt FROM theorems GROUP BY verification_method')}
            avg_z3_time = conn.execute(
                'SELECT AVG(z3_time_ms) FROM theorems WHERE z3_time_ms IS NOT NULL').fetchone()[0] or 0

            runs_total = conn.execute('SELECT COUNT(*) FROM verification_runs').fetchone()[0]

        return {
            'total_theorems': total,
            'by_consequence_type': by_type,
            'by_status': by_status,
            'by_verification_method': by_method,
            'avg_z3_time_ms': round(avg_z3_time, 2),
            'total_runs': runs_total,
        }

    def list_theorems(
        self,
        hypothesis_id: Optional[str] = None,
        query_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict]:
        """Перечислить теоремы с фильтрами."""
        sql = 'SELECT * FROM theorems WHERE 1=1'
        params = []
        if hypothesis_id:
            sql += ' AND hypothesis_id = ?'
            params.append(hypothesis_id)
        if query_id:
            sql += ' AND query_id = ?'
            params.append(query_id)
        if status:
            sql += ' AND status = ?'
            params.append(status)
        sql += ' ORDER BY id DESC LIMIT ?'
        params.append(limit)
        with self._conn() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_contradiction_graph(self) -> List[Dict]:
        """Граф противоречий: пары теорем со статусом contradictory."""
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT r.*,
                       a.statement_natural AS stmt_a,
                       b.statement_natural AS stmt_b
                FROM theorem_relations r
                JOIN theorems a ON a.id = r.theorem_a_id
                JOIN theorems b ON b.id = r.theorem_b_id
                WHERE r.relation_type = 'contradictory'
                """
            ).fetchall()
            return [dict(r) for r in rows]


if __name__ == '__main__':
    db = TheoremDB('data/theorems_test.db')

    tid = db.save_theorem({
        'hypothesis_id': 'h1',
        'query_id': 'q_test_001',
        'statement_natural': 'Доля контраргументов > 50%',
        'statement_formal': 'ratio > 0.5',
        'z3_code': "Real('ratio'); assert ratio > 0.5",
        'consequence_type': 'quantitative',
        'variables': {'ratio': 'доля верификаций с >=1 refuting_chunk'},
        'falsifiable_by': 'ratio < 0.20',
    })
    print(f'Saved theorem id={tid}')

    db.update_verification(tid, {
        'status': 'proven',
        'method': 'Z3_SMT',
        'z3_result': 'UNSAT',
        'time_ms': 2,
        'evidence': {'ratio': 0.73},
        'supporting_chunks': ['chunk_42'],
        'refuting_chunks': [],
        'confidence_contribution': 1.0,
    })

    similar = db.find_similar('ratio > 0.5')
    print(f'Found similar theorem: id={similar["id"]}, status={similar["status"]}')

    print(f'Stats: {db.get_statistics()}')
