"""
Одноразовый скрипт: обновляет импорты во всех .py-файлах после реструктуризации.
Запуск: python refactor_imports.py [--dry-run]
"""
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path(__file__).resolve().parent

REPLACEMENTS = [
    (re.compile(r'^from agents\.', re.MULTILINE),     'from src.agents.'),
    (re.compile(r'^from tools\.', re.MULTILINE),      'from src.tools.'),
    (re.compile(r'^from config import', re.MULTILINE),'from src.config import'),
    (re.compile(r'^from config\b', re.MULTILINE),     'from src.config'),
    (re.compile(r'^import config\b', re.MULTILINE),   'import src.config as config'),

    (re.compile(r'^from tasks_v3 import', re.MULTILINE),  'from src.pipeline.tasks_v3 import'),
    (re.compile(r'^from tasks import', re.MULTILINE),     'from src.pipeline.tasks_v2 import'),
    (re.compile(r'^from crew_v3 import', re.MULTILINE),   'from src.pipeline.crew_v3 import'),
    (re.compile(r'^from crew import', re.MULTILINE),      'from src.pipeline.crew_v2 import'),
    (re.compile(r'^from tracer import', re.MULTILINE),    'from src.pipeline.tracer import'),

    (re.compile(r'^import agents\b', re.MULTILINE),       'import src.agents as agents'),
    (re.compile(r'^import tools\b(?!\.)', re.MULTILINE),  'import src.tools as tools'),
]

SCAN_DIRS = ['src', 'benchmarks', 'scripts', 'tests']
SKIP = {'__pycache__', '.git', 'qdrant_storage', 'frontend', 'data', 'results',
        'node_modules', 'docs'}


def find_py_files():
    for d in SCAN_DIRS:
        p = ROOT / d
        if not p.exists():
            continue
        for f in p.rglob('*.py'):
            if any(part in SKIP for part in f.parts):
                continue
            yield f


def process_file(path: Path, dry_run: bool = False) -> tuple[bool, list[str]]:
    text = path.read_text(encoding='utf-8')
    original = text
    changes = []
    for pat, repl in REPLACEMENTS:
        new_text, n = pat.subn(repl, text)
        if n > 0:
            changes.append(f'  {pat.pattern!r} -> {repl!r} ({n}x)')
            text = new_text
    if text != original:
        if not dry_run:
            path.write_text(text, encoding='utf-8')
        return True, changes
    return False, changes


def main():
    dry_run = '--dry-run' in sys.argv
    print(f'Scanning {SCAN_DIRS} (dry_run={dry_run})')
    total_files = 0
    changed_files = 0
    for f in find_py_files():
        total_files += 1
        changed, ch = process_file(f, dry_run)
        if changed:
            changed_files += 1
            rel = f.relative_to(ROOT)
            print(f'\n[CHANGED] {rel}')
            for c in ch:
                print(c)
    print(f'\nDone: {changed_files}/{total_files} files changed')


if __name__ == '__main__':
    main()
