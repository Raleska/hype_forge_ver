"""
benchmarks package — экспериментальные скрипты для оценки HypoForge v3.

Каждый скрипт в подпапке начинается с:

    from benchmarks import setup_path  # noqa: F401

Это добавит корень проекта в sys.path, чтобы работали `from src.X import Y`.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

setup_path = True
