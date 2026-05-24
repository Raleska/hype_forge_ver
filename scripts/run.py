import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
import json
import argparse
from src.pipeline.crew_v2 import run_analysis


def main():
    parser = argparse.ArgumentParser(description="Многоагентная система формирования гипотез")
    parser.add_argument("query", type=str, help="Аналитический запрос")
    parser.add_argument("--output", type=str, default=None, help="Путь для сохранения JSON-отчёта")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"Запрос: {args.query}")
    print(f"{'='*60}\n")

    report = run_analysis(args.query)

    print("\n" + "="*60)
    print("ФИНАЛЬНЫЙ ОТЧЁТ")
    print("="*60)
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\nОтчёт сохранён в {args.output}")


if __name__ == "__main__":
    main()
