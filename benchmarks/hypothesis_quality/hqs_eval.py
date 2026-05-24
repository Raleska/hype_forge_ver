"""
Интерактивная оценка качества гипотез (HQS) двумя экспертами.
Запуск: python hqs_eval.py results/medium_01.json 1
"""
import json
import sys

WEIGHTS = {
    "credibility":   0.35,
    "groundedness":  0.30,
    "novelty":       0.20,
    "traceability":  0.15
}

CRITERIA_LABELS = {
    "credibility":  "Достоверность (обоснована ли гипотеза научными данными)",
    "groundedness": "Обоснованность (опирается ли на фрагменты корпуса)",
    "novelty":      "Новизна (насколько идея нетривиальна)",
    "traceability": "Прослеживаемость (явны ли ссылки на источники)"
}


def compute_hqs(scores: dict) -> float:
    return sum(WEIGHTS[k] * scores[k] for k in WEIGHTS)


def evaluate_report(report_path: str, expert_id: int):
    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)

    results = []
    all_hyps = (
        report.get("confirmed_hypotheses", []) +
        report.get("uncertain_hypotheses", [])
    )

    if not all_hyps:
        print("В отчёте нет confirmed/uncertain гипотез для оценки.")
        return

    for h in all_hyps:
        print(f"\n{'='*60}")
        print(f"ID: {h.get('id', '?')}")
        print(f"Гипотеза: {h.get('statement', '')}")
        print(f"Confidence score: {h.get('confidence_score', 'N/A')}")
        justification = h.get('justification', h.get('verification_notes', 'нет'))
        print(f"Обоснование: {str(justification)[:300]}")
        print()

        scores = {}
        for criterion in WEIGHTS:
            label = CRITERIA_LABELS[criterion]
            while True:
                try:
                    val = float(input(f"  {label} (0.0–1.0): "))
                    if 0.0 <= val <= 1.0:
                        scores[criterion] = val
                        break
                    print("  Введите значение от 0.0 до 1.0")
                except ValueError:
                    print("  Некорректный ввод, попробуйте снова")

        hqs = compute_hqs(scores)
        print(f"  → HQS = {hqs:.3f}")
        results.append({
            "hypothesis_id": h.get("id", "unknown"),
            "statement": h.get("statement", "")[:120],
            "scores": scores,
            "hqs": round(hqs, 3)
        })

    output_path = report_path.replace(".json", f"_expert{expert_id}.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    avg_hqs = sum(r["hqs"] for r in results) / len(results)
    print(f"\n{'='*60}")
    print(f"Средний HQS (эксперт {expert_id}): {avg_hqs:.3f}")
    print(f"Результаты сохранены в {output_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python hqs_eval.py <путь_к_отчёту.json> [номер_эксперта]")
        sys.exit(1)
    path = sys.argv[1]
    expert = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    evaluate_report(path, expert)
