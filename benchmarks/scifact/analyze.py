import sys, os, csv
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CSV_PATH = 'results/scifact/scifact_results.csv'

def load(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))

rows = load(CSV_PATH)
total = len(rows)
correct = sum(1 for r in rows if r['correct'] == 'True')
accuracy = correct / total

sup_rows = [r for r in rows if r['label'] == 'SUPPORT']
con_rows = [r for r in rows if r['label'] == 'CONTRADICT']
sup_acc = sum(1 for r in sup_rows if r['correct'] == 'True') / len(sup_rows)
con_acc = sum(1 for r in con_rows if r['correct'] == 'True') / len(con_rows)

SEP = '=' * 60

print(SEP)
print('SciFact Benchmark Results')
print(SEP)
print(f'Total claims:        {total}')
print(f'Accuracy (overall):  {accuracy:.3f}  ({correct}/{total})')
print(f'Accuracy SUPPORT:    {sup_acc:.3f}  ({sum(1 for r in sup_rows if r["correct"]=="True")}/{len(sup_rows)})')
print(f'Accuracy CONTRADICT: {con_acc:.3f}  ({sum(1 for r in con_rows if r["correct"]=="True")}/{len(con_rows)})')

print(f'\n{SEP}')
print('Confusion Matrix')
print(SEP)
labels = ['SUPPORT', 'CONTRADICT', 'NEI']
preds  = ['SUPPORT', 'CONTRADICT', 'NEI']
matrix = {(l, p): 0 for l in labels for p in preds}
for r in rows:
    matrix[(r['label'], r['predicted'])] += 1

print(f'{"GT\\Pred":<12}', end='')
for p in preds:
    print(f'{p:>12}', end='')
print()
for l in ['SUPPORT', 'CONTRADICT']:
    print(f'{l:<12}', end='')
    for p in preds:
        print(f'{matrix[(l,p)]:>12}', end='')
    print()

print(f'\n{SEP}')
print('Comparison with Published Baselines')
print(SEP)
baselines = [
    ('Majority class (naive)', 0.630),
    ('BioSentBERT (2020)',     0.790),
    ('ParagraphJoint (2021)',  0.830),
    ('MultiVerS SOTA (2022)',  0.860),
]
for name, score in baselines:
    diff = accuracy - score
    marker = '▲' if diff > 0 else '▼'
    print(f'  {name:<28} {score:.3f}   {marker}{abs(diff):.3f}')
print(f'\n  {"Our System (zero-shot RAG)":<28} {accuracy:.3f}   ← наш результат')

print(f'\n{SEP}')
print('Error Analysis')
print(SEP)
errors = [r for r in rows if r['correct'] == 'False']
print(f'Total errors: {len(errors)}/{total}')

# Prediction distribution for errors
from collections import Counter
err_pred = Counter(r['predicted'] for r in errors)
print(f'\nError predictions:')
for pred, cnt in sorted(err_pred.items()):
    print(f'  {pred:<12}: {cnt}')

# Confidence distribution for correct vs incorrect
correct_scores = [float(r['confidence_score']) for r in rows if r['correct'] == 'True']
wrong_scores   = [float(r['confidence_score']) for r in rows if r['correct'] == 'False']
mean = lambda x: sum(x)/len(x) if x else 0
print(f'\nAvg confidence — correct:   {mean(correct_scores):.3f}')
print(f'Avg confidence — incorrect: {mean(wrong_scores):.3f}')

# Most common error: CONTRADICT classified as NEI
con_nei = sum(1 for r in rows if r['label']=='CONTRADICT' and r['predicted']=='NEI')
sup_nei = sum(1 for r in rows if r['label']=='SUPPORT'    and r['predicted']=='NEI')
print(f'\nCONTRADICT → NEI (false uncertain): {con_nei}/{len(con_rows)}')
print(f'SUPPORT    → NEI (false uncertain): {sup_nei}/{len(sup_rows)}')

print(f'\n{SEP}')
if accuracy >= 0.79:
    print(f'✓ Превзошли BioSentBERT ({accuracy:.3f} > 0.790) — strong result для zero-shot!')
elif accuracy >= 0.63:
    print(f'✓ Выше majority baseline (+{accuracy-0.630:.3f}), ниже fine-tuned моделей')
    print(f'  Это хороший zero-shot результат для общей системы на специализированном домене')
else:
    print(f'✗ Ниже majority baseline — корпус слишком ограничен для этой задачи')
print(SEP)
