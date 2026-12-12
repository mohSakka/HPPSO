import csv
from pathlib import Path

directory = Path(__file__).resolve().parent
with (directory / 'exp02_paired.csv').open(newline='', encoding='utf-8') as source:
    rows = [r for r in csv.DictReader(source)
            if r['comparison_group'] in ('inertia_Acc2', 'inertia_Acc4')
            and r['algorithm'] != r['reference']]
assert len(rows) == 80
rows.sort(key=lambda r: float(r['p_raw']))
adjusted = 0.0
for i, row in enumerate(rows):
    adjusted = max(adjusted, min(1.0, (len(rows) - i) * float(row['p_raw'])))
    row['p_holm_global80'] = f'{adjusted:.17g}'
    row['decision_global80'] = ('unresolved' if adjusted > 0.05 else
                                 'alternative_better' if float(row['hl_diff']) < 0 else
                                 'reference_better')
with (directory / 'inertia_global80_results.csv').open('w', newline='', encoding='utf-8') as target:
    writer = csv.DictWriter(target, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
