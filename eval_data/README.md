# Evaluation Dataset (`eval_data/`)

Place your held-out evaluation dataset here (100–200 meal photos recommended):

- `eval_data/images/` — meal photos (`.jpg`, `.jpeg`, `.png`, `.webp`)
- `eval_data/labels.csv` — CSV with header:
  ```csv
  image,dishes,grams
  plate_01.jpg,biryani;raita,250;80
  dosa_01.jpg,dosa;sambar,150;100
  table_empty.jpg,,
  ```

## Column Rules
- `image`: filename relative to `eval_data/images/` (or full relative path).
- `dishes`: semicolon-separated ground-truth dish names (`;` delimiter). Leave empty (or `none` / `non_food`) for non-food negative images.
- `grams`: optional semicolon-separated approximate grams aligned 1:1 with `dishes`. Leave empty if unknown.

## Running & Saving Baseline
```bash
python scripts/evaluate.py --output eval_results/baseline.json
```
Then compare future changes against the baseline:
```bash
python scripts/evaluate.py --compare
```
