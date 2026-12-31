"""Filter B: keep only clips with is_correct == True ("read correctly", ASER paper Table 2).

Metadata-only rule, identical for train and dev. num_mistakes is NOT used.
Test is not filtered; test views are computed at evaluation time.
Writes asr_train_passed.csv / asr_dev_passed.csv; refuses to overwrite.
"""
import csv
from pathlib import Path

SPLITS = Path(__file__).resolve().parents[2] / "ASER-Dataset" / "splits"

for split in ["train", "dev"]:
    with open(SPLITS / f"asr_{split}.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    values = {r["is_correct"].strip() for r in rows}
    assert values <= {"True", "False"}, f"unexpected is_correct values: {values}"
    kept = [r for r in rows if r["is_correct"].strip() == "True"]
    dst = SPLITS / f"asr_{split}_passed.csv"
    with open(dst, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(kept)
    print(f"{split}: {len(rows)} -> {len(kept)} -> {dst.name}")
