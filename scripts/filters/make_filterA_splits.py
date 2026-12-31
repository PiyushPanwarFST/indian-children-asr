"""Create clean train/dev splits: drop clips whose num_mistakes == 200.

Rule is metadata-only and applied identically to train and dev. Test is NOT
filtered; clean test views are computed at evaluation time.
Writes asr_train_clean.csv / asr_dev_clean.csv next to the originals
(originals are never modified).
"""
import csv
from pathlib import Path

SPLITS = Path(__file__).resolve().parents[2] / "ASER-Dataset" / "splits"

for split in ["train", "dev"]:
    src = SPLITS / f"asr_{split}.csv"
    dst = SPLITS / f"asr_{split}_clean.csv"
    with open(src, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    kept = [r for r in rows if int(r["num_mistakes"].strip()) != 200]
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(kept)
    hours = sum(float(r["duration_sec"]) for r in kept) / 3600
    print(f"{split}: {len(rows)} -> {len(kept)} clips ({len(rows)-len(kept)} removed), {hours:.1f} h -> {dst.name}")
