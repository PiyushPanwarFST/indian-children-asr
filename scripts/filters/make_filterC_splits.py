"""Filter C: keep clips with is_correct == True AND num_mistakes != 200.

Metadata-only rule, identical for train and dev. Test is not filtered; test
views are computed at evaluation time. Refuses to overwrite.
Run this on each machine: audio paths differ between local and HPC split files.
"""
import csv
import os
from pathlib import Path

SPLITS = Path(__file__).resolve().parents[2] / "ASER-Dataset" / "splits"

for split in ["train", "dev"]:
    with open(str(SPLITS / f"asr_{split}.csv"), encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    assert {r["is_correct"].strip() for r in rows} <= {"True", "False"}
    kept = [r for r in rows if r["is_correct"].strip() == "True" and int(r["num_mistakes"].strip()) != 200]
    dst = SPLITS / f"asr_{split}_filterC.csv"
    with open(str(dst), "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(kept)
    missing = sum(not os.path.exists(r["audio_path"]) for r in kept)
    print(f"{split}: {len(rows)} -> {len(kept)} -> {dst.name} | missing audio: {missing}")
