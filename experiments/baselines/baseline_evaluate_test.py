"""
Evaluate a fine-tuned Whisper Small checkpoint on the TEST set (greedy decoding).
Uses model.generate() for autoregressive decoding — same as during training eval.

Usage:
  python experiments/baselines/baseline_evaluate_test.py
  python experiments/baselines/baseline_evaluate_test.py \
      --checkpoint checkpoints/baselines/whisper-small-encoder-only/best_wer.pt \
      --out_name baseline_encoder_only_test.csv
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ASER_ROOT = PROJECT_ROOT / "ASER-Dataset"
TEST_CSV = ASER_ROOT / "splits" / "asr_test.csv"

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="checkpoints/baselines/whisper-small/best_wer.pt")
parser.add_argument("--out_name", default="baseline_v2_test.csv")
args = parser.parse_args()
CKPT_PATH = PROJECT_ROOT / args.checkpoint

SAMPLE_RATE = 16000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LANG_MAP = {"Hindi": "hi", "Marathi": "mr", "English": "en"}
WHISPER_LANG_MAP = {"Hindi": "hindi", "Marathi": "marathi", "English": "english"}

sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.wer import normalize_text, compute_corpus_wer

print(f"Device: {DEVICE}")

# Load model + processor
HF_ID = "openai/whisper-small"
processor = WhisperProcessor.from_pretrained(HF_ID)
tokenizer = processor.tokenizer
feat_extractor = processor.feature_extractor

model = WhisperForConditionalGeneration.from_pretrained(HF_ID).to(DEVICE)

# Load fine-tuned weights
print(f"Loading checkpoint: {CKPT_PATH}")
ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])
print(f"  Epoch {ckpt.get('epoch', '?')}, dev WER: {ckpt.get('dev_wer', '?'):.2f}%")
del ckpt
model.eval()

# Load test clips
clips = []
with open(TEST_CSV, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        lang = row.get("language", "")
        lang_code = LANG_MAP.get(lang)
        if lang_code is None:
            continue
        audio_path = row["audio_path"]
        if not os.path.isabs(audio_path):
            audio_path = str(ASER_ROOT / audio_path)
        gt = row.get("transcript", row.get("que_text", row.get("text", "")))
        clips.append({
            "audio_path": audio_path,
            "language": lang,
            "lang_code": lang_code,
            "ground_truth": gt,
            "is_correct": row.get("is_correct", ""),
            "num_mistakes": row.get("num_mistakes", ""),
            "que_id": row.get("que_id", ""),
            "child_id": row.get("child_id", ""),
        })
print(f"Test set: {len(clips)} clips")

# Evaluate
all_refs, all_hyps = [], []
lang_refs = {"hi": [], "mr": [], "en": []}
lang_hyps = {"hi": [], "mr": [], "en": []}
results = []

with torch.no_grad():
    for clip in tqdm(clips, desc="Test eval", bar_format="{l_bar}{bar:30}{r_bar}"):
        try:
            wav, sr = torchaudio.load(clip["audio_path"])
            if sr != SAMPLE_RATE:
                wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
            wav = wav.squeeze().numpy()
            if len(wav) < 8000:
                continue

            mel = feat_extractor(wav, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            input_features = mel.input_features.to(DEVICE)

            whisper_lang = WHISPER_LANG_MAP.get(clip["language"], "english")
            forced_ids = processor.get_decoder_prompt_ids(language=whisper_lang, task="transcribe")
            generated_ids = model.generate(
                input_features,
                forced_decoder_ids=forced_ids,
                max_new_tokens=225,
            )
            predicted = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

            ref = normalize_text(clip["ground_truth"])
            hyp = normalize_text(predicted)

            if ref:
                all_refs.append(ref)
                all_hyps.append(hyp)
                lc = clip["lang_code"]
                if lc in lang_refs:
                    lang_refs[lc].append(ref)
                    lang_hyps[lc].append(hyp)
                results.append({
                    "audio_path": clip["audio_path"], "language": clip["language"],
                    "is_correct": clip["is_correct"], "num_mistakes": clip["num_mistakes"],
                    "que_id": clip["que_id"], "child_id": clip["child_id"],
                    "reference": ref, "hypothesis": hyp, "raw_hypothesis": predicted,
                })

            if DEVICE == "cuda":
                del input_features, generated_ids
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"  ERROR on {clip['audio_path']}: {e}")
            continue

# Results
overall_wer = compute_corpus_wer(all_refs, all_hyps) * 100 if all_refs else 999.0

print(f"\n{'='*60}")
print(f"  {CKPT_PATH} — TEST SET Results")
print(f"{'='*60}")
print(f"  Overall WER: {overall_wer:.2f}% ({len(all_refs)} clips)")

for lc, lname in [("hi", "Hindi"), ("mr", "Marathi"), ("en", "English")]:
    if lang_refs[lc]:
        wer = compute_corpus_wer(lang_refs[lc], lang_hyps[lc]) * 100
        print(f"  {lname}: {wer:.2f}% ({len(lang_refs[lc])} clips)")

print(f"{'='*60}")

# Save CSV
out_path = PROJECT_ROOT / "results" / "baselines" / args.out_name
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["audio_path", "language", "is_correct", "num_mistakes",
                                           "que_id", "child_id", "reference", "hypothesis",
                                           "raw_hypothesis"])
    writer.writeheader()
    writer.writerows(results)
print(f"  Saved: {out_path}")
