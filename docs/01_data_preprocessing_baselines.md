# Part 1: Data, Preprocessing, Filters and Baselines

> New here? Read [the project idea](00_project_idea.md) first.

**In one line:** we take 81,423 raw recordings of children reading, clean them, keep 17,235 clips for speech recognition (ASR), and measure how well Whisper-Small does before and after training on them.

```
Raw ZIP files → 1. Extract → 2. Clean → 3. Split by child → 4. Filter (A / B / C) → Baselines → WER
```

---

## 1. The data

| | |
|---|---|
| Dataset | ASER, by Pratham (ICASSP 2020 paper, CC BY-NC-SA 4.0) |
| What it is | Children in India reading a text aloud, for a reading test |
| Languages | Hindi, Marathi, English |
| Raw size | 81,423 clips, 123.72 hours, 5,260 children |
| What we use | Only connected speech: sentence, paragraph and story. Not single letters, words or numbers |

**The most important point:** the transcript is the text the child was **asked to read**. It is not always what the child really said. This is why we need the filters in section 3.

The audio and split files are not in this repo because they are too large.

---

## 2. Preprocessing

Folder: `scripts/preprocessing/`. Run the files in this order.

| File | What it does | Output (in `ASER-Dataset/`) |
|---|---|---|
| `01_extract_and_manifest.py` | Unpacks the ZIP files and makes one table with one row per clip | `raw_manifest.csv` |
| `02_clean_audio.py` | Cleans the audio and the text | `processed_manifest.csv`, `audio_processed/` |
| `03_create_splits.py` | Divides the children into train, dev and test | `splits/*.csv` |

> `02_clean_audio.py` deletes its old output when it starts. Don't run it just to look at it.

### What cleaning does

| Step | Why |
|---|---|
| Remove clips with zero length or a bad label | They can't be used |
| Find speech with Silero VAD, then cut silence at the start and end | Only silence is lost. Pauses in the middle stay |
| Make the volume similar | Clips were recorded at different loudness |
| Remove clips under 0.5 s | Too short to hold real speech |
| Cut clips over 30 s, or with a pause over 5 s, into parts using MMS_FA alignment | Whisper takes at most 30 s at a time |
| Remove punctuation from the transcript | Children don't speak punctuation |

### How many clips are left

| After this step | Clips |
|---|---|
| Raw | 81,423 |
| Remove zero length (84) and bad labels (175) | 81,164 |
| Remove clips with no speech (8,991) | 72,173 |
| Remove clips under 0.5 s (15,210) | 56,963 |
| Cut long clips into parts | **60,953** (73.95 hours) |
| Keep only sentence, paragraph and story | **17,235** |

### Train, dev and test

We split **by child**, 80/10/10 inside each region, with seed 42. No child is in two splits, so the model is always tested on new voices.

| Split | Clips | Hours | Children | Hindi | Marathi | English |
|---|---|---|---|---|---|---|
| Train | 13,765 | 46.42 | 3,370 | 6,304 | 2,865 | 4,596 |
| Dev | 1,775 | 6.01 | 424 | 780 | 391 | 604 |
| Test | 1,695 | 5.79 | 439 | 782 | 366 | 547 |

**Train** teaches the model, **dev** chooses the best epoch, and **test** gives the final score.

---

## 3. Filters A, B and C

**Why:** if a child skips or misreads the text, the transcript is wrong for that audio. Each clip has two labels from the dataset that help us find these clips:
- `is_correct`: did the child pass the reading?
- `num_mistakes`: how many mistakes were marked?

Folder: `scripts/filters/`

| Filter | Rule | File | Output name | Train | Dev | Test |
|---|---|---|---|---|---|---|
| None | Keep all | – | `asr_train.csv` | 13,765 | 1,775 | 1,695 |
| A | `num_mistakes` is not 200 | `make_filterA_splits.py` | `asr_train_clean.csv` | 10,775 | 1,394 | 1,320 |
| B | `is_correct` is True | `make_filterB_splits.py` | `asr_train_passed.csv` | 10,951 | 1,440 | 1,336 |
| **C (we use this)** | **Both A and B** | `make_filterC_splits.py` | `asr_train_filterC.csv` | **10,230** | **1,323** | **1,262** |

- **Why C:** it is the strictest. A clip stays only if both labels say the reading was fine. We still keep 74% of the training clips.
- **What is 200?** The dataset does not explain it. A child can't make 200 mistakes in a short text, so we read it as a special mark for a bad reading. This is our interpretation.
- **The filters use only the labels**, never a model's output. So they don't favour any model.
- **The test file is never changed.** Every model runs on all 1,695 clips, and then we calculate the score on the clips that pass each filter.

---

## 4. Baselines

A baseline is the simple model we compare our own model with. Ours is **Whisper-Small** (241.7M parameters).

| Baseline | Meaning |
|---|---|
| Normal Whisper | Used as it is, with no training on ASER |
| Whisper, all data | Fine-tuned on all 13,765 clips |
| Whisper, filter A | Fine-tuned on 10,775 clips |
| Whisper, filter C | Fine-tuned on 10,230 clips |

We did not train a baseline on filter B alone.

| File | What it does |
|---|---|
| `experiments/baselines/evaluate_baselines.py` | Tests normal Whisper, and the two teacher models, without training |
| `experiments/baselines/baseline_finetune.py` | Fine-tunes Whisper. `--train_csv` and `--dev_csv` choose the filter |
| `experiments/baselines/baseline_evaluate_test.py` | Tests a fine-tuned Whisper on the test set |
| `scripts/utils/wer.py` | Cleans the text and counts the errors. Every model uses this |
| `hpc/baselines/run_baseline_whisper_full.pbs` | Trains on all data |
| `hpc/baselines/run_baseline_whisper_clean.pbs` | Trains on filter A |
| `hpc/baselines/run_baseline_whisper_filterC.pbs` | Trains on filter C, then tests |

**Training settings:** the whole model is trained, up to 25 epochs, learning rate 1e-5, stop after 7 epochs with no improvement on dev.

---

## 5. Results

**WER** (word error rate) = (wrong + missing + extra words) ÷ words in the correct text. **Lower is better.** It can go above 100% when the model writes many extra words.

| Model | All 1,695 | A 1,320 | B 1,336 | **C 1,262** |
|---|---|---|---|---|
| Normal Whisper | 106.34 | 95.34 | 98.73 | 94.48 |
| Whisper, all data | **14.30** | 7.58 | 8.59 | 7.38 |
| Whisper, filter A | 17.89 | 7.91 | 9.88 | 7.60 |
| **Whisper, filter C** | 18.50 | **7.03** | 9.08 | **6.61** |

*WER in %, greedy decoding, no language model.*

**What this shows**
1. Normal Whisper can't handle these children. Fine-tuning helps a lot (94.48 → 6.61).
2. Training on filter C gives the best score on clean clips, so **6.61% is our main baseline**.
3. On all clips, the filter C model looks worse (18.50 against 14.30). A likely reason is that the full test also has wrong transcripts, and a model trained on them learns to write the expected text even when the child didn't say it.

---

## 6. Limits to be honest about

- **Seen texts:** about 91% of test clips use a text that is also in train. The voices are new, but the sentences often are not.
- **No SpecAugment in these baselines** (it hides parts of the audio in training). Parts of our own model use it.
- **One seed:** each model was trained once.
- **Old number:** `results/baselines/whisper_small/results_summary.txt` says 126.83% for normal Whisper. That is outdated. The saved predictions give 106.34%.

---

## 7. Explain it in 30 seconds

> "We used Pratham's ASER recordings of children reading in Hindi, Marathi and English. We removed silence and unusable clips, cut long ones, and split the data by child so that test voices are always new. The transcript is what the child was asked to read, so we removed clips marked as bad readings. That is filter C. Normal Whisper gets 94% error on the clean test clips, and after fine-tuning it gets 6.61%. That is the baseline our model has to beat."
