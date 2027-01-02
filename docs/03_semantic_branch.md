# Semantic Branch: Learning Indian Languages

**In one line:** a second Whisper-Small encoder first copies IndicConformer, so it learns the sounds and letters of Hindi and Marathi, and then learns to write in all three languages.

Read [02_acoustic_branch.md](02_acoustic_branch.md) first. It explains MSE, CTC, frames and the CTC head, which are the same here.

"Semantic" here means **language knowledge**, not the meaning of a sentence. We kept the name from the CARE paper.

---

## 1. The big picture

| Stage | What it learns | Encoder | Languages | Loss |
|---|---|---|---|---|
| **0. Prepare** | Save the teacher's answers to disk | – | Hindi, Marathi | – |
| **1. Copy** | To give the same answers as IndicConformer | Training | Hindi, Marathi | MSE |
| **2. Add letters** | To turn sound into our 85 characters | **Frozen** | All three | CTC |
| **3. Write** | To write as well as possible | Training | All three | **CTC only** |

---

## 2. The parts

| Part | Model | Size | Used in the final system? |
|---|---|---|---|
| Teacher | IndicConformer (`ai4bharat/indic-conformer-600m-multilingual`) | 600M parameters | No |
| **Student** | Whisper-Small encoder | 12 layers, 88.2M parameters | **Yes** |
| Two copy heads | Linear, 768 → 257, one for Hindi and one for Marathi | 0.2M each | No |
| CTC head | Linear, 768 → 85 | 0.07M | No, fusion starts from the acoustic head |

This student starts from the normal Whisper-Small, **not** from the acoustic student. The two students are fully separate.

---

## 3. Stage 0: save the teacher's answers

For every frame, IndicConformer gives a score to each of its 5,633 outputs. Only 257 of them belong to one language: 256 word pieces and one blank. We keep those 257 scores and save them.

- **Why save them?** The teacher is large and never changes. Running it once is much faster than running it in every epoch.
- **Data:** 9,169 training clips (6,304 Hindi and 2,865 Marathi).
- **Why no English?** IndicConformer doesn't support English.

**Code:** `experiments/semantic_branch/02_mse_distillation/step0_precompute_teacher_logits.py`

---

## 4. Stage 1: copy the teacher

```mermaid
flowchart TB
    A["Hindi or Marathi audio"] --> S["Student encoder<br/>training"]
    S --> H["Copy head for that language<br/>768 to 257"]
    H --> M{"MSE<br/>how different?"}
    T["Saved IndicConformer scores"] --> I["Stretch to the<br/>student's frames"]
    I --> M
```

**Problem 1: different speeds.** The teacher gives 12.5 frames per second and the student gives 50. So we stretch the teacher's scores by about 4 times.
*Example:* for a 5-second clip, about 62 teacher frames are stretched to 250 student frames.

**Problem 2: different word pieces.** Output number 5 means one thing in Hindi and another in Marathi. So each language has its own copy head, but both share one encoder.

| Setting | Value |
|---|---|
| Learning rate | 3e-5, with 500 warm-up steps |
| Epochs | Up to 20, stops after 5 without improvement |
| Result | Best at epoch 11, dev MSE 1.54 |

Don't compare this MSE with the acoustic one (0.348). They measure different things.

**Code:** `experiments/semantic_branch/02_mse_distillation/step1_semantic_mse_training.py`

---

## 5. Stage 2: add our letters

The two copy heads are thrown away. They know only the teacher's word pieces and no English. A new CTC head learns our 85 characters while the encoder is frozen, exactly as in the acoustic branch.

| Setting | Value |
|---|---|
| Data | Filter C: 10,230 training clips, now **with English** |
| Learning rate | 1e-3, with 200 warm-up steps |
| Result | Dev WER **40.11%** |

**Code:** `experiments/semantic_branch/03_sequential_ctc/step2b_sequential_ctc.py`

---

## 6. Stage 3: learn to write

```mermaid
flowchart TB
    A["Child's audio"] --> G["SpecAugment<br/>hide small parts"]
    G --> S["Student encoder<br/>training"]
    S --> D["Dropout 0.1"]
    D --> H["CTC head<br/>768 to 85"]
    H --> C{"CTC loss only"}
    X["Transcript"] --> C
```

**There is no teacher here.** Its knowledge is already inside the encoder from stage 1. Now the encoder is free to change in any way that helps it write.

**SpecAugment** hides parts of the sound picture: 2 bands of pitch (up to 15 of 80) and 2 pieces of time (up to 0.5 seconds each). The places change every time, so the model can't simply remember a clip.

| Setting | Value |
|---|---|
| Data | Filter C: 10,230 training clips, all languages |
| Learning rate | 2e-5, with 1000 warm-up steps and then a cosine drop |
| Update | After every 4 clips |
| Epochs | Up to 30, stops after 7 without improvement |
| Result | Best dev WER **5.04%** (epoch 29) |

**Code:** `experiments/semantic_branch/04_joint_training/step3_semantic_joint_training.py` with `--ctc_only --freeze_layers 0`

---

## 7. Results

| Step | Trained on all clips, full test | Trained on filter C, filter C dev |
|---|---|---|
| Stage 2, encoder frozen | 49.02% | 40.11% |
| **Stage 3, CTC only** | **14.83%** | **5.04%** |

Compare numbers only inside one column. The two columns use different clips.

---

## 8. Why stage 3 has no copying

We did try it. All runs here used all clips, not filter C.

| Date | What we tried | Result |
|---|---|---|
| 9–11 Sep 2026 | MSE + CTC, lower 6 layers frozen | Worse than stage 2, so we added a CTC-only mode |
| 21 Sep 2026 | MSE + CTC, all layers open | Dev WER 14.63% |
| 21 Sep 2026 | **CTC only, all layers open** | **Dev WER 12.77%** |

Both 21 Sep runs used SpecAugment and stopped early at about epoch 20. CTC only was lower at every epoch, so the comparison is fair, but each run was done only once.

The likely reason is that the two losses pull in different directions. MSE says "give the same scores as the teacher", and CTC says "write our letters". After stage 1, the first instruction is no longer needed.

---

## 9. The two branches side by side

| | Acoustic | Semantic |
|---|---|---|
| Teacher knows | Children's voices | Hindi and Marathi |
| What is copied | Inner features (1024 numbers) | Output scores (257 numbers) |
| Languages in stage 1 | All three | Hindi and Marathi |
| Stage 3 loss | 0.5 MSE + 0.5 CTC | **CTC only** |
| SpecAugment in stage 3 | No | **Yes** |
| Learning rate in stage 3 | 3e-5, linear drop | 2e-5, cosine drop |
| Update in stage 3 | Every clip | Every 4 clips |
| Best dev WER (filter C) | 10.7% | **5.04%** |

This gap doesn't prove that one teacher is better. Stage 3 is also different. See section 9 of the [acoustic file](02_acoustic_branch.md).

---

## 10. Explain it in 30 seconds

> "The semantic branch is a second small Whisper encoder that learns from IndicConformer, an expert on Indian languages. First it copies the teacher's scores for Hindi and Marathi sounds. Then we throw away the teacher's word pieces and add our own 85 letters, which include English. Last, we train it only to write correct text, while we hide small parts of the audio so it can't memorise. This is our stronger branch today."

---

## Which file does what

| File | What it does |
|---|---|
| `experiments/semantic_branch/02_mse_distillation/step0_precompute_teacher_logits.py` | Stage 0, save the teacher's scores |
| `experiments/semantic_branch/02_mse_distillation/step1_semantic_mse_training.py` | Stage 1, copy the teacher |
| `experiments/semantic_branch/02_mse_distillation/step2_semantic_evaluate.py` | Test stage 1 |
| `experiments/semantic_branch/03_sequential_ctc/step2b_sequential_ctc.py` | Stage 2, train the CTC head |
| `experiments/semantic_branch/03_sequential_ctc/step2c_sequential_ctc_evaluate.py` | Test stage 2 |
| `experiments/semantic_branch/04_joint_training/step3_semantic_joint_training.py` | Stage 3, CTC only |
| `experiments/semantic_branch/04_joint_training/step4_semantic_joint_evaluate.py` | Test stage 3 |
| `hpc/v2_fullaudio/05_semantic_ctc.pbs`, `06_semantic_unfrozen.pbs` | The exact HPC settings for stages 2 and 3 |

`05_muril_cross_modal/` is an older experiment. It is **not** part of V2.
