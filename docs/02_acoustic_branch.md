# Acoustic Branch: Learning Children's Voices

**In one line:** a Whisper-Small encoder first copies Kid-Whisper, so it learns how children sound, and then learns to write letters.

Read [00_project_idea.md](00_project_idea.md) first. This file explains only the acoustic student.

---

## 1. The big picture

| Stage | What it learns | Encoder | Needs transcripts? | Loss |
|---|---|---|---|---|
| **1. Copy** | To hear like Kid-Whisper | Training | No | MSE |
| **2. Add letters** | To turn sound into letters | **Frozen** | Yes | CTC |
| **3. Train together** | To do both at once | Training | Yes | 0.5 MSE + 0.5 CTC |

- **MSE** measures how far the student's numbers are from the teacher's numbers. Lower means a better copy.
- **CTC** measures how well the predicted letters match the transcript. Lower means better writing.
- **Frozen** means the weights don't change.

---

## 2. The parts

| Part | Model | Size | Used in the final system? |
|---|---|---|---|
| Teacher | Kid-Whisper Medium encoder (`aadel4/kid-whisper-medium-en-myst`) | 24 layers, 1024 numbers per frame | No |
| **Student** | Whisper-Small encoder | 12 layers, 768 numbers per frame, 88.2M parameters | **Yes** |
| Projection | One linear layer, 768 → 1024 | 0.79M | No |
| CTC head | One linear layer, 768 → 85 | 0.07M | Only to start the fusion head |

**Why a projection?** The student gives 768 numbers and the teacher gives 1024, so we can't compare them directly. The projection changes 768 into 1024.

**What are the 85 outputs?** 82 characters (22 English letters and 60 Devanagari characters), a space, an "unknown" symbol and a "blank". Blank means "no letter here".

---

## 3. From audio to frames

1. The audio is changed to 16 kHz mono, at most 30 seconds.
2. Whisper makes a mel spectrogram (a picture of the sound): 80 × 3000.
3. The encoder gives 1500 frames, and each frame covers 20 ms.
4. Short clips are padded with silence. We **remove the padding** before the loss.

*Example:* a 5-second clip has 250 real frames. The other 1250 are padding and are ignored.

---

## 4. Stage 1: copy the teacher

```mermaid
flowchart TB
    A["Child's audio"] --> S["Student encoder<br/>training"]
    A --> T["Kid-Whisper encoder<br/>frozen"]
    S --> P["Projection<br/>768 to 1024"]
    P --> M{"MSE<br/>how different?"}
    T --> M
```

The same clip goes to both models. Both give one output every 20 ms, so frame 10 of the student matches frame 10 of the teacher.

| Setting | Value |
|---|---|
| Data | All 13,765 training clips, in all three languages |
| Learning rate | 3e-5, with 500 warm-up steps and then a linear drop |
| Epochs | Up to 20, stops after 5 without improvement |
| Result | Dev MSE 0.348 |

- **Why all clips, even noisy ones?** This stage doesn't use transcripts, so a wrong transcript can't hurt.
- **Why all languages?** We copy how a child's voice sounds, not the words.
- **Why copy the inner features and not the text?** Kid-Whisper writes only English.

**Code:** `experiments/acoustic_branch/01_mse_distillation/step2_acoustic_distillation.py`

---

## 5. Stage 2: add the letters

```mermaid
flowchart TB
    A["Child's audio"] --> S["Student encoder<br/>frozen"]
    S --> H["CTC head<br/>768 to 85, training"]
    H --> C{"CTC loss"}
    X["Transcript"] --> C
```

The CTC head starts from random numbers. If everything trained together now, a random head would send bad signals to the encoder. So we train only the head first.

| Setting | Value |
|---|---|
| Data | Filter C: 10,230 training clips |
| Learning rate | 1e-3, with 500 warm-up steps |
| Epochs | Up to 30, stops after 5 without improvement |
| Result | Dev WER **49.4%** |

The WER is high because one small layer can't do much with a frozen encoder. It is only a good starting point for stage 3.

**Code:** `experiments/acoustic_branch/02_sequential_ctc/ctc_training.py`

---

## 6. Stage 3: train everything together

```mermaid
flowchart TB
    A["Child's audio"] --> S["Student encoder<br/>training"]
    A --> T["Kid-Whisper encoder<br/>frozen"]
    S --> P["Projection"]
    P --> M{"MSE"}
    T --> M
    S --> H["CTC head"]
    H --> C{"CTC loss"}
    X["Transcript"] --> C
    M --> L["Total loss<br/>0.5 MSE + 0.5 CTC"]
    C --> L
```

Now the encoder is open again, and it gets **two instructions at the same time**: "stay like Kid-Whisper" (MSE) and "write the correct letters" (CTC).

| Setting | Value |
|---|---|
| Starts from | Stage 1 encoder and projection, stage 2 head |
| Data | Filter C: 10,230 training clips |
| Learning rate | 3e-5, with 500 warm-up steps and then a linear drop |
| Update | After every clip |
| SpecAugment | **None** |
| Epochs | Up to 30, stops after 5 without improvement |
| Result | Best dev WER **10.7%** (epoch 12), stopped at epoch 26 |

**Code:** `experiments/acoustic_branch/03_joint_training/joint_training.py`

---

## 7. Results

| Step | Trained on all clips, full test | Trained on filter C, filter C dev |
|---|---|---|
| Stage 2, encoder frozen | 81.86% | 49.4% |
| **Stage 3, together** | **19.97%** | **10.7%** |
| *Semantic branch, final* | *14.83%* | *5.04%* |

Compare numbers only inside one column. The two columns use different clips.

---

## 8. Why stage 3 was designed this way

- **5 Sep 2026:** with a frozen encoder, WER was about 82%. The encoder had learned to copy, not to write. We opened the encoder and kept both losses, so it could learn to write without forgetting the teacher. WER fell to about 20%, so this was a big step forward.
- **9–21 Sep 2026:** we tried the same two-loss idea in the semantic branch. There it was worse than CTC alone, so we removed MSE **in that branch** and added SpecAugment.
- **The acoustic branch was not updated** with these two lessons. They came after its training was finished.

---

## 9. Known problem: it memorises

In stage 3, the model learns the training clips almost perfectly but stops improving on new children:

| Epoch | Training CTC loss | Dev WER |
|---|---|---|
| 1 | 0.550 | 17.2% |
| 5 | 0.124 | 11.7% |
| **12** | 0.029 | **10.7% (best)** |
| 20 | 0.006 | 11.5% |
| 26 | **0.001** | 12.0% |

We tested two likely causes in a small experiment: 1,998 training clips, 8 epochs, one seed.

| Stage 3 setup | Dev WER |
|---|---|
| Now: MSE on, no SpecAugment | 21.20% |
| MSE on, with SpecAugment | 16.86% |
| MSE off, no SpecAugment | 14.15% |
| **MSE off, with SpecAugment** | **11.77%** |

These numbers are high because only 20% of the data was used. The **difference** between the rows is what matters.

- **Cause 1: copying never stops.** Stage 1 has already given the teacher's knowledge. In stage 3 the copying loss makes the encoder worse on new children.
- **Cause 2: no SpecAugment.** SpecAugment hides small parts of the sound, so the model can't simply remember each clip.

**Planned fix:** train stage 3 with CTC only and with SpecAugment, as in the semantic branch. Kid-Whisper still teaches in stage 1. This is **not yet tested on the full data**.

---

## 10. Explain it in 30 seconds

> "The acoustic branch is a small Whisper encoder that learns from Kid-Whisper, an expert on children's voices. First it copies how Kid-Whisper hears each 20 milliseconds of sound, without any text. Then we add a small layer that turns sound into letters. Last, we train both together. Today the last stage still copies the teacher while it learns to write, and it starts to memorise the training clips. So our next step is to stop copying in that stage and hide small parts of the audio."

---

## Which file does what

| File | What it does |
|---|---|
| `experiments/acoustic_branch/01_mse_distillation/step2_acoustic_distillation.py` | Stage 1, copy the teacher |
| `experiments/acoustic_branch/02_sequential_ctc/ctc_training.py` | Stage 2, train the CTC head |
| `experiments/acoustic_branch/02_sequential_ctc/ctc_evaluate.py` | Test stage 2 |
| `experiments/acoustic_branch/03_joint_training/joint_training.py` | Stage 3, train together |
| `experiments/acoustic_branch/03_joint_training/joint_evaluate.py` | Test stage 3 |
| `hpc/v2_fullaudio/02_acoustic_ctc.pbs`, `03_acoustic_joint.pbs` | The exact HPC settings for stages 2 and 3 |

Next: [03_semantic_branch.md](03_semantic_branch.md)
