# The Idea: Two Teachers for Indian Children's Speech

**In one line:** no ready-made model knows both *children's voices* and *Indian languages*, so we learn each one from a different expert and then join them.

This file explains the idea only. The details of each part are in the other files (see the end).

---

## 1. The problem

We want a computer to write down what an Indian child says in Hindi, Marathi or English. This is called ASR (automatic speech recognition).

It is hard because **two problems come together**:

| Problem | Why it is hard |
|---|---|
| **Child speech** | Higher pitch, unclear pronunciation, uneven speed, pauses and repeated words |
| **Indian speech** | Different sounds, scripts and accents, and less training data than English |

Good models exist for each problem, but not for both:

| | Knows children's voices | Knows Indian languages |
|---|---|---|
| Whisper (general model) | Little | Some |
| Kid-Whisper | **Yes** | No, English only |
| IndicConformer | No, mainly adult speech | **Yes** |
| **What we want** | **Yes** | **Yes** |

**Why it matters:** a system that understands these children could support reading tests and learning apps in Indian schools.

---

## 2. Why not just fine-tune one model?

Fine-tuning means taking a ready model and training it more on our data. We do this too: it is our **baseline**. But it has a limit. The model must learn children's voices and Indian languages together, from a small dataset.

**Our question:** experts for each half already exist. Can we take their knowledge, instead of learning everything from our small data?

---

## 3. Where the idea came from: the CARE paper

> S. Dutta and S. Ganapathy, *Leveraging Content and Acoustic Representations for Speech Emotion Recognition*, IEEE Transactions on Audio, Speech and Language Processing, 2025. ([code](https://github.com/iiscleap/CARE))

CARE finds the **emotion** in speech. Its main idea is that speech carries two kinds of information, so it uses two encoders, each with its own teacher:
- **Semantic encoder:** *what* is said
- **Acoustic encoder:** *how* it sounds

Then it joins both to make the decision.

**We took this idea, "split, learn separately, then join", and changed it for our problem:**

| | CARE | Our work |
|---|---|---|
| Task | Find the emotion | Write the words |
| Acoustic teacher | PASE+ (general sound features) | **Kid-Whisper** (children's voices) |
| Semantic teacher | RoBERTa (a text model) | **IndicConformer** (Indian languages) |
| Encoders | First layers shared, then split | Two fully separate encoders |
| Joining | One fixed weight for each layer | A gate that can change at every moment |
| Output | One emotion for the whole clip | A sequence of letters |

---

## 4. Our approach: teachers and students

We use **knowledge distillation**. A large expert model (the teacher) listens to a clip, and a smaller model (the student) learns to copy what the teacher produces.

Think of a student with two tutors. One tutor knows how children speak. The other knows Hindi and Marathi. The student learns from each one separately and then uses both.

Two useful points:
- **Copying a teacher needs only audio, not transcripts.** So clips with a wrong transcript can still help in this step.
- **Teachers are used only in training.** The final system doesn't need them, so it stays small.

---

## 5. Why these models?

| Role | Model | Why we chose it |
|---|---|---|
| **Acoustic teacher** (child side) | Kid-Whisper Medium | It is Whisper trained further on MyST, a set of American children's speech. It is also from the Whisper family, like our student, so copying it is easier |
| **Semantic teacher** (Indian side) | IndicConformer, by AI4Bharat | It is built for 22 Indian languages, including Hindi and Marathi |
| **Students** (two of them) | Whisper-Small encoder | It already knows many languages and is small enough to train on one GPU |

**Why does an English teacher help with Hindi children?** We copy how it *hears* (its inner sound features), not the words it writes. Our idea is that children's voices share things like high pitch in every language.

**What about English on the Indian side?** IndicConformer doesn't support English. So this student copies the teacher only on Hindi and Marathi, and learns English later from our transcripts.

**What does "semantic" mean here?** It means language knowledge: which sounds and letters belong to Hindi and Marathi. It does not mean understanding the meaning of a sentence. We kept the name from CARE.

---

## 6. Building the architecture

**Step 1: each student copies its own teacher.**

```mermaid
flowchart TB
    A[Child's audio] --> T1["Kid-Whisper<br/>teacher, fixed"]
    A --> S1["Acoustic student"]
    S1 -. "copies" .-> T1
    A --> T2["IndicConformer<br/>teacher, fixed"]
    A --> S2["Semantic student"]
    S2 -. "copies" .-> T2
```

**Step 2: each student learns to write.** We now use the transcripts. Each student learns to turn sound into letters, using a method called CTC.

**Step 3: join them.** The teachers are removed. A small **gate** looks at both students at every moment and decides how much to trust each one. Then the whole model is trained together.

```mermaid
flowchart TB
    A[Child's audio] --> S1["Acoustic student<br/>child's voice"]
    A --> S2["Semantic student<br/>Indian languages"]
    S1 --> G{"Gate<br/>how much of each?"}
    S2 --> G
    G --> C["CTC<br/>picks the letters"]
    C --> O["Text in Hindi,<br/>Marathi or English"]
```

The second picture is the **final system**. We call it **V2** in the code and results.

---

## 7. What is new in our work

1. We bring child speech and Indian languages together, with one expert teacher for each.
2. We move CARE's two-encoder idea from emotion recognition to speech recognition.
3. We report word error rates on the ASER dataset. We have not found earlier work that does this.

**What we still need to show:** how much of the improvement comes from the teachers, and how much from training on our data and using two encoders.

---

## 8. Explain it in 30 seconds

> "Speech recognition works poorly for Indian children, because children's voices and Indian languages are both hard, and no ready model handles both. So we use two teachers. Kid-Whisper knows children's voices, and IndicConformer knows Indian languages. Two small student models each learn from one teacher. Then a gate joins them and decides, at every moment, how much to trust each one. The idea of splitting speech into two parts comes from the CARE paper on emotion recognition, and we changed it for speech recognition."

---

## Other files

| File | What it covers |
|---|---|
| [01_data_preprocessing_baselines.md](01_data_preprocessing_baselines.md) | Data, cleaning, filters and the baselines |
| [02_acoustic_branch.md](02_acoustic_branch.md) | The student that learns from Kid-Whisper, step by step |
| [03_semantic_branch.md](03_semantic_branch.md) | The student that learns from IndicConformer, step by step |
| Fusion and results | Coming next |

| Code folder | What it covers |
|---|---|
| `experiments/acoustic_branch/` | The student that learns from Kid-Whisper |
| `experiments/semantic_branch/` | The student that learns from IndicConformer |
| `experiments/combined_branch/` | The gate that joins both students |
