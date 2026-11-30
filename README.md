# ISL Gloss-to-English Translation System
## Phase 3 — AI-Based Indian Sign Language Translator

> Converts recognized ISL gloss sequences into grammatically correct, natural English sentences — designed for school children.

---

## 📂 Project Structure

```
ISL_gloss_to_English/
│
├── data/
│   └── isl_dataset.csv          # 100 parallel gloss–English pairs
│
├── src/
│   ├── rule_based_translator.py  # Linguistic rule-based system
│   ├── model_translator.py       # mT5 / Flan-T5 inference wrapper
│   ├── prompt_translator.py      # Few-shot prompt-based translation
│   └── dataset_utils.py          # Data loading, splitting, preprocessing
│
├── evaluation/
│   └── evaluate.py               # BLEU, chrF evaluation script
│
├── models/
│   ├── mt5_isl/                  # Fine-tuned mT5-small (after training)
│   └── flan_t5_isl/              # Fine-tuned Flan-T5-small (after training)
│
├── ui/
│   └── app.py                    # Streamlit UI (colorful, school-themed)
│
├── notebooks/                    # Jupyter notebooks for experiments
├── translate.py                  # CLI translation script
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Try the Rule-Based Translator (no training needed)
```bash
python translate.py "YESTERDAY I SCHOOL GO"
# Output: I went to school yesterday.

python translate.py --demo   # Run all built-in examples
```

### 3. Launch the UI
```bash
streamlit run ui/app.py
```

### 4. Prepare dataset splits
```bash
python src/dataset_utils.py
```

### 5. Fine-tune mT5-small
```bash
python src/train_model.py --model mt5 --epochs 20 --batch_size 8
```

### 6. Fine-tune Flan-T5-small
```bash
python src/train_model.py --model flan_t5 --epochs 20 --batch_size 8
```

### 7. Evaluate any approach
```bash
python evaluation/evaluate.py --approach rule_based
python evaluation/evaluate.py --approach mt5
python evaluation/evaluate.py --approach all --save_json
```

---

## 🌐 UI Pages

| Page | Description |
|---|---|
| 🏠 Translate | Enter a gloss, pick an approach, get instant translation |
| 📚 Dataset Explorer | Browse, filter, and search all gloss–English pairs |
| 📊 Evaluate | Run metrics on any approach with one click |
| ℹ️ About | Project overview, grammar guide, approach comparison |

---

## 🏗️ Architecture

```
ISL Gloss Sequence
      ↓
Text Preprocessing (uppercase, tokenize)
      ↓
Linguistic Feature Identification
  (tense marker, NEG, WH-words, subject detection)
      ↓
Translation Engine
  ┌─────────────────┬────────────────────┬──────────────────┐
  │   Rule-Based    │  Fine-tuned mT5    │  Flan-T5 Prompt  │
  │  (always works) │  (needs training)  │  (needs GPU/API) │
  └─────────────────┴────────────────────┴──────────────────┘
      ↓
Natural English Sentence
```

---

## 📊 Approaches Compared

| Approach | Pros | Cons |
|---|---|---|
| **Rule-Based** | Fast, transparent, no training needed | Limited coverage, manual rules |
| **Fine-tuned mT5** | Data-driven, generalizes | Needs training data & GPU |
| **Fine-tuned Flan-T5** | Instruction-tuned, strong baseline | Larger, slower |
| **Prompt-Based** | Zero-shot capable | Needs LLM access |

---

## 🗣️ ISL Grammar Handled

| Feature | Example |
|---|---|
| SOV → SVO reordering | `I SCHOOL GO` → `I go to school.` |
| Past tense | `YESTERDAY I SCHOOL GO` → `I went to school yesterday.` |
| Future tense | `TOMORROW I SCHOOL GO` → `I will go to school tomorrow.` |
| Negation | `HE SCHOOL GO NEG` → `He does not go to school.` |
| WH-questions | `YOU LIVE WHERE` → `Where do you live?` |
| Stative sentences | `SHE HAPPY` → `She is happy.` |
| Subject–verb agreement | `HE EAT` → `He eats.` |
| Article insertion | `SHE BOOK READ` → `She reads **a** book.` |
| Preposition insertion | `I SCHOOL GO` → `I go **to** school.` |

---

## 📏 Evaluation Metrics

- **BLEU score** — n-gram precision
- **chrF score** — character-level F-score
- **Grammatical correctness** — manual review
- **Semantic preservation** — meaning fidelity check
- **Inference time** — ms per sentence

---

## 📝 Notes

- The dataset should be validated with an ISL expert or teacher.
- The rule-based system works without any training — ideal for initial demos.
- Fine-tuned models require a machine with at least 8 GB RAM (CPU) or a GPU.
- The UI falls back to rule-based translation if fine-tuned models are not found.

---

## 🏫 Design Goals

- School-level vocabulary and communication
- Simple, clear English sentences
- No invented information beyond what the gloss contains
- Meaning preservation over elaborate phrasing
