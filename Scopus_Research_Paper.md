# Comparative Study of Rule-Based, Prompt-Based, and Fine-Tuned Encoder–Decoder Models for Bidirectional Indian Sign Language Gloss–English Translation

**Authors:** Md Dilnawaz Ahmad¹, Rina Damdoo¹  
¹ Department of Computer Science and Engineering, Indian Institute of Information Technology, Design and Manufacturing (IIITDM) Kurnool, Andhra Pradesh, India  
*Email: 124ad0029@iiitk.ac.in, rinadamdoo@gmail.com*

---

## Abstract

Indian Sign Language (ISL) possesses an independent grammatical structure—frequently exhibiting Subject–Object–Verb (SOV) word order, lexical temporal markers, clause-final negation (`NEG`), and WH-question markers—that differs substantially from English Subject–Verb–Object (SVO) syntax. Direct token-by-token mapping of recognized ISL sign glosses therefore yields ungrammatical English text. In this paper, we present a bidirectional **Phase 3 ISL Gloss–English Translation System** tailored for school-level communication, vocabulary, classroom supplies, and student complaints. We construct a parallel corpus expanded across three stages (**99 → 254 → 1,122 unique pairs**, split 785 train / 168 validation / 169 test) covering 90+ school-domain terms and student complaints, and compare four paradigms: (1) linguistic **Rule-Based** translation (both `ISL → English` and `English → ISL Gloss`), (2) **Few-Shot Prompting** (`Flan-T5-small`), (3) **Fine-Tuned `Flan-T5-small`** (80M parameters, both directions), and (4) **Fine-Tuned `mT5-small`** (300M parameters). On 169 unseen test sentences, scaling the dataset to 1,122 pairs boosts **`Flan-T5-small`** (`ISL → English`) from 45.41 to **80.57 BLEU** (**88.25 chrF**) and **`mT5-small`** from 0.72 to **75.73 BLEU** (**86.21 chrF**), both surpassing the Rule-Based baseline (60.95 BLEU / 86.76 chrF) in BLEU. For reverse **`English → ISL Gloss`** translation (e.g., *"When is your semester examination?"* → `YOUR SEMESTER EXAM WHEN`), Rule-Based achieves **73.49 BLEU / 97.30 chrF** at 0.06 ms latency while Fine-Tuned `Flan-T5-small` achieves **69.37 BLEU / 88.17 chrF**. These results demonstrate how corpus scaling unlocks strong neural generalization even in compact encoder–decoder Transformers.

**Keywords:** Indian Sign Language (ISL), Bidirectional Gloss Translation, mT5, Flan-T5, Rule-Based NLP, Low-Resource Machine Translation, Assistive Technology.

---

## 1. Introduction

Sign language serves as the primary medium of communication for millions of deaf and hard-of-hearing individuals. In India, Indian Sign Language (ISL) is widely used across schools and communities, yet a persistent communication barrier exists between ISL users and non-signers—particularly in classroom environments. Automated ISL translation systems are typically structured as a multi-stage pipeline: Phase 1 addresses isolated alphabet and numeral recognition, Phase 2 performs word-level sign recognition to emit a sequence of gloss tokens, and **Phase 3** translates those gloss sequences into grammatically well-formed, natural English sentences (and vice versa for teacher-to-student classroom communication).

A central challenge in Phase 3 is that ISL is not a word-for-word encoding of English. For example, the ISL gloss sequence `YESTERDAY I SCHOOL GO` expresses past time lexically at the start of the utterance, omits the English preposition *"to"*, and places the verb `GO` in sentence-final SOV position. A literal translation (*"Yesterday I school go"*) is ungrammatical, whereas the intended school-level English output is *"I went to school yesterday."* Conversely, an English classroom question such as *"When is your semester examination?"* must drop the copula *"is"*, normalize *"examination"* → `EXAM`, and relocate *"When"* to clause-final position to form the ISL gloss `YOUR SEMESTER EXAM WHEN`. Similarly, negation uses clause-final `NEG` (`HE SCHOOL GO NEG` ↔ *"He does not go to school."*).

Because aligned, school-vocabulary ISL gloss–English corpora remain scarce—existing datasets such as ISLTranslate, iSign, and SanketVaani-1K focus primarily on video recognition or sentence-level video-to-text—dataset scaling and model selection must be evaluated systematically. In this work, we build a 1,122-pair school-domain corpus (incorporating 90 school terms, daily classroom supplies, and 70 student complaints) and benchmark rule-based, prompt-based, and fine-tuned `Flan-T5-small` and `mT5-small` models across both translation directions.

---

## 2. Related Work

Neural machine translation (NMT) for sign language glosses commonly adopts encoder–decoder Transformer architectures. Raffel et al. (2020) introduced the Text-to-Text Transfer Transformer (T5), unifying NLP tasks under a single sequence-to-sequence framework [1]. Xue et al. (2021) extended T5 to **mT5**, a multilingual model pretrained on 101 languages using span corruption [2]. Subsequently, Chung et al. (2022) demonstrated that instruction fine-tuning (**Flan-T5**) across 1,800+ tasks substantially improves zero-shot and few-shot generalization even at compact parameter scales (80M parameters) [3].

In the ISL domain, prior resources such as SanketVaani-1K, iSign, and ISLTranslate have advanced video sign recognition, yet clean bidirectional gloss–English benchmarks for school communication remain limited. Our work bridges this gap by evaluating how corpus scaling from 99 to 1,122 pairs transforms neural convergence for both `Flan-T5-small` and `mT5-small`.

---

## 3. Dataset Construction & Scaling

We constructed a parallel ISL gloss–English corpus (`isl_dataset.csv`) annotated with `gloss`, `english`, `tense` (`present`, `past`, `future`), and `sentence_type` (`statement`, `question`, `negative`). To study the impact of data scale under identical 70% / 15% / 15% splits (seed 42), we expanded the corpus across three stages:

1. **Stage 1 (99 pairs):** 69 train / 14 validation / 16 test — foundational SOV, tense, NEG, and WH patterns.
2. **Stage 2 (254 pairs):** 177 train / 38 validation / 39 test — expanded pronoun, verb, and location coverage.
3. **Stage 3 (1,122 pairs):** **785 train / 168 validation / 169 test** — incorporates **90 school-domain terms** (classroom, headmaster, blackboard, timetable, assignment, semester, prefect, counsellor, first aid, etc.), everyday student supplies (eraser, sharpener, scale, notebook, water bottle, uniform), classroom permission requests, and **70 student complaints** (peer behavior, broken fans/lights/desks, academic difficulties, and health issues).

| Category | Example ISL Gloss | Target English |
|---|---|---|
| Past Statement | `YESTERDAY I SCHOOL GO` | I went to school yesterday. |
| Future Statement | `TOMORROW WE PEN BORROW` | We will borrow a pen tomorrow. |
| WH-Question | `YOUR SEMESTER EXAM WHEN` | When is your semester examination? |
| Negation | `HE FOLDER BRING NEG` | He does not bring a folder. |
| Student Complaint | `CLASSROOM FAN WORK NEG` | The classroom fan does not work. |
| Health Complaint | `I HEADACHE HAVE` | I have a headache. |

---

## 4. Methodology

### 4.1 Rule-Based Linguistic Translators (Bidirectional)
- **`ISL → English` (`RuleBasedTranslator`):** Performs (1) input normalization (mapping `NOT`/`DID NOT` → `NEG`, lemmatizing past verbs such as `ATE` → `EAT`, preserving content uses of `HAVE` and `DO`), (2) temporal, `NEG`, and WH-feature detection, and (3) SVO reordering, subject–verb agreement across 75+ verbs, article (`a/an`) and preposition (`to`) insertion, and stative `BE` realization.
- **`English → ISL Gloss` (`EnglishToGlossTranslator`):** Expands contractions (`doesn't` → `DOES NOT`), strips articles (`a/an/the`), copula/auxiliaries (`is/am/are/do/does/did/will`), and prepositions (`to/at/in/on`) while preserving content `DO`/`HAVE`, normalizes nouns (`examination` → `EXAM`), lemmatizes verbs (`went` → `GO`), and reorders SVO into `[TIME] + [SUBJECT] + [OBJECTS] + [VERB] + [WH] + [NEG]`. For example, *"When is your semester examination?"* yields `YOUR SEMESTER EXAM WHEN`.

### 4.2 Fine-Tuned Encoder–Decoder Models (`Flan-T5-small` & `mT5-small`)
We fine-tuned pretrained sequence-to-sequence models using PyTorch and Hugging Face `Seq2SeqTrainer` with AdamW, warmup of 10 steps, weight decay 0.01, `-100` padding masking on target labels, `max_length=48`, and beam search (`num_beams=4`):
- **`Flan-T5-small` (80M, `ISL → English`):** Trained on 785 pairs for **10 epochs** (`batch_size=16`, `lr=5e-4`).
- **`Flan-T5-small` (80M, `English → ISL Gloss`):** Trained on 785 reversed pairs for **10 epochs** (`batch_size=16`, `lr=5e-4`).
- **`mT5-small` (300M, `ISL → English`):** Evaluated across all three dataset scales: Stage 1 (12 epochs, `lr=5e-4`), Stage 2 (20 epochs, `lr=1e-3`), and Stage 3 on 785 pairs (10 epochs, `batch_size=16`, `lr=1e-3`).

### 4.3 Prompt-Based Baseline
`PromptTranslator` evaluates un-finetuned `google/flan-t5-small` with a 7-example few-shot prompt specifying SOV-to-SVO reordering, tense, and negation rules.

### 4.4 Hybrid Meaning & Hallucination Guard
Because compact sequence-to-sequence models (80M–300M) can hallucinate unrelated words on out-of-vocabulary terms (e.g., mapping `"ma'am he is beating me"` → `HE ME MUSIC BRING`), we wrap neural decoding with a general meaning-preservation validator (`ModelTranslator` in `src/model_translator.py`). The guard extracts normalized content lemmas, rejects repetitive decoding loops and negation polarity flips, and falls back to the linguistic rule engine whenever the neural hypothesis invents unseen content words or omits core input lemmas (producing `MAAM HE ME BEAT`).

---

## 5. Experimental Results & Discussion

All approaches were evaluated on held-out unseen test splits using corpus **BLEU** [4], **chrF** [5], and average CPU inference latency.

### 5.1 Training Convergence on the 1,122-Pair Corpus (785 Train / 168 Val)
- **`Flan-T5-small` (`ISL → English`):** Validation loss dropped to **0.2505** (Ep. 6) and **0.2612** (Ep. 10), with final training loss **0.0208** (vs. 1.005 val loss on 99 pairs).
- **`Flan-T5-small` (`English → ISL Gloss`):** Final training loss reached **0.0544** and validation loss dropped to **0.3436**.
- **`mT5-small` (`ISL → English`):** Validation loss improved dramatically from **3.334** (Stage 1, 99 pairs) and **1.851** (Stage 2, 254 pairs) down to **0.6137** (Stage 3, 785 train pairs), with training loss reaching **0.0981–0.1396**.

### 5.2 Quantitative Evaluation Across Dataset Scales

| Direction | Approach | Dataset / Test Split | BLEU | chrF | Avg Latency (ms) |
|---|---|---|---:|---:|---:|
| ISL → EN | Prompt-Based (Un-finetuned `Flan-T5`) | 99 pairs / 16 test | 5.58 | 56.54 | 1,397.9 |
| ISL → EN | `mT5-small` (Run 1, `lr=5e-4`) | 99 pairs / 16 test | 0.72 | 18.48 | 1,342.1 |
| ISL → EN | `mT5-small` (Run 2, `lr=1e-3`) | 254 pairs / 39 test | 19.64 | 43.96 | 1,272.2 |
| ISL → EN | `Flan-T5-small` (Run 1) | 99 pairs / 16 test | 45.41 | 72.02 | 565.2 |
| ISL → EN | Rule-Based (`RuleBasedTranslator`) | 1,122 pairs / 169 test | 60.95 | 86.76 | **0.0** |
| ISL → EN | **`mT5-small` (Run 3, `lr=1e-3`)** | **1,122 pairs / 169 test** | **75.73** | **86.21** | 1,739.6 |
| ISL → EN | **`Flan-T5-small` (Pure Neural, Stage 3)** | **1,122 pairs / 169 test** | **80.57** | **88.25** | 734.2 |
| ISL → EN | **`Flan-T5-small + Hybrid Guard`** | **1,122 pairs / 169 test** | **81.22** | **92.94** | **559.5** |
| EN → ISL | `Flan-T5-small` (Pure Neural, `flan_t5_en2gloss`) | 1,122 pairs / 169 test | 69.37 | 88.17 | 962.1 |
| EN → ISL | Rule-Based (`EnglishToGlossTranslator`) | 1,122 pairs / 169 test | 73.49 | 97.30 | **0.06** |
| EN → ISL | **`Flan-T5-small + Hybrid Guard`** | **1,122 pairs / 169 test** | **77.40** | **97.92** | 661.5 |

### 5.3 Key Findings
1. **Impact of Dataset Scaling on Neural Models:** Increasing the corpus from 99 to 1,122 pairs transformed both neural models: `Flan-T5-small` rose from **45.41 → 80.57 BLEU** (+35.16 BLEU), and `mT5-small` rose from **0.72 → 19.64 → 75.73 BLEU** (+75.01 BLEU), allowing both fine-tuned Transformers to outperform the Rule-Based baseline (`60.95 BLEU`) in `ISL → English` translation by generating missing articles and copulas (e.g., `BLACKBOARD VERY DIRTY` → *"The blackboard is very dirty."*).
2. **`Flan-T5-small` vs. `mT5-small`:** `Flan-T5-small` (80M params) consistently outperforms `mT5-small` (300M params) in both accuracy (**80.57 vs. 75.73 BLEU**) and inference speed (**734 ms vs. 1,740 ms**), confirming that instruction pretraining provides a stronger inductive bias than span corruption for compact sign-gloss translation.
3. **Bidirectional Symmetry (`English → ISL Gloss`):** For reverse translation, deterministic rules achieve **73.49 BLEU / 97.30 chrF** at 0.06 ms, while fine-tuned `Flan-T5-small` reaches **69.37 BLEU / 88.17 chrF** and accurately maps unseen classroom questions such as *"When is your semester examination?"* → `YOUR SEMESTER EXAM WHEN`.

---

## 6. System Deployment

The bidirectional translation system is deployed via a four-page Streamlit web application (*Translate*, *Dataset*, *Evaluate*, *About*) supporting both `ISL Gloss → English` and `English → ISL Gloss` locally (all fine-tuned neural and rule-based engines) and on Streamlit Community Cloud (`islglosstoenglish.streamlit.app`).

---

## 7. Conclusion & Future Work

We presented a bidirectional Phase 3 ISL Gloss–English translation system evaluated across 1,122 school-domain parallel pairs. Experimental results prove that scaling training data from 99 to 1,122 pairs enables fine-tuned `Flan-T5-small` (**80.57 BLEU**) and `mT5-small` (**75.73 BLEU**) to surpass rule-based `ISL → English` translation (**60.95 BLEU**), while rule-based `English → ISL Gloss` achieves **73.49 BLEU / 97.30 chrF** alongside `Flan-T5-small` (**69.37 BLEU**). Future work will validate the dataset with ISL educators, integrate directly with Phase 2 sign recognition, and incorporate Text-to-Speech (TTS) audio playback.

---

## References

1. C. Raffel et al., "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer," *Journal of Machine Learning Research*, vol. 21, no. 140, pp. 1–67, 2020.
2. L. Xue et al., "mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer," in *Proc. NAACL-HLT*, pp. 483–498, 2021.
3. H. W. Chung et al., "Scaling Instruction-Finetuned Language Models," *arXiv preprint arXiv:2210.11416*, 2022.
4. K. Papineni, S. Roukos, T. Ward, and W.-J. Zhu, "BLEU: a Method for Automatic Evaluation of Machine Translation," in *Proc. ACL*, pp. 311–318, 2002.
5. M. Popović, "chrF: character n-gram F-score for automatic MT evaluation," in *Proc. WMT*, pp. 392–395, 2015.
