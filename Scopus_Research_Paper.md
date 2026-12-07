# Comparative Study of Rule-Based, Prompt-Based, and Fine-Tuned Encoder–Decoder Models for Indian Sign Language Gloss-to-English Translation

**Authors:** Md Dilnawaz Ahmad¹, Rina Damdoo¹  
¹ Department of Computer Science and Engineering, Indian Institute of Information Technology, Design and Manufacturing (IIITDM) Kurnool, Andhra Pradesh, India  
*Email: 124ad0029@iiitk.ac.in, rinadamdoo@gmail.com*

---

## Abstract

Indian Sign Language (ISL) possesses an independent grammatical structure—frequently exhibiting Subject–Object–Verb (SOV) word order, sentence-initial or sentence-final temporal markers, clause-final negation (`NEG`), and WH-question markers—that differs substantially from English Subject–Verb–Object (SVO) syntax. Direct token-by-token mapping of recognized ISL sign glosses therefore yields ungrammatical and unnatural English text. In this paper, we present the **Phase 3 ISL Gloss-to-English Translation System**, designed specifically for school-level communication and vocabulary. We curate a parallel ISL gloss–English corpus of 254 sentence pairs (expanded from an initial 99-pair benchmark) annotated with tense and sentence type, and conduct a controlled empirical comparison across four translation paradigms: (1) a linguistic **Rule-Based** engine with input normalization, (2) **Few-Shot Prompting** of an instruction-tuned model (`Flan-T5-small`), (3) **Fine-Tuned `Flan-T5-small`** (80M parameters), and (4) **Fine-Tuned `mT5-small`** (300M parameters). Experimental evaluation on held-out test sets using BLEU, chrF, and inference latency demonstrates that the Rule-Based system achieves **70.04 BLEU** and **93.99 chrF** at **0.0 ms** latency on 39 unseen test pairs. Among neural models, fine-tuning `Flan-T5-small` improves BLEU from **5.58** (un-finetuned prompting) to **45.41** (+39.83 BLEU) on a 16-pair test split, while expanding training data from 99 to 254 pairs and tuning the learning rate (`1e-3`) boosts `mT5-small` from **0.72 BLEU** to **19.64 BLEU** (a 27× improvement). Our findings highlight why instruction-tuned models outperform span-corruption multilingual models in low-resource gloss translation and motivate a hybrid neural–linguistic architecture.

**Keywords:** Indian Sign Language (ISL), Gloss-to-English Translation, mT5, Flan-T5, Rule-Based NLP, Low-Resource Machine Translation, Assistive Technology.

---

## 1. Introduction

Sign language serves as the primary medium of communication for millions of deaf and hard-of-hearing individuals. In India, Indian Sign Language (ISL) is widely used across schools and communities, yet a persistent communication barrier exists between ISL users and non-signers—particularly in classroom environments. Automated ISL translation systems are typically structured as a multi-stage pipeline: Phase 1 addresses isolated alphabet and numeral recognition, Phase 2 performs continuous or isolated word-level sign recognition to emit a sequence of gloss tokens, and **Phase 3** translates those gloss sequences into grammatically well-formed, natural English sentences.

A central challenge in Phase 3 is that ISL is not a word-for-word encoding of English. For example, the ISL gloss sequence `YESTERDAY I SCHOOL GO` expresses past time lexically at the start of the utterance, omits the English preposition *"to"*, and places the verb `GO` in sentence-final SOV position. A literal translation (*"Yesterday I school go"*) is ungrammatical, whereas the intended school-level English output is *"I went to school yesterday."* Similarly, negation is often marked post-verbally (`HE SCHOOL GO NEG` → *"He does not go to school."*), and WH-questions place interrogative tokens at the end (`YOU LIVE WHERE` → *"Where do you live?"*).

Because large-scale, aligned ISL gloss-to-English corpora remain scarce—existing datasets such as ISLTranslate, iSign, and SanketVaani-1K focus primarily on video-to-text or sign recognition—low-resource translation techniques must be carefully benchmarked. In this work, we design, implement, and evaluate a complete Phase 3 translation system comparing rule-based, prompt-based, and fine-tuned sequence-to-sequence models (`Flan-T5-small` and `mT5-small`) under controlled experimental conditions, and deploy the system via an interactive web interface.

---

## 2. Related Work

Neural machine translation (NMT) for sign language glosses commonly adopts encoder–decoder Transformer architectures. Raffel et al. (2020) introduced the Text-to-Text Transfer Transformer (T5), unifying NLP tasks under a single sequence-to-sequence framework. Xue et al. (2021) extended T5 to **mT5**, a massively multilingual model pretrained on 101 languages using span corruption. Subsequently, Chung et al. (2022) demonstrated that instruction fine-tuning (**Flan-T5**) across 1,800+ tasks substantially improves zero-shot and few-shot generalization even at small parameter scales (80M parameters).

In the Indian Sign Language domain, prior resources such as SanketVaani-1K, iSign, and ISLTranslate have advanced sign video recognition and sentence-level translation, yet aligned, school-vocabulary gloss-to-English datasets remain limited. Consequently, comparing deterministic linguistic rules against low-resource fine-tuning of pretrained encoder–decoder models is essential before selecting a production architecture.

---

## 3. Dataset Construction

To evaluate all approaches on school-level communication, we constructed a parallel ISL gloss–English dataset (`isl_dataset.csv`) annotated with `gloss`, `english`, `tense` (`present`, `past`, `future`), and `sentence_type` (`statement`, `question`, `negative`).

- **Initial Benchmark (99 pairs):** Split 70% / 15% / 15% (seed 42) into **69 training**, **14 validation**, and **16 test** pairs.
- **Expanded Corpus (254 pairs):** To mitigate neural underfitting—particularly for larger multilingual models—we expanded the corpus to **254 pairs**, split into **177 training**, **38 validation**, and **39 test** pairs.

| Tense / Type | Example ISL Gloss | Target English |
|---|---|---|
| Present Statement | `I SCHOOL GO` | I go to school. |
| Past Statement | `YESTERDAY I SCHOOL GO` | I went to school yesterday. |
| Future Statement | `TOMORROW I SCHOOL GO` | I will go to school tomorrow. |
| 3rd-Person Agreement | `HE FOOD EAT` | He eats food. |
| WH-Question | `YOU LIVE WHERE` | Where do you live? |
| Negation | `HE SCHOOL GO NEG` | He does not go to school. |
| Stative Predicate | `SHE HAPPY` | She is happy. |

---

## 4. Methodology

### 4.1 Rule-Based Linguistic Translator
Our rule-based engine (`RuleBasedTranslator`) executes a deterministic pipeline:
1. **Input Normalization:** Converts tokens to uppercase, maps negation variants (`NOT`, `DON'T`, `DID NOT`) to `NEG` (preserving past tense from `DID`), maps inflected past forms (`ATE` → `EAT`, `WENT` → `GO`) to base lemmas, and strips redundant auxiliaries while preserving content uses of `HAVE` and `DO` (e.g., `I DO THAT YESTERDAY` → *"I did that yesterday."*).
2. **Feature Extraction:** Identifies temporal markers (`YESTERDAY`, `TODAY`, `TOMORROW`), `NEG`, and WH-words (`WHERE`, `WHAT`, `WHO`, `WHEN`, `HOW`).
3. **SVO Reordering & Realization:** Extracts subject and final verb, applies subject–verb agreement and irregular past conjugation across 50+ verbs, inserts `"to"` before location nouns with motion verbs and `"a/an"` before countable nouns, and handles stative `BE` predicates.

### 4.2 Fine-Tuned Encoder–Decoder Models (`Flan-T5-small` & `mT5-small`)
We fine-tuned two pretrained sequence-to-sequence models using PyTorch and Hugging Face `Seq2SeqTrainer`:
- **`google/flan-t5-small` (~80M parameters):** Prefix `"Translate the following Indian Sign Language gloss sequence to natural English: "`, trained for **20 epochs** (`batch_size=8`, `lr=5e-4`, AdamW, warmup 10 steps, weight decay 0.01).
- **`google/mt5-small` (~300M parameters):** Prefix `"translate ISL gloss to English: "`, evaluated in two runs:
  - *Run 1 (99 pairs):* 12 epochs, `batch_size=8`, `lr=5e-4`.
  - *Run 2 (254 pairs):* 20 epochs, `batch_size=16`, `lr=1e-3`.

In all runs, target padding tokens were masked with `-100` in the label tensor so cross-entropy loss was computed solely over valid English tokens, and the checkpoint with lowest validation loss was retained. Inference used beam search (`num_beams=4`).

### 4.3 Prompt-Based Baseline
To measure zero-training capability, `PromptTranslator` queries un-finetuned `google/flan-t5-small` with a 7-example few-shot prompt specifying SOV-to-SVO reordering, tense rules, and negation handling.

### 4.4 English-to-ISL-Gloss Translation Analysis
To support bidirectional classroom communication (enabling teachers and non-signers to convert natural English into ISL glosses), we implemented `EnglishToGlossTranslator` (`src/english_to_gloss.py`). Its pipeline performs: (1) contraction expansion (`doesn't` → `DOES NOT`) and punctuation removal, (2) tense, negation, and WH-question detection, (3) removal of English-specific function words (articles `a/an/the`, copula/auxiliaries `is/am/are/do/does/did/will`, and prepositions `to/at/in/on`) while preserving content uses of `HAVE` and `DO`, (4) lexical normalization (e.g., `EXAMINATION` → `EXAM`) and verb lemmatization (`went` → `GO`, `eats` → `EAT`), and (5) structural reordering from English SVO to ISL `[TIME] + [SUBJECT] + [OBJECTS] + [VERB] + [WH] + [NEG]`.

For example, *"When is your semester examination?"* strips `"is"`, maps `"examination"` → `EXAM`, and relocates `"When"` to clause-final position, producing **`YOUR SEMESTER EXAM WHEN`**. Similarly, *"I went to school yesterday."* maps `"went"` → `GO`, drops `"to"`, and front-shifts `"yesterday"` to yield **`YESTERDAY I SCHOOL GO`**.

---

## 5. Experimental Results & Discussion

All models were evaluated on held-out unseen test splits using corpus **BLEU** (Papineni et al., 2002), **chrF** (Popović, 2015), and average inference latency (ms/sentence) on CPU.

### 5.1 Training Convergence
- **`Flan-T5-small` (99 pairs, 20 epochs):** Training loss converged from **3.437** to **0.011**; validation loss dropped from **1.072** to **1.005** (best **0.8316** at Epoch 2) in **1,138.6 s**.
- **`mT5-small` Run 1 (99 pairs, 12 epochs, `lr=5e-4`):** Training loss dropped from **29.60** to **5.353**; validation loss only reached **3.334** in **1,559.2 s**.
- **`mT5-small` Run 2 (254 pairs, 20 epochs, `lr=1e-3`):** Training loss dropped from **25.51** to **1.296**; validation loss improved from **15.39** to **1.851** in **14,915.5 s**.

### 5.2 Quantitative Evaluation

| Approach | Dataset / Test Split | BLEU | chrF | Avg Latency (ms) |
|---|---|---:|---:|---:|
| **Rule-Based** | 99 pairs / 16 test | 63.73 | 97.04 | **0.0** |
| **Rule-Based** | 254 pairs / 39 test | **70.04** | **93.99** | **0.0** |
| **Flan-T5-small (Fine-Tuned)** | 99 pairs / 16 test | **45.41** | **72.02** | 565.2 |
| **mT5-small (Fine-Tuned, Run 1)** | 99 pairs / 16 test | 0.72 | 18.48 | 1,342.1 |
| **mT5-small (Fine-Tuned, Run 2)** | 254 pairs / 39 test | **19.64** | **43.96** | 1,272.2 |
| **Prompt-Based (Un-finetuned)** | 99 pairs / 16 test | 5.58 | 56.54 | 1,397.9 |
| **English → ISL Gloss (Rule-Based)** | 254 pairs / 39 test | **61.72** | **99.41** | **0.03** |

### 5.3 Key Findings
1. **Fine-Tuning vs. Prompting:** Un-finetuned `Flan-T5-small` (5.58 BLEU) frequently echoed uppercase gloss tokens. Fine-tuning on just 69 pairs raised BLEU to **45.41** (+39.83 BLEU), proving effective task adaptation.
2. **Flan-T5 vs. mT5 in Low-Resource Regimes:** `Flan-T5-small` (80M, instruction-pretrained) converged rapidly from initial loss `3.437`, whereas `mT5-small` (300M, span-corruption-pretrained with a 250K multilingual vocabulary) started at `29.60` loss and underfit on 69 pairs (0.72 BLEU). Expanding the dataset to 254 pairs and raising the learning rate to `1e-3` yielded a **27× BLEU gain** (0.72 → 19.64 BLEU) for `mT5-small`.
3. **Rule-Based Dominance on Structured Grammar:** Deterministic rules achieved **70.04 BLEU** and **93.99 chrF** at **0.0 ms** latency, making a hybrid rule–neural pipeline optimal for school-level deployment.

---

## 6. System Deployment

The translation module was packaged into a four-page Streamlit web application (*Translate*, *Dataset Explorer*, *Evaluate*, and *About*) with a high-contrast monochrome interface, deployed both locally (serving all four engines) and on Streamlit Community Cloud (`islglosstoenglish.streamlit.app`) for real-time accessibility.

---

## 7. Conclusion & Future Work

We presented a comparative study of rule-based, prompt-based, and fine-tuned encoder–decoder approaches for ISL Gloss-to-English translation. Results demonstrate that instruction-tuned `Flan-T5-small` outperforms `mT5-small` under low-resource constraints, while expanding training data from 99 to 254 pairs substantially improves `mT5-small` convergence. Future work will focus on validating an expanded 1,000+ pair corpus with ISL educators, integrating directly with Phase 2 video-based gloss recognition, and adding Text-to-Speech (TTS) output for classroom deployment.

---

## References

1. C. Raffel et al., "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer," *Journal of Machine Learning Research*, vol. 21, no. 140, pp. 1–67, 2020.
2. L. Xue et al., "mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer," in *Proc. NAACL-HLT*, pp. 483–498, 2021.
3. H. W. Chung et al., "Scaling Instruction-Finetuned Language Models," *arXiv preprint arXiv:2210.11416*, 2022.
4. K. Papineni, S. Roukos, T. Ward, and W.-J. Zhu, "BLEU: a Method for Automatic Evaluation of Machine Translation," in *Proc. ACL*, pp. 311–318, 2002.
5. M. Popović, "chrF: character n-gram F-score for automatic MT evaluation," in *Proc. WMT*, pp. 392–395, 2015.
