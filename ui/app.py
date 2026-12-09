"""
ISL Gloss-to-English Translator  —  Clean Black & White UI
===========================================================
Run with:   streamlit run ui/app.py
"""

import os
import sys
import time
import csv
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.rule_based_translator import RuleBasedTranslator

st.set_page_config(
    page_title="ISL Gloss Translator",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* ── Hide default Streamlit deploy/menu clutter while keeping sidebar toggle ── */
header[data-testid="stHeader"] {
    background: #ffffff !important;
    border-bottom: 1px solid #eeeeee;
}

.block-container {
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1180px;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #fafafa !important;
    border-right: 1px solid #e5e5e5 !important;
}

/* ── Header banner ── */
.header-bar {
    background: #111111;
    border-radius: 12px;
    padding: 26px 32px;
    margin-bottom: 24px;
    border: 1px solid #111111;
}
.header-bar h1 {
    font-size: 1.75rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
    color: #ffffff !important;
    letter-spacing: -0.02em;
}
.header-bar p {
    font-size: 0.95rem !important;
    margin: 6px 0 0 !important;
    color: #b8b8b8 !important;
}

/* ── Section label ── */
.sec-label {
    font-size: 0.72rem;
    font-weight: 700;
    color: #666666;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 8px;
}

/* ── Result box ── */
.result-box {
    background: #fafafa;
    border: 2px solid #111111;
    border-radius: 10px;
    padding: 24px 28px;
    margin-top: 18px;
}
.result-label {
    font-size: 0.72rem;
    font-weight: 700;
    color: #666666;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 8px;
}
.result-text {
    font-size: 1.75rem;
    font-weight: 700;
    color: #111111;
    margin: 0;
    line-height: 1.3;
    letter-spacing: -0.01em;
}

/* ── Metadata badges ── */
.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
}
.badge {
    display: inline-flex;
    align-items: center;
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 500;
    border: 1px solid #dcdcdc;
    background: #ffffff;
    color: #222222;
}
.badge strong {
    font-weight: 600;
    margin-right: 4px;
    color: #666666;
}

/* ── Primary & Secondary Buttons ── */
.stButton > button[kind="primary"] {
    background: #111111 !important;
    color: #ffffff !important;
    border: 1px solid #111111 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    padding: 0.55rem 1.25rem !important;
    transition: background 0.15s ease, transform 0.1s ease !important;
}
.stButton > button[kind="primary"] p,
.stButton > button[kind="primary"] span {
    color: #ffffff !important;
}
.stButton > button[kind="primary"]:hover {
    background: #2b2b2b !important;
    border-color: #2b2b2b !important;
}

.stButton > button[kind="secondary"] {
    background: #ffffff !important;
    color: #111111 !important;
    border: 1px solid #d4d4d4 !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    font-size: 0.8rem !important;
    padding: 0.45rem 0.75rem !important;
    transition: all 0.15s ease !important;
}
.stButton > button[kind="secondary"] p,
.stButton > button[kind="secondary"] span {
    color: #111111 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem !important;
}
.stButton > button[kind="secondary"]:hover {
    background: #f3f3f3 !important;
    border-color: #111111 !important;
}

/* ── Text input ── */
.stTextInput > div > div > input {
    border: 1.5px solid #d0d0d0 !important;
    border-radius: 8px !important;
    font-size: 1rem !important;
    padding: 0.65rem 0.9rem !important;
    background: #ffffff !important;
    color: #111111 !important;
    font-family: 'JetBrains Mono', monospace !important;
}
.stTextInput > div > div > input::placeholder {
    color: #999999 !important;
}
.stTextInput > div > div > input:focus {
    border-color: #111111 !important;
    box-shadow: 0 0 0 2px rgba(17, 17, 17, 0.08) !important;
}

/* ── Inline code in markdown (grammar guide) ── */
code {
    background: #f2f2f2 !important;
    color: #111111 !important;
    border: 1px solid #e0e0e0 !important;
    border-radius: 4px !important;
    padding: 2px 6px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.82em !important;
}

/* ── Grammar table ── */
.grammar-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.86rem;
    margin-bottom: 12px;
}
.grammar-table th {
    text-align: left;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #666666;
    border-bottom: 1.5px solid #e0e0e0;
    padding: 6px 8px 8px 0;
}
.grammar-table td {
    padding: 8px 8px 8px 0;
    border-bottom: 1px solid #f0f0f0;
    color: #222222;
}

/* ── Metrics ── */
div[data-testid="metric-container"] {
    background: #fafafa;
    border: 1px solid #e2e2e2;
    border-radius: 10px;
    padding: 16px 20px;
}
</style>
""", unsafe_allow_html=True)

# ── Examples ──────────────────────────────────────────────────────────────────
EXAMPLES = [
    "I SCHOOL GO",
    "YESTERDAY I SCHOOL GO",
    "TOMORROW I SCHOOL GO",
    "HE FOOD EAT",
    "SHE BOOK READ",
    "YOU LIVE WHERE",
    "HE SCHOOL GO NEG",
    "SHE HAPPY",
]

EN_EXAMPLES = [
    "When is your semester examination?",
    "I went to school yesterday.",
    "I will go to school tomorrow.",
    "He does not go to school.",
    "Where do you live?",
    "She reads a book.",
    "He eats food.",
    "She is happy.",
]

# ── Cached resources ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_rule_translator():
    return RuleBasedTranslator()

@st.cache_resource(show_spinner=False)
def get_en_to_gloss_translator():
    from src.english_to_gloss import EnglishToGlossTranslator
    return EnglishToGlossTranslator()

@st.cache_resource(show_spinner=False)
def get_model_translator(model_key):
    from src.model_translator import ModelTranslator
    return ModelTranslator(model_key)

@st.cache_resource(show_spinner=False)
def get_prompt_translator():
    from src.prompt_translator import PromptTranslator
    return PromptTranslator()

@st.cache_data
def load_dataset_cached():
    path = os.path.join(ROOT, "data", "isl_dataset.csv")
    rows = []
    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
    except FileNotFoundError:
        pass
    return rows

# ── Session state init ────────────────────────────────────────────────────────
if "gloss_value"    not in st.session_state: st.session_state["gloss_value"]    = ""
if "last_result"    not in st.session_state: st.session_state["last_result"]    = None
if "auto_translate" not in st.session_state: st.session_state["auto_translate"] = False

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🤟 ISL Translator")
    st.caption("Indian Sign Language → English")
    st.divider()

    page = st.radio(
        "Navigate",
        ["Translate", "Dataset", "Evaluate", "About"],
        label_visibility="collapsed",
    )
    st.divider()

    st.markdown("**Direction**")
    direction = st.radio(
        "Direction",
        ["ISL Gloss → English", "English → ISL Gloss"],
        label_visibility="collapsed",
    )
    st.divider()

    st.markdown("**Translation Approach**")
    if direction == "ISL Gloss → English":
        approach = st.selectbox(
            "Approach",
            ["Rule-Based", "mT5 (Fine-tuned)", "Flan-T5 (Fine-tuned)", "Prompt-Based"],
            label_visibility="collapsed",
        )
    else:
        approach = st.selectbox(
            "Approach",
            ["Rule-Based (English → ISL)", "Flan-T5 (Fine-tuned, English → ISL)", "mT5 (Fine-tuned, English → ISL)"],
            label_visibility="collapsed",
        )
    st.divider()
    st.caption(
        "Phase 3 · ISL AI Translator\n\n"
        "Bidirectional ISL Gloss ↔ English translation."
    )

# ── Helper ────────────────────────────────────────────────────────────────────
def run_translation(text_in: str, approach: str, direction: str) -> dict:
    if direction == "English → ISL Gloss":
        if approach.startswith("Flan-T5"):
            return get_model_translator("flan_t5_en2gloss").translate(text_in)
        if approach.startswith("mT5"):
            return get_model_translator("mt5_en2gloss").translate(text_in)
        return get_en_to_gloss_translator().translate(text_in)
    if approach == "Rule-Based":
        return get_rule_translator().translate(text_in)
    elif approach == "mT5 (Fine-tuned)":
        return get_model_translator("mt5").translate(text_in)
    elif approach == "Flan-T5 (Fine-tuned)":
        return get_model_translator("flan_t5").translate(text_in)
    else:
        return get_prompt_translator().translate(text_in)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: TRANSLATE
# ═══════════════════════════════════════════════════════════════════════════════
if page == "Translate":

    is_en2gloss = (direction == "English → ISL Gloss")
    banner_title = "🤟 English-to-ISL Gloss Translator" if is_en2gloss else "🤟 ISL Gloss-to-English Translator"
    banner_sub = (
        "Enter a natural English sentence to generate an ISL gloss sequence."
        if is_en2gloss
        else "Enter an Indian Sign Language gloss sequence to get a natural English sentence."
    )
    st.markdown(f"""
    <div class="header-bar">
        <h1>{banner_title}</h1>
        <p>{banner_sub}</p>
    </div>
    """, unsafe_allow_html=True)

    col_main, col_right = st.columns([1.45, 1], gap="large")

    with col_main:
        with st.container(border=True):
            input_lbl = "English Sentence" if is_en2gloss else "ISL Gloss Sequence"
            input_ph  = "e.g. When is your semester examination?" if is_en2gloss else "e.g. YESTERDAY I SCHOOL GO"
            st.markdown(f'<div class="sec-label">{input_lbl}</div>', unsafe_allow_html=True)
            gloss_input = st.text_input(
                "gloss",
                value=st.session_state["gloss_value"],
                placeholder=input_ph,
                label_visibility="collapsed",
            )

            col_btn, col_clr, _ = st.columns([1.3, 0.9, 2])
            with col_btn:
                translate_btn = st.button("Translate →", type="primary", use_container_width=True)
            with col_clr:
                clear_btn = st.button("Clear", type="secondary", use_container_width=True)

            if clear_btn:
                st.session_state["gloss_value"] = ""
                st.session_state["last_result"] = None
                st.session_state["auto_translate"] = False
                st.rerun()

            # Trigger translation
            should_translate = translate_btn or st.session_state.get("auto_translate", False)
            if should_translate:
                st.session_state["auto_translate"] = False
                active = gloss_input.strip() or st.session_state["gloss_value"].strip()
                if active:
                    st.session_state["gloss_value"] = active
                    with st.spinner("Translating..."):
                        t0     = time.time()
                        result = run_translation(active, approach, direction)
                        elapsed = round((time.time() - t0) * 1000, 1)
                    result["_elapsed"] = elapsed
                    result["_gloss"]   = active
                    result["_dir"]     = direction
                    st.session_state["last_result"] = result
                else:
                    st.warning("Please enter text to translate.")

            # Show result
            result = st.session_state.get("last_result")
            if result:
                translation = result.get("translation", "—")
                tense       = result.get("tense", "—")
                sent_type   = result.get("sentence_type", "—")
                model_used  = result.get("model", approach.lower())
                elapsed     = result.get("_elapsed", "—")
                res_lbl     = "ISL Gloss Output" if result.get("_dir") == "English → ISL Gloss" else "English Translation"

                st.markdown(f"""
                <div class="result-box">
                    <div class="result-label">{res_lbl}</div>
                    <p class="result-text">{translation}</p>
                </div>
                <div class="badge-row">
                    <span class="badge"><strong>Tense</strong> {tense}</span>
                    <span class="badge"><strong>Type</strong> {sent_type}</span>
                    <span class="badge"><strong>Model</strong> {model_used}</span>
                    <span class="badge"><strong>Speed</strong> {elapsed} ms</span>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="sec-label">Quick Examples — Click to Translate</div>', unsafe_allow_html=True)
        active_examples = EN_EXAMPLES if is_en2gloss else EXAMPLES
        btn_cols = st.columns(2)
        for i, ex in enumerate(active_examples):
            if btn_cols[i % 2].button(ex, key=f"ex_{direction}_{i}", type="secondary", use_container_width=True):
                st.session_state["gloss_value"]    = ex
                st.session_state["auto_translate"] = True
                st.rerun()

    with col_right:
        with st.container(border=True):
            st.markdown("#### ISL Grammar Quick Guide")
            st.markdown("""
<table class="grammar-table">
  <thead>
    <tr><th>Pattern</th><th>Meaning</th></tr>
  </thead>
  <tbody>
    <tr><td><code>SUBJECT OBJECT VERB</code></td><td>SOV word order</td></tr>
    <tr><td><code>YESTERDAY ...</code></td><td>Past tense</td></tr>
    <tr><td><code>TODAY ...</code></td><td>Present tense</td></tr>
    <tr><td><code>TOMORROW ...</code></td><td>Future tense</td></tr>
    <tr><td><code>... NEG</code></td><td>Negation</td></tr>
    <tr><td><code>... WHERE / WHAT</code></td><td>Question</td></tr>
  </tbody>
</table>
""", unsafe_allow_html=True)

            st.markdown("**Sample Translations**")
            for g, e in [
                ("I SCHOOL GO", "I go to school."),
                ("YESTERDAY I SCHOOL GO", "I went to school yesterday."),
                ("HE SCHOOL GO NEG", "He does not go to school."),
                ("YOU LIVE WHERE", "Where do you live?"),
            ]:
                st.markdown(f"- `{g}` → *{e}*")

            st.divider()
            st.caption("Tip: Gloss tokens are UPPERCASE. Add NEG at the end for negation.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DATASET
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Dataset":

    st.markdown("""
    <div class="header-bar">
        <h1>📚 Dataset Explorer</h1>
        <p>Browse all ISL gloss–English parallel pairs in the training dataset.</p>
    </div>
    """, unsafe_allow_html=True)

    dataset = load_dataset_cached()
    if not dataset:
        st.error("Dataset not found. Make sure data/isl_dataset.csv exists.")
        st.stop()

    import pandas as pd
    df = pd.DataFrame(dataset)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Pairs",  len(df))
    c2.metric("Past Tense",   int((df["tense"] == "past").sum()))
    c3.metric("Future Tense", int((df["tense"] == "future").sum()))
    c4.metric("Questions",    int((df["sentence_type"] == "question").sum()))

    st.markdown("<br>", unsafe_allow_html=True)

    fc1, fc2, fc3 = st.columns(3)
    tense_f  = fc1.selectbox("Tense",  ["All", "present", "past", "future"])
    type_f   = fc2.selectbox("Type",   ["All", "statement", "question", "negative"])
    search_f = fc3.text_input("Search", "", placeholder="Filter by gloss or English...")

    filtered = df.copy()
    if tense_f  != "All": filtered = filtered[filtered["tense"] == tense_f]
    if type_f   != "All": filtered = filtered[filtered["sentence_type"] == type_f]
    if search_f:
        mask = (
            filtered["gloss"].str.contains(search_f, case=False, na=False) |
            filtered["english"].str.contains(search_f, case=False, na=False)
        )
        filtered = filtered[mask]

    st.caption(f"Showing {len(filtered)} of {len(df)} pairs")
    st.dataframe(
        filtered.reset_index(drop=True),
        use_container_width=True,
        height=480,
        column_config={
            "gloss":         st.column_config.TextColumn("ISL Gloss", width="medium"),
            "english":       st.column_config.TextColumn("English",   width="medium"),
            "tense":         st.column_config.TextColumn("Tense",     width="small"),
            "sentence_type": st.column_config.TextColumn("Type",      width="small"),
        },
    )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: EVALUATE
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Evaluate":

    st.markdown("""
    <div class="header-bar">
        <h1>📊 Model Evaluation</h1>
        <p>Run BLEU and chrF scoring on any translation approach.</p>
    </div>
    """, unsafe_allow_html=True)

    dataset = load_dataset_cached()
    if not dataset:
        st.error("Dataset not found.")
        st.stop()

    import pandas as pd
    df      = pd.DataFrame(dataset)
    n_test  = st.slider("Number of examples", 5, len(df), min(20, len(df)))
    test_subset = df.sample(n=n_test, random_state=42).to_dict("records")

    if st.button("Run Evaluation →", type="primary"):
        approach_map = {
            "Rule-Based":                         "rule_based",
            "mT5 (Fine-tuned)":                   "mt5",
            "Flan-T5 (Fine-tuned)":               "flan_t5",
            "Prompt-Based":                       "prompt",
            "Rule-Based (English → ISL)":         "en_to_gloss",
            "Flan-T5 (Fine-tuned, English → ISL)": "flan_t5_en2gloss",
            "mT5 (Fine-tuned, English → ISL)":    "mt5_en2gloss",
        }
        with st.spinner("Evaluating…"):
            from evaluation.evaluate import evaluate_approach
            result = evaluate_approach(approach_map[approach], test_subset)

        c1, c2, c3 = st.columns(3)
        c1.metric("BLEU",     f"{result['bleu']}")
        c2.metric("chrF",     f"{result['chrf']}")
        c3.metric("Avg Time", f"{result['avg_inference_ms']} ms")

        st.markdown("**Per-example Results**")
        st.dataframe(pd.DataFrame(result["details"]), use_container_width=True, height=400)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: ABOUT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "About":

    st.markdown("""
    <div class="header-bar">
        <h1>ℹ️ About This Project</h1>
        <p>Phase 3 — AI-based Indian Sign Language Translator for school children.</p>
    </div>
    """, unsafe_allow_html=True)

    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        with st.container(border=True):
            st.markdown("#### Project Goal")
            st.write(
                "Convert recognized ISL gloss sequences into grammatically correct, "
                "natural English sentences suitable for school children."
            )
            st.markdown("#### Architecture")
            st.code("""ISL Gloss Sequence
      ↓
Text Preprocessing
      ↓
Linguistic Feature Identification
      ↓
Translation Model
(mT5 / Flan-T5 / Rules / Prompt)
      ↓
Natural English Sentence""", language="text")

            st.markdown("#### ISL Grammar Features Handled")
            st.markdown("""
- SOV → SVO word-order reordering
- Tense via `YESTERDAY` / `TODAY` / `TOMORROW`
- Negation via `NEG` marker
- WH-questions (`WHERE`, `WHAT`, `WHO`)
- Subject–verb agreement & conjugation
- Article & preposition insertion
            """)

    with col_b:
        with st.container(border=True):
            st.markdown("#### Approaches Compared")
            st.markdown("""
| Approach | Description |
|---|---|
| Rule-Based | Linguistic rules, no training needed |
| mT5 Fine-tuned | Multilingual T5 on ISL pairs |
| Flan-T5 Fine-tuned | Instruction-tuned T5 |
| Prompt-Based | Few-shot prompting |
            """)
            st.markdown("#### Evaluation Metrics")
            st.markdown("""
- BLEU score
- chrF score
- Grammatical correctness
- Semantic preservation
- Inference time
            """)
            st.markdown("#### Three Project Phases")
            st.markdown("""
1. **Phase 1** — Alphabet & number recognition
2. **Phase 2** — Word/sign recognition → glosses
3. **Phase 3** — Glosses → English *(this module)*
            """)
