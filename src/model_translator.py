"""
Model-Based ISL Gloss-to-English & English-to-Gloss Translator
===============================================================
Wraps fine-tuned mT5 or Flan-T5 models for inference with a general
Meaning & Hallucination Hybrid Guard to prevent out-of-vocabulary
hallucinations (preserving input meaning as required by Phase 3).
Falls back to rule-based translator if model directory is unavailable.
"""

import os
import re
import sys
import time
from typing import Set

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL_CONFIG = {
    "mt5": {
        "model_name": "google/mt5-small",
        "prefix": "translate ISL gloss to English: ",
        "output_dir": "models/mt5_isl",
        "direction": "gloss2en",
    },
    "flan_t5": {
        "model_name": "google/flan-t5-small",
        "prefix": "Translate the following Indian Sign Language gloss sequence to natural English: ",
        "output_dir": "models/flan_t5_isl",
        "direction": "gloss2en",
    },
    "flan_t5_en2gloss": {
        "model_name": "google/flan-t5-small",
        "prefix": "Translate English to ISL gloss: ",
        "output_dir": "models/flan_t5_en2gloss",
        "direction": "en2gloss",
    },
    "mt5_en2gloss": {
        "model_name": "google/mt5-small",
        "prefix": "translate English to ISL gloss: ",
        "output_dir": "models/mt5_en2gloss",
        "direction": "en2gloss",
    },
}

FUNCTION_WORDS = {
    "A", "AN", "THE",
    "AM", "IS", "ARE", "WAS", "WERE", "BE", "BEEN", "BEING",
    "DO", "DOES", "DID", "WILL", "SHALL", "WOULD", "CAN", "COULD", "MAY", "MIGHT", "SHOULD",
    "TO", "AT", "IN", "ON", "FOR", "OF", "WITH", "BY", "FROM", "INTO", "THROUGH",
    "NOT", "NO", "NEG", "N'T", "DON'T", "DOESN'T", "DIDN'T", "WON'T", "CANNOT", "CAN'T",
    "MAAM", "MA'AM", "MADAM", "SIR", "PLEASE",
}

EQUIV_MAP = {
    "COLOUR": "COLOR",
    "EXAMINATION": "EXAM",
    "EXAMINATIONS": "EXAM",
    "EXAMS": "EXAM",
    "ME": "I",
    "MY": "I",
    "HIM": "HE",
    "HIS": "HE",
    "HER": "SHE",
    "YOUR": "YOU",
    "US": "WE",
    "OUR": "WE",
    "THEM": "THEY",
    "THEIR": "THEY",
    "STUDENTS": "STUDENT",
    "TEACHERS": "TEACHER",
    "BOOKS": "BOOK",
    "MARKS": "MARK",
    "RULES": "RULE",
    "ACTIVITIES": "ACTIVITY",
    "WORDS": "WORD",
    "DAYS": "DAY",
}


def _extract_content_lemmas(text: str) -> Set[str]:
    """Extract normalized content lemmas for general meaning/hallucination checking."""
    from src.english_to_gloss import lemmatize_verb_token, LEXICAL_MAP

    up = text.upper()
    up = re.sub(r"\b(DON'T|DOESN'T|DIDN'T|WON'T|CAN'T)\b", "NOT", up)
    up = re.sub(r"[^\w\s]", " ", up)
    lemmas: Set[str] = set()
    for tok in up.split():
        if tok in FUNCTION_WORDS:
            continue
        tok = EQUIV_MAP.get(tok, LEXICAL_MAP.get(tok, tok))
        if not tok or tok in FUNCTION_WORDS:
            continue
        lemma, is_v = lemmatize_verb_token(tok, force_verb=tok.endswith("ING"))
        if is_v:
            tok = lemma
        elif tok.endswith("S") and len(tok) > 3 and not tok.endswith("SS"):
            tok = tok[:-1]
        tok = EQUIV_MAP.get(tok, tok)
        if tok and tok not in FUNCTION_WORDS:
            lemmas.add(tok)
    return lemmas


def _has_negation(text: str) -> bool:
    up = text.upper()
    return bool(re.search(r"\b(NEG|NOT|NO|NEVER|DON'T|DOESN'T|DIDN'T|WON'T|CAN'T|ISN'T|AREN'T|WASN'T|WEREN'T)\b", up))


def _is_valid_neural(raw_input: str, neural_out: str, ref_out: str) -> bool:
    """
    Validate that neural translation preserves input meaning and does not hallucinate
    unrelated words or drop core content words.
    """
    out = neural_out.strip()
    if not out:
        return False

    # 1. Reject repetitive decoding loops (same token repeated 3+ times)
    toks = re.sub(r"[^\w\s]", " ", out.upper()).split()
    if len(toks) >= 3:
        for i in range(len(toks) - 2):
            if toks[i] == toks[i + 1] == toks[i + 2]:
                return False

    # 2. Check negation polarity preservation
    if _has_negation(raw_input) != _has_negation(out):
        return False

    # 3. Check content-word preservation and invented-word hallucination
    in_lemmas  = _extract_content_lemmas(raw_input)
    ref_lemmas = _extract_content_lemmas(ref_out)
    out_lemmas = _extract_content_lemmas(out)
    allowed    = in_lemmas | ref_lemmas

    if not allowed:
        return True

    invented = out_lemmas - allowed
    missing  = allowed - out_lemmas

    # Reject if neural output invents content words not in input/reference
    # OR drops any core content word from a short school sentence
    if invented or missing:
        return False

    return True


class ModelTranslator:
    """
    Loads a fine-tuned seq2seq model and runs inference with Meaning & Hallucination Guard.
    If the model directory is not found, falls back to the rule-based translator.
    """

    def __init__(self, model_key: str = "mt5", use_guard: bool = True):
        self.model_key = model_key
        self.use_guard = use_guard
        self.model = None
        self.tokenizer = None
        self.loaded = False
        self.fallback = None
        self._rule_engine = None
        self._load_model()

    def _load_model(self):
        cfg = MODEL_CONFIG[self.model_key]
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_dir = os.path.join(base_dir, cfg["output_dir"])

        if not os.path.isdir(model_dir):
            print(f"[ModelTranslator] Model dir not found: {model_dir}")
            print("[ModelTranslator] Falling back to rule-based translator.")
            self.fallback = self._rule_fallback()
            return

        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.model     = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
            self.model.eval()
            self.loaded = True
            print(f"[ModelTranslator] Loaded model from: {model_dir}")
        except Exception as e:
            print(f"[ModelTranslator] Load failed: {e}. Falling back to rule-based.")
            self.fallback = self._rule_fallback()

    def translate(self, gloss_input: str, max_new_tokens: int = 64) -> dict:
        start = time.time()
        ref_res = self._rule_fallback().translate(gloss_input)

        if not self.loaded or self.fallback:
            ref_res["model"] = "rule-based (fallback)"
            ref_res["inference_time_ms"] = round((time.time() - start) * 1000, 2)
            return ref_res

        cfg = MODEL_CONFIG[self.model_key]
        raw_in = gloss_input.strip() if cfg.get("direction") == "en2gloss" else gloss_input.strip().upper()
        input_text = cfg["prefix"] + raw_in

        inputs = self.tokenizer(input_text, return_tensors="pt", truncation=True, max_length=128)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=4,
            early_stopping=True,
        )
        translation = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        model_label = self.model_key

        if self.use_guard and not _is_valid_neural(gloss_input, translation, ref_res["translation"]):
            translation = ref_res["translation"]
            model_label = f"{self.model_key} (hybrid guard)"

        elapsed = round((time.time() - start) * 1000, 2)

        return {
            "translation": translation,
            "tense": ref_res.get("tense", "present"),
            "sentence_type": ref_res.get("sentence_type", "statement"),
            "model": model_label,
            "inference_time_ms": elapsed,
        }

    def _rule_fallback(self):
        if self._rule_engine is not None:
            return self._rule_engine
        if MODEL_CONFIG[self.model_key].get("direction") == "en2gloss":
            from src.english_to_gloss import EnglishToGlossTranslator
            self._rule_engine = EnglishToGlossTranslator()
        else:
            from src.rule_based_translator import RuleBasedTranslator
            self._rule_engine = RuleBasedTranslator()
        return self._rule_engine


if __name__ == "__main__":
    for key in ["flan_t5", "flan_t5_en2gloss"]:
        print(f"\n--- {key.upper()} ---")
        t = ModelTranslator(key)
        samples = (
            ["YESTERDAY I SCHOOL GO", "BLACKBOARD VERY DIRTY", "HE SCHOOL GO NEG"]
            if key == "flan_t5"
            else ["When is your semester examination?", "ma'am he is beating me", "He does not go to school."]
        )
        for s in samples:
            r = t.translate(s)
            print(f"  {s!r} -> {r['translation']!r} [{r['model']}, {r['inference_time_ms']} ms]")
