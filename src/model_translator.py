"""
Model-Based ISL Gloss-to-English Translator
============================================
Wraps fine-tuned mT5 or Flan-T5 models for inference.
Falls back to rule-based translator if model is not available.
"""

import os
import sys
import time
from typing import Optional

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


class ModelTranslator:
    """
    Loads a fine-tuned seq2seq model and runs inference.
    If the model directory is not found, falls back to the rule-based translator.
    """

    def __init__(self, model_key: str = "mt5"):
        self.model_key = model_key
        self.model = None
        self.tokenizer = None
        self.loaded = False
        self.fallback = None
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
            from src.rule_based_translator import RuleBasedTranslator
            self.fallback = RuleBasedTranslator()

    def translate(self, gloss_input: str, max_new_tokens: int = 64) -> dict:
        start = time.time()

        if not self.loaded or self.fallback:
            result = (self.fallback or self._rule_fallback()).translate(gloss_input)
            result["model"] = "rule-based (fallback)"
            result["inference_time_ms"] = round((time.time() - start) * 1000, 2)
            return result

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
        translation = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        elapsed = round((time.time() - start) * 1000, 2)

        return {
            "translation": translation,
            "model": self.model_key,
            "inference_time_ms": elapsed,
        }

    def _rule_fallback(self):
        if MODEL_CONFIG[self.model_key].get("direction") == "en2gloss":
            from src.english_to_gloss import EnglishToGlossTranslator
            return EnglishToGlossTranslator()
        from src.rule_based_translator import RuleBasedTranslator
        return RuleBasedTranslator()


if __name__ == "__main__":
    for key in ["mt5", "flan_t5"]:
        print(f"\n--- {key.upper()} ---")
        t = ModelTranslator(key)
        for gloss in ["YESTERDAY I SCHOOL GO", "HE FOOD EAT", "SHE BOOK READ"]:
            r = t.translate(gloss)
            print(f"  {gloss!r} → {r['translation']!r}  [{r.get('inference_time_ms', 'N/A')} ms]")
