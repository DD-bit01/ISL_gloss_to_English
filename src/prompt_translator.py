"""
Prompt-Based ISL Gloss-to-English Translator
=============================================
Uses an instruction-tuned seq2seq LLM (Flan-T5) with a carefully designed
few-shot prompt to translate ISL glosses without fine-tuning.

Falls back to rule-based translator if the model cannot be loaded.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FEW_SHOT_PROMPT = """You are an expert Indian Sign Language (ISL) interpreter.
Translate ISL gloss sequences into natural, grammatically correct English sentences suitable for school children.

Rules:
- ISL often uses Subject-Object-Verb (SOV) order; reorder to Subject-Verb-Object (SVO) in English.
- Use tense indicated by YESTERDAY (past), TODAY (present), TOMORROW (future).
- NEG means negation (e.g., "does not").
- WH-words (WHERE, WHAT, WHO) indicate questions.
- Add missing articles (a, an, the), prepositions (to, at), and auxiliary verbs (is, am, are) as needed.

Examples:
Gloss: I SCHOOL GO -> English: I go to school.
Gloss: YESTERDAY I SCHOOL GO -> English: I went to school yesterday.
Gloss: TOMORROW I SCHOOL GO -> English: I will go to school tomorrow.
Gloss: HE FOOD EAT -> English: He eats food.
Gloss: SHE BOOK READ -> English: She reads a book.
Gloss: YOU LIVE WHERE -> English: Where do you live?
Gloss: HE SCHOOL GO NEG -> English: He does not go to school.
Gloss: SHE HAPPY -> English: She is happy.

Translate:
Gloss: {gloss} -> English:"""


class PromptTranslator:
    """
    Wraps a prompt-based translation approach using AutoModelForSeq2SeqLM
    with a few-shot prompt. Falls back to rule-based if model unavailable.
    """

    def __init__(self, model_name: str = "google/flan-t5-small"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.fallback = None
        self._load()

    def _load(self):
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            self.model.eval()
            print(f"[PromptTranslator] Loaded model: {self.model_name}")
        except Exception as e:
            print(f"[PromptTranslator] Could not load '{self.model_name}': {e}")
            print("[PromptTranslator] Using rule-based fallback.")
            from src.rule_based_translator import RuleBasedTranslator
            self.fallback = RuleBasedTranslator()

    def translate(self, gloss_input: str) -> dict:
        t0 = time.time()
        gloss = gloss_input.strip().upper()

        if self.fallback:
            result = self.fallback.translate(gloss)
            result["model"] = "rule-based (prompt fallback)"
            return result

        prompt = FEW_SHOT_PROMPT.format(gloss=gloss)
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            outputs = self.model.generate(**inputs, max_new_tokens=64, num_beams=4, early_stopping=True)
            output = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            output = output.strip().split("\n")[0].strip()
            for pfx in ("English:", "Gloss:"):
                if output.startswith(pfx):
                    output = output[len(pfx):].strip()
            return {
                "translation": output,
                "model": f"prompt/{self.model_name}",
                "gloss": gloss,
                "inference_time_ms": round((time.time() - t0) * 1000, 2),
            }
        except Exception as e:
            from src.rule_based_translator import RuleBasedTranslator
            result = RuleBasedTranslator().translate(gloss)
            result["model"] = f"rule-based (error: {e})"
            return result


if __name__ == "__main__":
    t = PromptTranslator()
    tests = ["YESTERDAY I SCHOOL GO", "HE FOOD EAT", "SHE BOOK READ", "YOU LIVE WHERE"]
    for gloss in tests:
        r = t.translate(gloss)
        print(f"Gloss : {gloss}")
        print(f"Output: {r['translation']}")
        print(f"Model : {r.get('model', 'unknown')}\n")
