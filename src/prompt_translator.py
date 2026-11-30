"""
Prompt-Based ISL Gloss-to-English Translator
=============================================
Uses an instruction-tuned LLM (via Hugging Face or local fallback) with
a carefully designed few-shot prompt to translate ISL glosses.

If no API key / large model is available, falls back to rule-based translator.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FEW_SHOT_PROMPT = """You are an expert Indian Sign Language (ISL) interpreter.
Your task is to translate ISL gloss sequences into natural, grammatically correct English sentences suitable for school children.

Rules:
- ISL often uses Subject-Object-Verb (SOV) order; reorder to Subject-Verb-Object (SVO) in English.
- Use tense indicated by YESTERDAY (past), TODAY (present), TOMORROW (future).
- NEG means negation (e.g., "does not").
- WH-words (WHERE, WHAT, WHO) indicate questions.
- Add missing articles (a, an, the), prepositions (to, at), and auxiliary verbs (is, am, are) as needed.
- Do NOT invent information not in the gloss.
- Keep output simple and suitable for school children.

Examples:
Gloss: I SCHOOL GO
English: I go to school.

Gloss: YESTERDAY I SCHOOL GO
English: I went to school yesterday.

Gloss: TOMORROW I SCHOOL GO
English: I will go to school tomorrow.

Gloss: HE FOOD EAT
English: He eats food.

Gloss: SHE BOOK READ
English: She reads a book.

Gloss: YOU LIVE WHERE
English: Where do you live?

Gloss: HE SCHOOL GO NEG
English: He does not go to school.

Gloss: SHE HAPPY
English: She is happy.

Now translate:
Gloss: {gloss}
English:"""


class PromptTranslator:
    """
    Wraps a prompt-based translation approach.
    Attempts to use a local Flan-T5 model with the few-shot prompt.
    Falls back to rule-based if model unavailable.
    """

    def __init__(self, model_name: str = "google/flan-t5-base"):
        self.model_name = model_name
        self.pipeline = None
        self.fallback = None
        self._load()

    def _load(self):
        try:
            from transformers import pipeline as hf_pipeline
            self.pipeline = hf_pipeline(
                "text2text-generation",
                model=self.model_name,
                max_new_tokens=64,
            )
            print(f"[PromptTranslator] Loaded pipeline: {self.model_name}")
        except Exception as e:
            print(f"[PromptTranslator] Could not load '{self.model_name}': {e}")
            print("[PromptTranslator] Using rule-based fallback.")
            from src.rule_based_translator import RuleBasedTranslator
            self.fallback = RuleBasedTranslator()

    def translate(self, gloss_input: str) -> dict:
        gloss = gloss_input.strip().upper()

        if self.fallback:
            result = self.fallback.translate(gloss)
            result["model"] = "rule-based (prompt fallback)"
            return result

        prompt = FEW_SHOT_PROMPT.format(gloss=gloss)
        try:
            output = self.pipeline(prompt, max_new_tokens=64, num_beams=4)[0]["generated_text"]
            # Clean up output
            output = output.strip().split("\n")[0].strip()
            return {
                "translation": output,
                "model": f"prompt/{self.model_name}",
                "gloss": gloss,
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
