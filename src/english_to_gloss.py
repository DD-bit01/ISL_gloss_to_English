"""
Rule-Based English-to-ISL-Gloss Translator
==========================================
Converts natural English sentences into ISL-style gloss sequences:
  - Lemmatizes inflected verbs (went -> GO, eats -> EAT, reads -> READ)
  - Strips English articles (a, an, the), copula/auxiliaries (is, am, are, do, does, did, will),
    and functional prepositions (to, at, in, on)
  - Moves temporal markers (YESTERDAY, TODAY, TOMORROW) to sentence-initial position
  - Converts negation (not, don't, doesn't, didn't) to clause-final NEG
  - Moves WH-words (WHERE, WHAT, WHO, WHEN, WHY, HOW) to clause-final position
  - Reorders English SVO -> ISL SOV

Example:
  "When is your semester examination?" -> "YOUR SEMESTER EXAM WHEN"
"""

import os
import re
import sys
from typing import List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rule_based_translator import (
    VERB_CONJUGATIONS,
    PAST_TO_BASE,
    WH_WORDS,
    PAST_MARKERS,
    FUTURE_MARKERS,
    PRESENT_MARKERS,
)

# Build reverse lookup from any conjugated present/3rd-person form -> base verb
# e.g., GOES -> GO, EATS -> EAT, STUDIES -> STUDY
INFLECTED_TO_BASE = dict(PAST_TO_BASE)
for base, forms in VERB_CONJUGATIONS.items():
    for subj, form in forms.items():
        INFLECTED_TO_BASE[form.upper()] = base

# Common English-to-ISL lexical normalizations
LEXICAL_MAP = {
    "EXAMINATION": "EXAM",
    "EXAMINATIONS": "EXAM",
    "EXAMS": "EXAM",
    "SCHOOLS": "SCHOOL",
    "BOOKS": "BOOK",
    "FRUITS": "FRUIT",
    "APPLES": "APPLE",
    "FRIENDS": "FRIEND",
    "TEACHERS": "TEACHER",
    "STUDENTS": "STUDENT",
    "PENCILS": "PENCIL",
    "PENS": "PEN",
    "BALLS": "BALL",
    "GAMES": "GAME",
    "QUESTIONS": "QUESTION",
    "ANSWERS": "ANSWER",
    "DRAWINGS": "DRAWING",
    "SONGS": "SONG",
    "DAYS": "DAY",
    "YEARS": "YEAR",
    "OLD": "",
}

# Words to drop because ISL omits them as separate glosses
STOP_WORDS = {
    "A", "AN", "THE",
    "AM", "IS", "ARE", "WAS", "WERE", "BE", "BEEN", "BEING",
    "DO", "DOES", "DID",
    "WILL", "SHALL", "WOULD", "COULD", "SHOULD", "CAN", "MAY", "MIGHT",
    "TO", "AT", "IN", "ON", "FOR", "OF", "WITH", "BY",
}

NEG_TOKENS = {"NOT", "NO", "NEVER", "DON'T", "DOESN'T", "DIDN'T", "WON'T", "ISN'T", "AREN'T", "WASN'T", "WEREN'T", "CAN'T"}
CONTRACTION_NEG = {
    "DON'T": "DO NOT",
    "DOESN'T": "DOES NOT",
    "DIDN'T": "DID NOT",
    "WON'T": "WILL NOT",
    "ISN'T": "IS NOT",
    "AREN'T": "ARE NOT",
    "WASN'T": "WAS NOT",
    "WEREN'T": "WERE NOT",
    "CAN'T": "CAN NOT",
}

SUBJECT_PRONOUNS = {"I", "HE", "SHE", "YOU", "WE", "THEY", "IT"}
POSSESSIVE_TO_SUBJECT = {
    "MY": "I",
    "HIS": "HE",
    "HER": "SHE",
    "YOUR": "YOU",
    "OUR": "WE",
    "THEIR": "THEY",
}


class EnglishToGlossTranslator:
    """Translates natural English sentences into ISL gloss sequences."""

    def translate(self, english_input: str) -> dict:
        raw = english_input.strip()
        if not raw:
            return {"translation": "", "tense": "present", "sentence_type": "statement", "model": "rule-based (en->gloss)"}

        # Detect question mark before stripping punctuation
        has_qmark = raw.endswith("?")

        # Expand contractions like doesn't -> does not
        text = raw.upper()
        for c, exp in CONTRACTION_NEG.items():
            text = re.sub(rf"\b{re.escape(c)}\b", exp, text)

        # Remove punctuation
        text = re.sub(r"[^\w\s']", " ", text)
        tokens = [t.strip("'") for t in text.split() if t.strip("'")]

        # Detect tense
        tense = "present"
        time_tokens: List[str] = []
        if any(t in PAST_MARKERS for t in tokens) or any(t in {"DID", "WAS", "WERE"} or t in PAST_TO_BASE for t in tokens):
            tense = "past"
        elif any(t in FUTURE_MARKERS or t in {"WILL", "SHALL"} for t in tokens):
            tense = "future"

        # Detect negation
        negative = any(t in NEG_TOKENS for t in tokens)

        # Detect WH-word
        wh_tokens: List[str] = []
        for t in tokens:
            if t in WH_WORDS and t not in wh_tokens:
                wh_tokens.append(t)

        sent_type = "question" if (wh_tokens or has_qmark) else ("negative" if negative else "statement")

        # Extract temporal markers
        remaining: List[str] = []
        for t in tokens:
            if t in (PAST_MARKERS | FUTURE_MARKERS | PRESENT_MARKERS):
                time_tokens.append(t)
            elif t in WH_WORDS or t in NEG_TOKENS:
                continue
            else:
                remaining.append(t)

        # Preserve "DO" / "HAVE" when used as main content verb (no other verb after it)
        filtered: List[str] = []
        for i, t in enumerate(remaining):
            if t in {"DO", "DOES", "DID"}:
                # Check if followed by a non-stopword content verb
                rest = remaining[i + 1:]
                has_later_verb = any(
                    (INFLECTED_TO_BASE.get(r, r) in VERB_CONJUGATIONS and r not in {"DO", "DOES", "DID"})
                    for r in rest
                )
                if not has_later_verb and rest:
                    filtered.append("DO")
                continue
            if t in {"HAVE", "HAS", "HAD"}:
                filtered.append("HAVE")
                continue
            if t in STOP_WORDS:
                continue
            filtered.append(t)

        # Map lexical items and lemmatize verbs
        mapped: List[str] = []
        for t in filtered:
            if t in LEXICAL_MAP:
                rep = LEXICAL_MAP[t]
                if rep:
                    mapped.append(rep)
            elif t in INFLECTED_TO_BASE:
                mapped.append(INFLECTED_TO_BASE[t])
            else:
                mapped.append(t)

        # Separate Subject, Verb, and Objects/Modifiers for SVO -> SOV reordering
        subject_tokens: List[str] = []
        verb_tokens: List[str] = []
        object_tokens: List[str] = []

        for t in mapped:
            if not subject_tokens and t in SUBJECT_PRONOUNS and not verb_tokens and not object_tokens:
                subject_tokens.append(t)
            elif not verb_tokens and t in VERB_CONJUGATIONS:
                verb_tokens.append(t)
            else:
                object_tokens.append(t)

        # Assemble ISL Gloss: [TIME] + [SUBJECT] + [OBJECTS] + [VERB] + [WH] + [NEG]
        gloss_parts = time_tokens + subject_tokens + object_tokens + verb_tokens + wh_tokens
        if negative:
            gloss_parts.append("NEG")

        gloss_str = " ".join(gloss_parts) if gloss_parts else " ".join(mapped)
        return {
            "translation": gloss_str,
            "tense": tense,
            "sentence_type": sent_type,
            "model": "rule-based (en->gloss)",
            "glosses": gloss_str.split(),
        }


if __name__ == "__main__":
    t = EnglishToGlossTranslator()
    tests = [
        "When is your semester examination?",
        "I go to school.",
        "I went to school yesterday.",
        "I will go to school tomorrow.",
        "He eats food.",
        "She reads a book.",
        "Where do you live?",
        "He does not go to school.",
        "She is happy.",
        "I did that yesterday.",
    ]
    for s in tests:
        r = t.translate(s)
        print(f"  English: {s}")
        print(f"  Gloss  : {r['translation']}  [{r['tense']} | {r['sentence_type']}]")
        print("-" * 55)
