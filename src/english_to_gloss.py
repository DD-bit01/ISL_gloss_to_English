"""
Rule-Based English-to-ISL-Gloss Translator
==========================================
Converts natural English sentences into ISL-style gloss sequences:
  - Handles vocatives (Ma'am, Sir, Please) without breaking subject detection
  - General morphological verb lemmatizer (-ing, -ed, -s/-es/-ies + irregulars)
  - Syntactic -ing verb detection after BE auxiliaries (e.g., "is beating" -> BEAT)
  - Strips English articles (a, an, the), copula/auxiliaries (is, am, are, do, does, did, will),
    and functional prepositions (to, at, in, on)
  - Moves temporal markers (YESTERDAY, TODAY, TOMORROW) to sentence-initial position
  - Converts negation (not, don't, doesn't, didn't) to clause-final NEG
  - Moves WH-words (WHERE, WHAT, WHO, WHEN, WHY, HOW) to clause-final position
  - Reorders English SVO -> ISL SOV

Examples:
  "When is your semester examination?" -> "YOUR SEMESTER EXAM WHEN"
  "ma'am he is beating me"             -> "MAAM HE ME BEAT"
"""

import os
import re
import sys
from typing import List, Set

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rule_based_translator import (
    VERB_CONJUGATIONS,
    PAST_TO_BASE,
    WH_WORDS,
    PAST_MARKERS,
    FUTURE_MARKERS,
    PRESENT_MARKERS,
)

# Build reverse lookup from any conjugated present/3rd-person/past form -> base verb
INFLECTED_TO_BASE = dict(PAST_TO_BASE)
for base, forms in VERB_CONJUGATIONS.items():
    for subj, form in forms.items():
        INFLECTED_TO_BASE[form.upper()] = base

# Common irregular -ing / -ed forms beyond regular stripping
IRREGULAR_LEMMA = {
    "BEATING": "BEAT",
    "BEATEN": "BEAT",
    "HITTING": "HIT",
    "RUNNING": "RUN",
    "SITTING": "SIT",
    "GETTING": "GET",
    "CUTTING": "CUT",
    "STOPPING": "STOP",
    "WRITING": "WRITE",
    "TAKING": "TAKE",
    "MAKING": "MAKE",
    "COMING": "COME",
    "GIVING": "GIVE",
    "HAVING": "HAVE",
    "DOING": "DO",
    "GOING": "GO",
    "SEEING": "SEE",
    "TEASING": "TEASE",
    "SHARING": "SHARE",
    "RAISING": "RAISE",
    "COMPLETING": "COMPLETE",
    "PRACTICING": "PRACTICE",
    "PREPARING": "PREPARE",
    "SOLVING": "SOLVE",
    "RECYCLING": "RECYCLE",
    "CARRYING": "CARRY",
    "STUDYING": "STUDY",
    "COPYING": "COPY",
    "CRYING": "CRY",
    "BULLYING": "BULLY",
    "LYING": "LIE",
    "TYING": "TIE",
    "DYING": "DIE",
    "SLAPPING": "SLAP",
    "DROPPING": "DROP",
    "FORGETTING": "FORGET",
    "FEELING": "FEEL",
    "FOUGHT": "FIGHT",
    "FIGHTING": "FIGHT",
    "SHOUTING": "SHOUT",
    "COMPLAINING": "COMPLAIN",
    "SCOLDING": "SCOLD",
    "CHEATING": "CHEAT",
    "KICKING": "KICK",
}
INFLECTED_TO_BASE.update(IRREGULAR_LEMMA)

# Common English-to-ISL lexical normalizations
LEXICAL_MAP = {
    "MA'AM": "MAAM",
    "MAAM": "MAAM",
    "MADAM": "MAAM",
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
    "WORDS": "WORD",
    "MARKS": "MARK",
    "GRADES": "GRADE",
    "NOTES": "NOTE",
    "NOTEBOOKS": "NOTEBOOK",
    "CLASSES": "CLASS",
    "OLD": "",
}

# Words to drop because ISL omits them as separate glosses
STOP_WORDS = {
    "A", "AN", "THE",
    "AM", "IS", "ARE", "WAS", "WERE", "BE", "BEEN", "BEING",
    "DO", "DOES", "DID",
    "WILL", "SHALL", "WOULD", "COULD", "SHOULD", "CAN", "MAY", "MIGHT",
    "TO", "AT", "IN", "ON", "FOR", "OF", "WITH", "BY", "FROM", "INTO",
}

BE_AUXILIARIES = {"AM", "IS", "ARE", "WAS", "WERE"}
VOCATIVES = {"MAAM", "SIR", "PLEASE"}

NEG_TOKENS = {
    "NOT", "NO", "NEVER", "DON'T", "DOESN'T", "DIDN'T", "WON'T",
    "ISN'T", "AREN'T", "WASN'T", "WEREN'T", "CAN'T", "CANNOT",
}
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
    "CANNOT": "CAN NOT",
    "I'M": "I AM",
    "HE'S": "HE IS",
    "SHE'S": "SHE IS",
    "IT'S": "IT IS",
    "YOU'RE": "YOU ARE",
    "WE'RE": "WE ARE",
    "THEY'RE": "THEY ARE",
    "MA'AM": "MAAM",
}

SUBJECT_PRONOUNS = {"I", "HE", "SHE", "YOU", "WE", "THEY", "IT"}
OBJECT_PRONOUNS = {"ME", "HIM", "HER", "US", "THEM"}


def lemmatize_verb_token(token: str, force_verb: bool = False) -> tuple[str, bool]:
    """
    Attempt to lemmatize an English verb token to its base gloss form.
    Returns (base_form, is_verb).
    If force_verb=True (e.g., preceded by IS/AM/ARE/WAS/WERE + -ing),
    unknown -ing stems are still lemmatized cleanly.
    """
    up = token.upper()
    if up in INFLECTED_TO_BASE:
        return INFLECTED_TO_BASE[up], True
    if up in VERB_CONJUGATIONS:
        return up, True

    # Handle -ING forms
    if up.endswith("ING") and len(up) > 4:
        stem = up[:-3]
        # Doubled final consonant: HITTING -> HIT, SLAPPING -> SLAP
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            cand = stem[:-1]
            if cand in VERB_CONJUGATIONS or force_verb:
                return cand, True
        # Silent-e restoration: WRITING -> WRITE, TEASING -> TEASE
        if (stem + "E") in VERB_CONJUGATIONS:
            return stem + "E", True
        # Regular -ING: BEATING -> BEAT, CRYING -> CRY
        if stem in VERB_CONJUGATIONS or force_verb:
            return stem, True

    # Handle -ED forms
    if up.endswith("IED") and len(up) > 4:
        cand = up[:-3] + "Y"
        if cand in VERB_CONJUGATIONS or force_verb:
            return cand, True
    if up.endswith("ED") and len(up) > 3:
        stem = up[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2] and (stem[:-1] in VERB_CONJUGATIONS or force_verb):
            return stem[:-1], True
        if (stem + "E") in VERB_CONJUGATIONS:
            return stem + "E", True
        if stem in VERB_CONJUGATIONS or force_verb:
            return stem, True

    # Handle -S / -ES / -IES 3rd-person singular forms
    if up.endswith("IES") and len(up) > 4:
        cand = up[:-3] + "Y"
        if cand in VERB_CONJUGATIONS:
            return cand, True
    if up.endswith("ES") and len(up) > 3 and up[:-2] in VERB_CONJUGATIONS:
        return up[:-2], True
    if up.endswith("S") and len(up) > 2 and up[:-1] in VERB_CONJUGATIONS:
        return up[:-1], True

    return up, False


class EnglishToGlossTranslator:
    """Translates natural English sentences into ISL gloss sequences."""

    def translate(self, english_input: str) -> dict:
        raw = english_input.strip()
        if not raw:
            return {
                "translation": "",
                "tense": "present",
                "sentence_type": "statement",
                "model": "rule-based (en->gloss)",
            }

        has_qmark = raw.endswith("?")

        # Expand contractions & normalize MA'AM -> MAAM before stripping punctuation
        text = raw.upper()
        for c, exp in CONTRACTION_NEG.items():
            text = re.sub(rf"(?<!\w){re.escape(c)}(?!\w)", exp, text)

        text = re.sub(r"[^\w\s']", " ", text)
        tokens = [t.strip("'") for t in text.split() if t.strip("'")]

        # Detect tense
        tense = "present"
        if any(t in PAST_MARKERS for t in tokens) or any(
            t in {"DID", "WAS", "WERE"} or t in PAST_TO_BASE for t in tokens
        ):
            tense = "past"
        elif any(t in FUTURE_MARKERS or t in {"WILL", "SHALL"} for t in tokens):
            tense = "future"

        negative = any(t in NEG_TOKENS for t in tokens)

        wh_tokens: List[str] = []
        for t in tokens:
            if t in WH_WORDS and t not in wh_tokens:
                wh_tokens.append(t)

        sent_type = "question" if (wh_tokens or has_qmark) else ("negative" if negative else "statement")

        # Separate time markers, vocatives, and core words
        time_tokens: List[str] = []
        vocative_tokens: List[str] = []
        core_raw: List[str] = []

        for t in tokens:
            if t in (PAST_MARKERS | FUTURE_MARKERS | PRESENT_MARKERS):
                time_tokens.append(t)
            elif t in VOCATIVES and not core_raw:
                vocative_tokens.append(t)
            elif t in WH_WORDS or t in NEG_TOKENS:
                continue
            else:
                core_raw.append(t)

        # Track tokens immediately following BE auxiliaries (to identify progressive verbs like "is beating")
        filtered: List[tuple[str, bool]] = []
        prev_was_be = False
        for i, t in enumerate(core_raw):
            if t in BE_AUXILIARIES:
                prev_was_be = True
                continue
            if t in {"DO", "DOES", "DID"}:
                rest = core_raw[i + 1:]
                has_later_verb = any(lemmatize_verb_token(r)[1] and r not in {"DO", "DOES", "DID"} for r in rest)
                if not has_later_verb and rest:
                    filtered.append(("DO", False))
                prev_was_be = False
                continue
            if t in {"HAVE", "HAS", "HAD"}:
                filtered.append(("HAVE", False))
                prev_was_be = False
                continue
            if t in STOP_WORDS:
                continue
            is_prog = prev_was_be and t.endswith("ING")
            filtered.append((t, is_prog))
            prev_was_be = False

        # Map lexical items and lemmatize verbs
        mapped: List[tuple[str, bool]] = []
        for t, is_prog in filtered:
            if t in LEXICAL_MAP:
                rep = LEXICAL_MAP[t]
                if rep:
                    mapped.append((rep, False))
            else:
                lemma, is_v = lemmatize_verb_token(t, force_verb=is_prog)
                mapped.append((lemma, is_v))

        # Reorder SVO -> SOV: [VOCATIVE] + [TIME] + [SUBJECT] + [OBJECTS] + [VERB] + [WH] + [NEG]
        subject_tokens: List[str] = []
        verb_tokens: List[str] = []
        object_tokens: List[str] = []

        for t, is_v in mapped:
            if not subject_tokens and t in SUBJECT_PRONOUNS and not verb_tokens and not object_tokens:
                subject_tokens.append(t)
            elif not verb_tokens and is_v and t not in OBJECT_PRONOUNS:
                verb_tokens.append(t)
            else:
                object_tokens.append(t)

        gloss_parts = vocative_tokens + time_tokens + subject_tokens + object_tokens + verb_tokens + wh_tokens
        if negative:
            gloss_parts.append("NEG")

        gloss_str = " ".join(gloss_parts) if gloss_parts else " ".join(t for t, _ in mapped)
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
        "ma'am he is beating me",
        "sir she is crying",
        "please he is pushing me in the line",
        "they are shouting loudly",
        "I go to school.",
        "I went to school yesterday.",
        "I will go to school tomorrow.",
        "He does not go to school.",
        "Where do you live?",
        "I did that yesterday.",
    ]
    for s in tests:
        r = t.translate(s)
        print(f"  English: {s}")
        print(f"  Gloss  : {r['translation']}  [{r['tense']} | {r['sentence_type']}]")
        print("-" * 55)
