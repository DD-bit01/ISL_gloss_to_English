"""
Translate ISL gloss sequences from the command line.

Usage:
    python translate.py "YESTERDAY I SCHOOL GO"
    python translate.py "HE FOOD EAT" --approach rule_based
    python translate.py "SHE BOOK READ" --approach mt5
"""

import sys
import os
import argparse

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.rule_based_translator import RuleBasedTranslator


def main():
    parser = argparse.ArgumentParser(description="ISL Gloss-to-English Translator")
    parser.add_argument("gloss", nargs="?", help="ISL gloss string (quoted)")
    parser.add_argument("--approach", choices=["rule_based", "mt5", "flan_t5", "prompt", "en_to_gloss"],
                        default="rule_based")
    parser.add_argument("--demo", action="store_true", help="Run built-in demo examples")
    args = parser.parse_args()

    demo_glosses = [
        "I SCHOOL GO",
        "YESTERDAY I SCHOOL GO",
        "TOMORROW I SCHOOL GO",
        "HE FOOD EAT",
        "SHE BOOK READ",
        "YOU LIVE WHERE",
        "HE SCHOOL GO NEG",
        "SHE HAPPY",
    ]
    
    if args.approach == "rule_based":
        translator = RuleBasedTranslator()
        def translate(g):
            return translator.translate(g)
    elif args.approach == "en_to_gloss":
        from src.english_to_gloss import EnglishToGlossTranslator
        translator = EnglishToGlossTranslator()
        def translate(g):
            return translator.translate(g)
    elif args.approach in ("mt5", "flan_t5"):
        from src.model_translator import ModelTranslator
        translator = ModelTranslator(args.approach)
        def translate(g):
            return translator.translate(g)
    else:
        from src.prompt_translator import PromptTranslator
        translator = PromptTranslator()
        def translate(g):
            return translator.translate(g)

    print(f"\n{'='*55}")
    print(f"  ISL Gloss-to-English Translator  [{args.approach}]")
    print(f"{'='*55}")

    glosses = demo_glosses if args.demo else ([args.gloss] if args.gloss else demo_glosses)

    for g in glosses:
        result = translate(g)
        print(f"\n  Gloss  : {g}")
        print(f"  English: {result['translation']}")
        if "tense" in result:
            print(f"  Tense  : {result['tense']}  |  Type: {result.get('sentence_type','—')}")

    print(f"\n{'='*55}\n")


if __name__ == "__main__":
    main()
