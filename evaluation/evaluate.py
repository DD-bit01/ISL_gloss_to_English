"""
Evaluation Script for ISL Gloss-to-English Translation
=======================================================
Computes BLEU, chrF scores and reports per-example results.

Usage:
    python evaluation/evaluate.py --approach rule_based
    python evaluation/evaluate.py --approach mt5
    python evaluation/evaluate.py --approach flan_t5
    python evaluation/evaluate.py --approach all
"""

import os
import sys
import json
import argparse
import csv
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset_utils import load_dataset, split_dataset
from src.rule_based_translator import RuleBasedTranslator


def compute_bleu(references: list[str], hypotheses: list[str]) -> float:
    try:
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
        refs = [[ref.lower().split()] for ref in references]
        hyps = [hyp.lower().split() for hyp in hypotheses]
        smooth = SmoothingFunction().method1
        return round(corpus_bleu(refs, hyps, smoothing_function=smooth) * 100, 2)
    except ImportError:
        return _simple_bleu(references, hypotheses)


def _simple_bleu(references, hypotheses):
    """Minimal sentence-level BLEU approximation (no NLTK)."""
    from collections import Counter
    import math

    def ngrams(tokens, n):
        return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

    total_clip, total_count, total_ref_len, total_hyp_len = 0, 0, 0, 0
    for ref, hyp in zip(references, hypotheses):
        ref_toks = ref.lower().split()
        hyp_toks = hyp.lower().split()
        total_ref_len += len(ref_toks)
        total_hyp_len += len(hyp_toks)
        for n in [1, 2]:
            ref_ng = Counter(ngrams(ref_toks, n))
            hyp_ng = Counter(ngrams(hyp_toks, n))
            clip = sum(min(c, ref_ng[g]) for g, c in hyp_ng.items())
            total_clip += clip
            total_count += max(len(hyp_toks) - n + 1, 0)

    if total_count == 0:
        return 0.0
    precision = total_clip / total_count
    bp = 1 if total_hyp_len >= total_ref_len else math.exp(1 - total_ref_len / total_hyp_len)
    return round(bp * math.exp(math.log(max(precision, 1e-9))) * 100, 2)


def compute_chrf(references: list[str], hypotheses: list[str]) -> float:
    try:
        from sacrebleu.metrics import CHRF
        metric = CHRF()
        score = metric.corpus_score(hypotheses, [references])
        return round(score.score, 2)
    except ImportError:
        return _simple_chrf(references, hypotheses)


def _simple_chrf(references, hypotheses, beta=2):
    """Simple character n-gram F-score (chrF)."""
    from collections import Counter

    def char_ngrams(text, n):
        return Counter([text[i:i+n] for i in range(len(text)-n+1)])

    scores = []
    for ref, hyp in zip(references, hypotheses):
        ref = ref.lower()
        hyp = hyp.lower()
        p_total, r_total, count = 0.0, 0.0, 0
        for n in range(1, 7):
            ref_ng = char_ngrams(ref, n)
            hyp_ng = char_ngrams(hyp, n)
            match = sum(min(ref_ng[k], hyp_ng[k]) for k in hyp_ng)
            p = match / max(sum(hyp_ng.values()), 1)
            r = match / max(sum(ref_ng.values()), 1)
            p_total += p
            r_total += r
            count += 1
        P = p_total / count
        R = r_total / count
        if P + R == 0:
            scores.append(0.0)
        elif approach in ("flan_t5_en2gloss", "mt5_en2gloss"):
        from src.model_translator import ModelTranslator
        translator = ModelTranslator(approach)
        references = [d["gloss"] for d in test_data]
        glosses    = [d["english"] for d in test_data]
        t0 = time.time()
        hypotheses = [translator.translate(g)["translation"] for g in glosses]
        elapsed = time.time() - t0
    else:
            f = (1 + beta**2) * P * R / (beta**2 * P + R)
            scores.append(f)
    return round(sum(scores) / len(scores) * 100, 2) if scores else 0.0


def evaluate_approach(approach: str, test_data: list[dict]) -> dict:
    references = [d["english"] for d in test_data]
    glosses    = [d["gloss"]   for d in test_data]

    if approach == "rule_based":
        translator = RuleBasedTranslator()
        t0 = time.time()
        hypotheses = [translator.translate(g)["translation"] for g in glosses]
        elapsed = time.time() - t0
    elif approach in ("mt5", "flan_t5"):
        from src.model_translator import ModelTranslator
        translator = ModelTranslator(approach)
        t0 = time.time()
        hypotheses = [translator.translate(g)["translation"] for g in glosses]
        elapsed = time.time() - t0
    elif approach == "prompt":
        from src.prompt_translator import PromptTranslator
        translator = PromptTranslator()
        t0 = time.time()
        hypotheses = [translator.translate(g)["translation"] for g in glosses]
        elapsed = time.time() - t0
    elif approach == "en_to_gloss":
        from src.english_to_gloss import EnglishToGlossTranslator
        translator = EnglishToGlossTranslator()
        references = [d["gloss"] for d in test_data]
        glosses    = [d["english"] for d in test_data]
        t0 = time.time()
        hypotheses = [translator.translate(g)["translation"] for g in glosses]
        elapsed = time.time() - t0
    elif approach in ("flan_t5_en2gloss", "mt5_en2gloss"):
        from src.model_translator import ModelTranslator
        translator = ModelTranslator(approach)
        references = [d["gloss"] for d in test_data]
        glosses    = [d["english"] for d in test_data]
        t0 = time.time()
        hypotheses = [translator.translate(g)["translation"] for g in glosses]
        elapsed = time.time() - t0
    else:
        raise ValueError(f"Unknown approach: {approach}")

    bleu = compute_bleu(references, hypotheses)
    chrf = compute_chrf(references, hypotheses)
    avg_time = round(elapsed / max(len(test_data), 1) * 1000, 2)

    return {
        "approach": approach,
        "bleu": bleu,
        "chrf": chrf,
        "avg_inference_ms": avg_time,
        "n_examples": len(test_data),
        "details": [
            {"gloss": g, "reference": r, "hypothesis": h}
            for g, r, h in zip(glosses, references, hypotheses)
        ],
    }


def print_report(result: dict):
    print(f"\n{'='*60}")
    print(f"  Approach   : {result['approach']}")
    print(f"  BLEU Score : {result['bleu']}")
    print(f"  chrF Score : {result['chrf']}")
    print(f"  Avg Time   : {result['avg_inference_ms']} ms/example")
    print(f"  Examples   : {result['n_examples']}")
    print(f"{'='*60}")
    print(f"\n{'Gloss':<35} {'Reference':<35} {'Hypothesis':<35}")
    print("-" * 105)
    for d in result["details"][:15]:
        g = d["gloss"][:33]
        r = d["reference"][:33]
        h = d["hypothesis"][:33]
        print(f"  {g:<33} {r:<33} {h:<33}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--approach", default="rule_based",
                        choices=["rule_based", "mt5", "flan_t5", "prompt", "en_to_gloss", "flan_t5_en2gloss", "mt5_en2gloss", "all"])
    parser.add_argument("--save_json", action="store_true")
    args = parser.parse_args()

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_csv = os.path.join(base, "data", "test.csv")
    if os.path.isfile(test_csv):
        test_data = load_dataset(test_csv)
    else:
        data = load_dataset(os.path.join(base, "data", "isl_dataset.csv"))
        _, _, test_data = split_dataset(data)

    if not test_data:
        # Use all data if split is too small
        test_data = load_dataset(os.path.join(base, "data", "isl_dataset.csv"))[:20]

    approaches = ["rule_based", "mt5", "flan_t5", "prompt", "en_to_gloss", "flan_t5_en2gloss", "mt5_en2gloss"] if args.approach == "all" else [args.approach]
    all_results = []

    for ap in approaches:
        try:
            result = evaluate_approach(ap, test_data)
            print_report(result)
            all_results.append(result)
        except Exception as e:
            print(f"[ERROR] {ap}: {e}")

    if args.save_json:
        out = os.path.join(base, "evaluation", "results.json")
        with open(out, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to {out}")
