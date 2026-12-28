"""
STAT 418 · Chapter 6.8 — Reliability and Evaluation
Script 01: Consistency — test-retest reliability and paraphrase invariance.

LLM generation is stochastic, so the same question can get different answers. Two
consistency checks: test-retest (ask the same thing N times, measure agreement)
and paraphrase invariance (reword the question, expect the same label). Low
agreement flags items for human review.

With one-word labels gemma3:12b is often fully consistent, so 100% agreement is a
likely result; it means stable, not correct. On 21 Nov 2026 the first review below
was labelled neutral in 30 of 30 calls and the five paraphrases were all neutral in
12 of 12 runs. The second review ("I love the quality but hate the price.") split in
3 of 3 runs, between "neutral" and "mixed", a label the prompt does not allow; replies
outside the three labels are counted and shown, not passed off as a label.

Calls are paced through the SDK's RateLimiter to stay under the ~20 requests/minute limit.

Prereqs / run: see ../ch6_1_foundations/01_first_chat.py for setup.
"""
from __future__ import annotations

import os
import sys
from collections import Counter

from genai_studio import GenAIStudio
from genai_studio.agents import RateLimiter

CHAT_MODEL = "gemma3:12b"

# GenAI Studio caps at ~20 requests/min and SILENTLY drops bursts (no 429s);
# pace every gateway call through the SDK's RateLimiter.
RPM = 20
limiter = RateLimiter(RPM)

CLASSIFY_PROMPT = ("Classify this text as positive, negative, or neutral.\n"
                   "Respond with ONLY one word.\n\nText: {text}\nLabel:")


VALID = ("positive", "negative", "neutral")


def classify(ai: GenAIStudio, text: str) -> str | None:
    """One label per call. A reply outside the three labels is kept and marked off-schema;
    a failed call returns None and is left out by the caller."""
    limiter.acquire()
    try:
        raw = ai.chat(CLASSIFY_PROMPT.format(text=text))
    except Exception:
        return None
    label = raw.strip().lower().strip(" .*")
    return label if label in VALID else f"off-schema:{label[:20]}"


def test_retest(ai: GenAIStudio, text: str, n_runs: int = 10) -> dict:
    """Ask the same question n_runs times and measure answer agreement.

    The majority is taken over valid labels only. Off-schema replies stay in the
    denominator, so they lower the agreement instead of disappearing."""
    answers = []
    for _ in range(n_runs):
        answers.append(classify(ai, text))
    failed = answers.count(None)
    answers = [a for a in answers if a is not None]
    valid = [a for a in answers if a in VALID]
    majority, count = Counter(valid).most_common(1)[0] if valid else ("no valid label", 0)
    return {"majority": majority, "agreement": count / len(answers) if answers else 0.0,
            "unique": len(set(answers)), "answers": answers,
            "off_schema": len(answers) - len(valid), "failed": failed}


def paraphrase_invariance(ai: GenAIStudio, paraphrases: list) -> dict:
    """Check whether semantically equivalent inputs receive the same label."""
    labels = []
    for p in paraphrases:
        labels.append(classify(ai, p))
    got = [l for l in labels if l is not None]
    valid = [l for l in got if l in VALID]
    majority, count = Counter(valid).most_common(1)[0] if valid else ("no valid label", 0)
    return {"labels": labels, "majority": majority,
            "agreement": count / len(got) if got else 0.0,
            "invariant": len(got) == len(labels) and len(valid) == len(got) and len(set(valid)) == 1,
            "off_schema": len(got) - len(valid), "failed": len(labels) - len(got)}


def make_client() -> GenAIStudio:
    if not os.environ.get("GENAI_STUDIO_API_KEY"):
        sys.exit("GENAI_STUDIO_API_KEY is not set - see ../ch6_1_foundations/01_first_chat.py.")
    ai = GenAIStudio()
    ai.select_model(CHAT_MODEL)
    return ai


def main() -> None:
    ai = make_client()

    print("Test-retest reliability (same text, 10 runs each):")
    for text in ("The product is decent but a bit overpriced.",
                 "I love the quality but hate the price."):
        r = test_retest(ai, text, n_runs=10)
        print(f'  "{text}"')
        print(f"    majority: {r['majority']} ({r['agreement']:.0%}), {r['unique']} unique answers, "
              f"{r['off_schema']} off-schema, {r['failed']} failed calls")
        print(f"    answers: {r['answers']}")
        if r["off_schema"]:
            print("    off-schema replies mean the label set does not fit this item "
                  "(consider a 'mixed' class)")
        if r["agreement"] == 1.0:
            verdict = ("no variation on this run - stable, which is not the same as correct "
                       "(see 02_confidence_signals.py)")
        elif r["agreement"] >= 0.8:
            verdict = "high agreement on this run - stable, which is not the same as correct"
        else:
            verdict = "low agreement - flag this item for human review (genuine uncertainty)"
        print(f"    -> {r['agreement']:.0%} agreement: {verdict}")

    print("\nParaphrase invariance (5 rewordings of the same sentiment):")
    paraphrases = [
        "The product quality is good but the price is too high.",
        "Good quality, though it's overpriced.",
        "Quality-wise it's fine, but I paid too much.",
        "Nice product, just wish it were cheaper.",
        "The quality is decent but the cost is steep.",
    ]
    pi = paraphrase_invariance(ai, paraphrases)
    print(f"  labels: {pi['labels']}")
    print(f"  agreement: {pi['agreement']:.0%}, invariant: {pi['invariant']}, "
          f"{pi['off_schema']} off-schema, {pi['failed']} failed calls")
    verdict = ("invariant on this run (one sentence passing says little about the model: "
               "run the check over many inputs)" if pi["invariant"]
               else "NOT invariant on this run - classify each paraphrase several times before "
                    "blaming the wording; repeated runs of one sentence can differ too")
    print(f"  -> {verdict}")


if __name__ == "__main__":
    main()
