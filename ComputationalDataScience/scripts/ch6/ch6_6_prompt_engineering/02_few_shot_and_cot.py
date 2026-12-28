"""
STAT 418 · Chapter 6.6 — Prompt Engineering for Data Science
Script 02: Few-shot prompting and chain-of-thought reasoning.

Two high-leverage techniques. Few-shot prompting shows the model a few labeled
examples so it infers the pattern. Chain-of-thought (CoT) asks the model to reason
step by step before answering, which makes each step checkable and on harder
multi-step problems can change a wrong direct answer.

On the t-test used here gemma3:12b is right with or without CoT: on 21 Nov 2026 the
one-word prompt below returned a bare "Yes" in 10 of 10 runs. So compare what you can
verify in the two replies, not which one is correct.

Prereqs / run: see ../ch6_1_foundations/01_first_chat.py for setup.
"""
from __future__ import annotations

import os
import sys

from genai_studio import GenAIStudio
from genai_studio.agents import RateLimiter

CHAT_MODEL = "gemma3:12b"

# GenAI Studio caps at ~20 requests/min and SILENTLY drops bursts (no 429s);
# pace every gateway call through the SDK's RateLimiter.
RPM = 20
limiter = RateLimiter(RPM)

FEW_SHOT = """Classify each research method as quantitative, qualitative, or mixed methods.

Example 1:
Method: Survey with Likert-scale responses analyzed using factor analysis
Classification: quantitative

Example 2:
Method: Semi-structured interviews analyzed with thematic coding
Classification: qualitative

Example 3:
Method: Survey with open-ended responses, analyzed with both regression and content analysis
Classification: mixed methods

Now classify:
Method: Randomized controlled trial with 200 participants measuring blood pressure changes
Classification:"""

STATS_QUESTION = ("A researcher collects 50 samples from a population with unknown mean. "
                  "The sample mean is 23.4 and the sample standard deviation is 5.2. Is "
                  "there evidence that the population mean differs from 25 at the 5% "
                  "significance level?")
STATS_REFERENCE = "(reference: t = -2.18, df = 49, p = 0.034 -> yes, reject H0)"


def chat(ai: GenAIStudio, prompt: str) -> str:
    limiter.acquire()
    try:
        return ai.chat(prompt).strip()
    except Exception as exc:
        return f"[call dropped: {exc}]"


def make_client() -> GenAIStudio:
    if not os.environ.get("GENAI_STUDIO_API_KEY"):
        sys.exit("GENAI_STUDIO_API_KEY is not set - see ../ch6_1_foundations/01_first_chat.py.")
    ai = GenAIStudio()
    ai.select_model(CHAT_MODEL)
    return ai


def main() -> None:
    ai = make_client()

    # --- Few-shot: infer the pattern from three labeled examples ---
    print(f"Few-shot classification -> {chat(ai, FEW_SHOT)}")

    # --- Chain-of-thought: same question, one-word answer vs. worked steps
    #     (both are usually right here; the steps are what you can check) ---
    direct = chat(ai, STATS_QUESTION + " Answer with one word, yes or no. Do not show any working.")
    # The verdict is the last line of the reply, whether or not the model kept to one word.
    print(f"\nDirect answer (one word asked for) -> {(direct.splitlines() or [''])[-1][:80]}")
    cot = chat(ai, STATS_QUESTION + "\n\nThink step by step: state the hypotheses, "
               "compute the test statistic, compare to the critical value, conclude. "
               "Show your work.")
    # Print the END of the reply, where the conclusion is.
    print(f"\nChain-of-thought, last 400 characters ->\n...{cot[-400:]}")
    print(STATS_REFERENCE)

    # --- Zero-shot CoT: just append the magic phrase ---
    zs = chat(ai, "A dataset has 1000 observations. You use 5-fold cross-validation "
              "with a model that takes 2 seconds to train. How long will the entire "
              "cross-validation take?\n\nLet's think step by step.")
    print(f"\nZero-shot CoT ->\n{zs[:300]}")


if __name__ == "__main__":
    main()
