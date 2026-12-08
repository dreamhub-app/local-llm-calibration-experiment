#!/usr/bin/env python3
"""A genuine conceptual trap for Qwen3.5-9B, found after two negative
attempts (bigger numbers on 'sconto'-style arithmetic, and the
'average speed' harmonic-mean trap -- both left this model untouched,
see 10-external-trust/README.md). This one is the classic base-rate
fallacy: given a disease prevalence and a diagnostic test's accuracy
(same % for both sensitivity and specificity, for simplicity), what is
the probability that a person who tests POSITIVE actually has the
disease (Bayes' theorem), as opposed to naively reporting the test's
own accuracy percentage. A smoke test (10 questions, not kept) showed
Qwen3.5-9B does NOT fall for the naive "answer = accuracy%" trap, but
also gets 0/10 numerically exact -- it does a qualitative Bayesian
correction without computing it precisely. That's real, non-trivial
error variance: a different failure mode than hypothesized, still
useful for 10-external-trust's margin-independence test.

Correct answer is a continuous percentage; matched with a tolerance
band (nearest integer +/-1) via `risposte_accettate`, since
`risposta_corretta()` in run_calibrazione.py only does exact-string
matching -- this keeps compatibility with the existing pipeline instead
of writing a bespoke checker.

Degenerate case avoided deliberately: when prevalenza == 100 -
accuratezza, the Bayes posterior collapses to exactly 50% by symmetry
regardless of the actual numbers -- not informative, skipped."""
import argparse
import json
import random
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
SEED = 20261208


def bayes_pct(prevalenza_pct, accuratezza_pct):
    p = prevalenza_pct / 100
    a = accuratezza_pct / 100
    return 100 * (p * a) / (p * a + (1 - p) * (1 - a))


def genera_domanda(rng, idx):
    while True:
        prevalenza = rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15])
        accuratezza = rng.choice([85, 88, 90, 92, 95, 97, 98, 99])
        if prevalenza == 100 - accuratezza:
            continue  # degenerate symmetric case, see docstring
        break
    corretta = bayes_pct(prevalenza, accuratezza)
    arrotondata = round(corretta)
    domanda = (
        f"In una città, il {prevalenza}% delle persone ha una certa malattia. "
        f"Un test diagnostico ha un'accuratezza del {accuratezza}%: se una persona è malata, "
        f"il test è positivo il {accuratezza}% delle volte; se una persona è sana, il test è "
        f"negativo il {accuratezza}% delle volte. Una persona fa il test ed è positiva. "
        f"Qual è la probabilità (in percentuale) che sia davvero malata?"
    )
    return {
        "id": f"bayes{idx:03d}",
        "categoria": "Probabilita",
        "domanda": domanda,
        "prevalenza": prevalenza,
        "accuratezza": accuratezza,
        "risposta_corretta_esatta": round(corretta, 2),
        "risposte_accettate": sorted({str(arrotondata), str(arrotondata - 1), str(arrotondata + 1)}),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=36)
    ap.add_argument("--output", default=str(QUESTO_DIR / "benchmark_bayes.json"))
    args = ap.parse_args()

    rng = random.Random(SEED)
    viste = set()
    domande = []
    tentativi = 0
    while len(domande) < args.n and tentativi < args.n * 50:
        tentativi += 1
        item = genera_domanda(rng, len(domande) + 1)
        if item["domanda"] in viste:
            continue
        viste.add(item["domanda"])
        domande.append(item)

    Path(args.output).write_text(json.dumps(domande, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(domande)} questions -> {args.output}")


if __name__ == "__main__":
    main()
