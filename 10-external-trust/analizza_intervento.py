#!/usr/bin/env python3
"""The second open question: can a low trust score really CHANGE
behavior, not just observe it?

First idea tried and discarded below (see the consistency check):
overwrite the answer with the resampling majority when the trust score
is low -- exactly `07-control-loop/`'s mechanism, but triggered by the
trust score instead of a per-step risk flag. The consistency check
shows this NEVER triggers here: `margine` (the margin) enters both the
trust-score formula and the "true majority" rule required to act, so
a low trust (often caused by a low margin) and a true majority
available to act on are almost mutually exclusive by construction, on
this data.

Action chosen instead, which doesn't need a majority to act on:
ABSTAIN (flag the answer as "needs checking") when the trust score is
below threshold, instead of silently accepting it -- selective
prediction: giving up answering a fraction of the questions to raise
accuracy on the rest."""
import csv
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
SOGLIA = 60.0


def main():
    with open(QUESTO_DIR / "risultati_sequenza_convergenza.csv") as f:
        righe = list(csv.DictReader(f))
    for r in righe:
        r["trust_score"] = float(r["trust_score"])
        r["margine"] = float(r["margine"])
        r["corretto"] = int(r["corretto"])

    # --- consistency check: the "overwrite with the majority" path ---
    VERA_MAGGIORANZA = 0.6  # with 5 samples, >50% means at least 3/5
    overridabili = [r for r in righe if r["trust_score"] < SOGLIA and r["margine"] >= VERA_MAGGIORANZA]
    print(f"Questions with trust<{SOGLIA} AND a true majority available to overwrite: {len(overridabili)}/{len(righe)}")
    bassi = [r for r in righe if r["trust_score"] < SOGLIA]
    print(f"Resampling margin on the {len(bassi)} low-trust questions: "
          f"{sorted(r['margine'] for r in bassi)} -- by construction, low trust and a true majority "
          f"almost never coexist (both depend on the same margin signal).")
    print("-> action chosen instead: ABSTAIN below threshold, doesn't need a majority to act on.\n")

    # --- selective abstention ---
    accettate = [r for r in righe if r["trust_score"] >= SOGLIA]
    astenute = [r for r in righe if r["trust_score"] < SOGLIA]

    acc_totale = 100 * sum(r["corretto"] for r in righe) / len(righe)
    acc_accettate = 100 * sum(r["corretto"] for r in accettate) / len(accettate) if accettate else float("nan")
    acc_astenute = 100 * sum(r["corretto"] for r in astenute) / len(astenute) if astenute else float("nan")
    copertura = 100 * len(accettate) / len(righe)

    print(f"Abstention threshold: trust_score < {SOGLIA}")
    print(f"Accuracy WITHOUT intervention (all 20 answers accepted): {acc_totale:.1f}%")
    print(f"Coverage (% of questions still answered): {copertura:.1f}% ({len(accettate)}/{len(righe)})")
    print(f"SELECTIVE accuracy on the {len(accettate)} accepted questions: {acc_accettate:.1f}%"
          f"  ({'better' if acc_accettate > acc_totale else 'NOT better'} than overall accuracy)")
    print(f"Accuracy on the {len(astenute)} abstained questions (the ones NOT shown to the user): {acc_astenute:.1f}%")

    catture_buone = sum(1 for r in astenute if r["corretto"] == 0)
    falsi_allarmi = sum(1 for r in astenute if r["corretto"] == 1)
    print(f"\nOf the {len(astenute)} abstained questions: {catture_buone} were REALLY wrong "
          f"(correct abstention) and {falsi_allarmi} were actually right "
          f"(false alarm, opportunity cost).")

    print(f"\n{'id':8s} {'trust':>6s} {'margin':>8s} {'correct':>9s} {'action':>12s}")
    for r in righe:
        azione = "ABSTAIN" if r["trust_score"] < SOGLIA else "accept"
        print(f"{r['id']:8s} {r['trust_score']:6.1f} {r['margine']:8.2f} {r['corretto']:9d} {azione:>12s}")


if __name__ == "__main__":
    main()
