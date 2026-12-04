#!/usr/bin/env python3
"""The first open question: does the self-updating history in
memoria.db make the accuracy estimate CONVERGE over time, or does it
stay noisy? Uses risultati_sequenza_convergenza.csv (20 new questions,
already collected, no new model calls here)."""
import csv
import math
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent


def main():
    with open(QUESTO_DIR / "risultati_sequenza_convergenza.csv") as f:
        righe = list(csv.DictReader(f))

    acc_prima = [float(r["accuratezza_storica_prima"]) for r in righe]
    n_prima = [int(r["n_storico_prima"]) for r in righe]
    corretto_sequenza = [int(r["corretto"]) for r in righe]

    print(f"{'Step':>4s} {'historical n':>9s} {'historical acc. (before this question)':>38s} {'this question correct':>22s}")
    for r, acc, n, c in zip(righe, acc_prima, n_prima, corretto_sequenza):
        print(f"{r['step']:>4s} {n:9d} {acc:38.2f} {c:22d}")

    variazioni = [abs(acc_prima[i] - acc_prima[i - 1]) for i in range(1, len(acc_prima))]
    meta = len(variazioni) // 2
    print(f"\nAverage absolute step-to-step change in the historical estimate:")
    print(f"  first half of the sequence : {sum(variazioni[:meta]) / meta:.2f} points")
    print(f"  second half of the sequence: {sum(variazioni[meta:]) / (len(variazioni) - meta):.2f} points")
    print(f"  (expected: smaller in the second half, since a larger n gives each new data point less weight)")

    print(f"\nRange of the historical estimate across the whole sequence: {min(acc_prima):.1f} - {max(acc_prima):.1f} "
          f"(width {max(acc_prima) - min(acc_prima):.1f} points, over n growing from {n_prima[0]} to {n_prima[-1]})")

    acc_sequenza_cumulativa = []
    corretti_fin_qui = 0
    for i, c in enumerate(corretto_sequenza, 1):
        corretti_fin_qui += c
        acc_sequenza_cumulativa.append(100 * corretti_fin_qui / i)
    print(f"\nCUMULATIVE accuracy computed ONLY on the 20 new questions (independent of prior history):")
    print("  " + ", ".join(f"{v:.0f}" for v in acc_sequenza_cumulativa))
    print(f"  Final: {acc_sequenza_cumulativa[-1]:.1f}% on 20 new questions "
          f"vs. the pre-sequence historical estimate (n=41): {acc_prima[0]:.1f}%")

    p = acc_prima[0] / 100
    for n_rif in (41, 61):
        se = math.sqrt(p * (1 - p) / n_rif) * 100
        print(f"  Expected binomial standard error at n={n_rif}, p~{p:.2f}: ±{se:.1f} points (1 standard deviation)")


if __name__ == "__main__":
    main()
