#!/usr/bin/env python3
"""La prima domanda lasciata aperta: lo storico che si auto-aggiorna in
memoria.db fa CONVERGERE la stima di accuratezza nel tempo, o resta
rumorosa? Usa risultati_sequenza_convergenza.csv (20 domande nuove, già
raccolte, nessuna chiamata nuova al modello qui)."""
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

    print(f"{'Step':>4s} {'n storico':>9s} {'acc. storica (prima di questa domanda)':>38s} {'corretto questa domanda':>22s}")
    for r, acc, n, c in zip(righe, acc_prima, n_prima, corretto_sequenza):
        print(f"{r['step']:>4s} {n:9d} {acc:38.2f} {c:22d}")

    variazioni = [abs(acc_prima[i] - acc_prima[i - 1]) for i in range(1, len(acc_prima))]
    meta = len(variazioni) // 2
    print(f"\nVariazione assoluta media della stima storica, step-a-step:")
    print(f"  prima metà della sequenza : {sum(variazioni[:meta]) / meta:.2f} punti")
    print(f"  seconda metà della sequenza: {sum(variazioni[meta:]) / (len(variazioni) - meta):.2f} punti")
    print(f"  (atteso: più piccola nella seconda metà, perché n più grande pesa meno ogni nuovo dato)")

    print(f"\nRange della stima storica durante tutta la sequenza: {min(acc_prima):.1f} - {max(acc_prima):.1f} "
          f"(ampiezza {max(acc_prima) - min(acc_prima):.1f} punti, su n che cresce da {n_prima[0]} a {n_prima[-1]})")

    acc_sequenza_cumulativa = []
    corretti_fin_qui = 0
    for i, c in enumerate(corretto_sequenza, 1):
        corretti_fin_qui += c
        acc_sequenza_cumulativa.append(100 * corretti_fin_qui / i)
    print(f"\nAccuratezza CUMULATIVA calcolata SOLO sulle 20 domande nuove (indipendente dallo storico pregresso):")
    print("  " + ", ".join(f"{v:.0f}" for v in acc_sequenza_cumulativa))
    print(f"  Finale: {acc_sequenza_cumulativa[-1]:.1f}% su 20 domande nuove "
          f"vs. stima storica pre-sequenza (n=41): {acc_prima[0]:.1f}%")

    p = acc_prima[0] / 100
    for n_rif in (41, 61):
        se = math.sqrt(p * (1 - p) / n_rif) * 100
        print(f"  Errore standard binomiale atteso a n={n_rif}, p~{p:.2f}: ±{se:.1f} punti (1 deviazione standard)")


if __name__ == "__main__":
    main()
