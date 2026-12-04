#!/usr/bin/env python3
"""Analyzes verifica_esterna.py's results: does external verification
(Python recomputing the expression declared by the model) help, and
how much does it cost compared to 07-control-loop/'s resampling?

Metrics:
- greedy accuracy vs. accuracy after external correction (per step).
- of the "incoherent" flag (Python disagrees with the number declared by
  the model): precision (how many flagged steps were really wrong) and
  recall (how many really-wrong steps were flagged).
- net corrections (greedy wrong -> control correct) vs. regressions
  (greedy correct -> control wrong, which should never happen by
  construction: correction only happens when incoherent, and a coherent
  step with a wrong expression is never touched).
"""
import csv
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        print("usage: python3 analizza_esterno.py risultati_<etichetta>.csv")
        sys.exit(1)
    path = Path(sys.argv[1])
    with open(path, encoding="utf-8") as f:
        righe = list(csv.DictReader(f))

    n_passi = 0
    while f"passo{n_passi + 1}_risultato" in righe[0]:
        n_passi += 1

    print(f"{len(righe)} questions, {n_passi} steps each.\n")

    for n in range(1, n_passi + 1):
        tot = flag_veri = flag_falsi = non_flag_sbagliati = 0
        greedy_corretti = controllo_corretti = 0
        correzioni = regressioni = 0
        for r in righe:
            if r[f"passo{n}_risultato"] == "":
                continue
            tot += 1
            coerente = r[f"passo{n}_coerente"] == "1"
            g_ok = r[f"passo{n}_greedy_corretto"] == "1"
            c_ok = r[f"passo{n}_controllo_corretto"] == "1"
            greedy_corretti += g_ok
            controllo_corretti += c_ok
            flaggato = not coerente
            if flaggato and not g_ok:
                flag_veri += 1          # flagged AND was really wrong
            if flaggato and g_ok:
                flag_falsi += 1         # flagged but was right (false alarm)
            if not flaggato and not g_ok:
                non_flag_sbagliati += 1  # wrong but NOT flagged (missed)
            if not g_ok and c_ok:
                correzioni += 1
            if g_ok and not c_ok:
                regressioni += 1

        n_sbagliati_greedy = tot - greedy_corretti
        precisione = flag_veri / (flag_veri + flag_falsi) if (flag_veri + flag_falsi) else float("nan")
        richiamo = flag_veri / n_sbagliati_greedy if n_sbagliati_greedy else float("nan")

        print(f"--- Step {n} ({tot} valid) ---")
        print(f"  greedy accuracy:  {greedy_corretti}/{tot} = {greedy_corretti/tot:.1%}")
        print(f"  control accuracy: {controllo_corretti}/{tot} = {controllo_corretti/tot:.1%}")
        print(f"  wrong steps (greedy): {n_sbagliati_greedy}")
        print(f"  'incoherent' flag: {flag_veri} true, {flag_falsi} false alarms, "
              f"{non_flag_sbagliati} wrong and unflagged")
        print(f"  flag precision: {precisione:.1%}  |  flag recall: {richiamo:.1%}")
        print(f"  corrections (wrong->right): {correzioni}  |  regressions (right->wrong): {regressioni}\n")


if __name__ == "__main__":
    main()
