#!/usr/bin/env python3
"""Analyzes risultati_combinata_<etichetta>.csv: does the combination
(external verification on incoherent steps, resampling ONLY on coherent
ones) recover part of the "wrong but coherent" cases that
verifica_esterna.py alone left uncovered, and at what cost (resampling
calls) compared to doing it on ALL steps as in 07-control-loop/?
"""
import csv
import sys
from collections import Counter
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        print("usage: python3 analizza_combinata.py risultati_combinata_<etichetta>.csv")
        sys.exit(1)
    path = Path(sys.argv[1])
    with open(path, encoding="utf-8") as f:
        righe = list(csv.DictReader(f))

    n_passi = 0
    while f"passo{n_passi + 1}_risultato" in righe[0]:
        n_passi += 1

    print(f"{len(righe)} questions, {n_passi} steps each.\n")

    for n in range(1, n_passi + 1):
        tot = greedy_ok = finale_ok = 0
        azioni = Counter()
        correzioni = regressioni = 0
        coerenti_sbagliati_rimasti = 0
        n_coerenti = 0
        for r in righe:
            if r[f"passo{n}_risultato"] == "":
                continue
            tot += 1
            g_ok = r[f"passo{n}_greedy_corretto"] == "1"
            f_ok = r[f"passo{n}_finale_corretto"] == "1"
            greedy_ok += g_ok
            finale_ok += f_ok
            azioni[r[f"passo{n}_azione"]] += 1
            if not g_ok and f_ok:
                correzioni += 1
            if g_ok and not f_ok:
                regressioni += 1
            if r[f"passo{n}_coerente"] == "1":
                n_coerenti += 1
                if not f_ok:
                    coerenti_sbagliati_rimasti += 1

        print(f"--- Step {n} ({tot} valid) ---")
        print(f"  greedy accuracy: {greedy_ok}/{tot} = {greedy_ok/tot:.1%}")
        print(f"  final accuracy:  {finale_ok}/{tot} = {finale_ok/tot:.1%}")
        print(f"  corrections: {correzioni}  |  regressions: {regressioni}")
        print(f"  actions: {dict(azioni)}")
        print(f"  coherent steps left wrong (the residual resampling did NOT resolve): "
              f"{coerenti_sbagliati_rimasti}/{n_coerenti}\n")


if __name__ == "__main__":
    main()
