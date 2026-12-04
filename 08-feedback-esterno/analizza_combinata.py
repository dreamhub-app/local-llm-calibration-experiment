#!/usr/bin/env python3
"""Analizza risultati_combinata_<etichetta>.csv: la combinazione
(verifica esterna sugli incoerenti, resampling SOLO sui coerenti) recupera
una parte dei "sbagliati ma coerenti" che verifica_esterna.py da sola
lasciava scoperti, e a che costo (chiamate di resampling) rispetto a farlo
su TUTTI i passi come in 07-ciclo-controllo/?
"""
import csv
import sys
from collections import Counter
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        print("uso: python3 analizza_combinata.py risultati_combinata_<etichetta>.csv")
        sys.exit(1)
    path = Path(sys.argv[1])
    with open(path, encoding="utf-8") as f:
        righe = list(csv.DictReader(f))

    n_passi = 0
    while f"passo{n_passi + 1}_risultato" in righe[0]:
        n_passi += 1

    print(f"{len(righe)} domande, {n_passi} passi ciascuna.\n")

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

        print(f"--- Passo {n} ({tot} valide) ---")
        print(f"  accuratezza greedy:  {greedy_ok}/{tot} = {greedy_ok/tot:.1%}")
        print(f"  accuratezza finale:  {finale_ok}/{tot} = {finale_ok/tot:.1%}")
        print(f"  correzioni: {correzioni}  |  regressioni: {regressioni}")
        print(f"  azioni: {dict(azioni)}")
        print(f"  passi coerenti rimasti sbagliati (il residuo che il resampling NON ha risolto): "
              f"{coerenti_sbagliati_rimasti}/{n_coerenti}\n")


if __name__ == "__main__":
    main()
