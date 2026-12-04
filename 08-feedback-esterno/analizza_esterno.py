#!/usr/bin/env python3
"""Analizza i risultati di verifica_esterna.py: la verifica esterna
(Python che ricalcola l'espressione dichiarata dal modello) aiuta,
e quanto costa rispetto al resampling di 07-ciclo-controllo/?

Metriche:
- accuratezza greedy vs accuratezza dopo la correzione esterna (per passo).
- della flag "incoerente" (python disaccorda col numero dichiarato dal
  modello): precisione (quanti passi flaggati erano davvero sbagliati) e
  richiamo (quanti passi davvero sbagliati sono stati flaggati).
- correzioni nette (greedy sbagliato -> controllo corretto) vs regressioni
  (greedy corretto -> controllo sbagliato, che non dovrebbe mai succedere
  per costruzione: si corregge solo quando incoerente, e un passo coerente
  con un'espressione sbagliata non viene mai toccato).
"""
import csv
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        print("uso: python3 analizza_esterno.py risultati_<etichetta>.csv")
        sys.exit(1)
    path = Path(sys.argv[1])
    with open(path, encoding="utf-8") as f:
        righe = list(csv.DictReader(f))

    n_passi = 0
    while f"passo{n_passi + 1}_risultato" in righe[0]:
        n_passi += 1

    print(f"{len(righe)} domande, {n_passi} passi ciascuna.\n")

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
                flag_veri += 1          # flaggato ED era davvero sbagliato
            if flaggato and g_ok:
                flag_falsi += 1         # flaggato ma era giusto (falso allarme)
            if not flaggato and not g_ok:
                non_flag_sbagliati += 1  # sbagliato ma NON flaggato (mancato)
            if not g_ok and c_ok:
                correzioni += 1
            if g_ok and not c_ok:
                regressioni += 1

        n_sbagliati_greedy = tot - greedy_corretti
        precisione = flag_veri / (flag_veri + flag_falsi) if (flag_veri + flag_falsi) else float("nan")
        richiamo = flag_veri / n_sbagliati_greedy if n_sbagliati_greedy else float("nan")

        print(f"--- Passo {n} ({tot} valide) ---")
        print(f"  accuratezza greedy:    {greedy_corretti}/{tot} = {greedy_corretti/tot:.1%}")
        print(f"  accuratezza controllo: {controllo_corretti}/{tot} = {controllo_corretti/tot:.1%}")
        print(f"  passi sbagliati (greedy): {n_sbagliati_greedy}")
        print(f"  flag 'incoerente': {flag_veri} veri, {flag_falsi} falsi allarmi, "
              f"{non_flag_sbagliati} sbagliati non flaggati")
        print(f"  precisione flag: {precisione:.1%}  |  richiamo flag: {richiamo:.1%}")
        print(f"  correzioni (sbagliato->giusto): {correzioni}  |  regressioni (giusto->sbagliato): {regressioni}\n")


if __name__ == "__main__":
    main()
