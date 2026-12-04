#!/usr/bin/env python3
"""Analizza risultati_livello4_<etichetta>.csv (livello4_esecuzione.py):
tabella a 4 livelli (vedi README) sul benchmark più difficile (moltiplicazioni
3x2 cifre, pura esecuzione), per passo finale (passo 2) e passo 1. Oltre
all'accuratezza per livello, riporta precisione/richiamo del flag
"incoerente" e correzioni/regressioni del livello 3 sul livello 2, come in
analizza_esterno.py.
"""
import csv
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        print("uso: python3 analizza_livello4.py risultati_livello4_<etichetta>.csv")
        sys.exit(1)
    path = Path(sys.argv[1])
    with open(path, encoding="utf-8") as f:
        righe = list(csv.DictReader(f))

    tot = len(righe)
    print(f"{path.name}: {tot} domande.\n")

    liv0_ok = sum(1 for r in righe if r["livello0_corretto"] == "1")
    print(f"Livello 0 (risposta libera, non strutturata): {liv0_ok}/{tot} = {liv0_ok/tot:.1%}")

    for n in (1, 2):
        ok = sum(1 for r in righe if r.get(f"livello1_passo{n}_corretto") == "1")
        validi = sum(1 for r in righe if r.get(f"livello1_passo{n}_corretto") != "")
        print(f"Livello 1 (JSON 2 passi, solo risultato), passo {n}: {ok}/{validi} = {ok/validi:.1%}" if validi else
              f"Livello 1, passo {n}: nessun dato valido")

    for n in (1, 2):
        tot_n = flag_veri = flag_falsi = non_flag_sbagliati = 0
        liv2_ok = liv3_ok = correzioni = regressioni = 0
        for r in righe:
            if r.get(f"passo{n}_risultato") in (None, ""):
                continue
            tot_n += 1
            coerente = r[f"passo{n}_coerente"] == "1"
            l2_ok = r[f"passo{n}_livello2_corretto"] == "1"
            l3_ok = r[f"passo{n}_livello3_corretto"] == "1"
            liv2_ok += l2_ok
            liv3_ok += l3_ok
            flaggato = not coerente
            if flaggato and not l2_ok:
                flag_veri += 1
            if flaggato and l2_ok:
                flag_falsi += 1
            if not flaggato and not l2_ok:
                non_flag_sbagliati += 1
            if not l2_ok and l3_ok:
                correzioni += 1
            if l2_ok and not l3_ok:
                regressioni += 1

        if tot_n == 0:
            print(f"\nPasso {n}: nessun dato valido")
            continue
        n_sbagliati_l2 = tot_n - liv2_ok
        precisione = flag_veri / (flag_veri + flag_falsi) if (flag_veri + flag_falsi) else float("nan")
        richiamo = flag_veri / n_sbagliati_l2 if n_sbagliati_l2 else float("nan")

        print(f"\n--- Passo {n} ({tot_n} valide) ---")
        print(f"  livello 2 (JSON+espressione, MAI verificata): {liv2_ok}/{tot_n} = {liv2_ok/tot_n:.1%}")
        print(f"  livello 3 (+ verifica esterna Python):        {liv3_ok}/{tot_n} = {liv3_ok/tot_n:.1%}")
        print(f"  flag 'incoerente': {flag_veri} veri, {flag_falsi} falsi allarmi, "
              f"{non_flag_sbagliati} sbagliati non flaggati")
        print(f"  precisione flag: {precisione:.1%}  |  richiamo flag: {richiamo:.1%}")
        print(f"  correzioni (liv2 sbagliato->liv3 giusto): {correzioni}  |  "
              f"regressioni (liv2 giusto->liv3 sbagliato): {regressioni}")


if __name__ == "__main__":
    main()
