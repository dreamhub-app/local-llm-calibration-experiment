#!/usr/bin/env python3
"""Analyzes risultati_livello4_<etichetta>.csv (livello4_esecuzione.py):
a 4-level table (see README) on the harder benchmark (3x2-digit
multiplications, pure execution), for the final step (step 2) and step
1. Besides per-level accuracy, reports precision/recall of the
"incoherent" flag and level-3-over-level-2 corrections/regressions, as
in analizza_esterno.py.
"""
import csv
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        print("usage: python3 analizza_livello4.py risultati_livello4_<etichetta>.csv")
        sys.exit(1)
    path = Path(sys.argv[1])
    with open(path, encoding="utf-8") as f:
        righe = list(csv.DictReader(f))

    tot = len(righe)
    print(f"{path.name}: {tot} questions.\n")

    liv0_ok = sum(1 for r in righe if r["livello0_corretto"] == "1")
    print(f"Level 0 (free, unstructured answer): {liv0_ok}/{tot} = {liv0_ok/tot:.1%}")

    for n in (1, 2):
        ok = sum(1 for r in righe if r.get(f"livello1_passo{n}_corretto") == "1")
        validi = sum(1 for r in righe if r.get(f"livello1_passo{n}_corretto") != "")
        print(f"Level 1 (2-step JSON, result only), step {n}: {ok}/{validi} = {ok/validi:.1%}" if validi else
              f"Level 1, step {n}: no valid data")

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
            print(f"\nStep {n}: no valid data")
            continue
        n_sbagliati_l2 = tot_n - liv2_ok
        precisione = flag_veri / (flag_veri + flag_falsi) if (flag_veri + flag_falsi) else float("nan")
        richiamo = flag_veri / n_sbagliati_l2 if n_sbagliati_l2 else float("nan")

        print(f"\n--- Step {n} ({tot_n} valid) ---")
        print(f"  level 2 (JSON+expression, NEVER verified): {liv2_ok}/{tot_n} = {liv2_ok/tot_n:.1%}")
        print(f"  level 3 (+ external Python verification):  {liv3_ok}/{tot_n} = {liv3_ok/tot_n:.1%}")
        print(f"  'incoherent' flag: {flag_veri} true, {flag_falsi} false alarms, "
              f"{non_flag_sbagliati} wrong and unflagged")
        print(f"  flag precision: {precisione:.1%}  |  flag recall: {richiamo:.1%}")
        print(f"  corrections (lvl2 wrong->lvl3 right): {correzioni}  |  "
              f"regressions (lvl2 right->lvl3 wrong): {regressioni}")


if __name__ == "__main__":
    main()
