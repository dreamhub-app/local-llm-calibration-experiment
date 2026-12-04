#!/usr/bin/env python3
"""Compares, on the same CSV produced by esegui_controllo.py, three
variants:
  - greedy: the usual baseline (a single temperature-0 sample).
  - voto_sempre (always-vote): majority vote over N samples, on EVERY
    step (the upper accuracy bound, maximum cost).
  - controllo (control): voting only on steps the self-consistency
    signal flags "at risk", greedy elsewhere (point 2's idea: act only
    where the signal says it's worth it).

Three questions:
  1. Final-step accuracy: does control recover most of voto_sempre's
     gain?
  2. Cost: on what fraction of steps did control have to sample (i.e.
     how many steps were "at risk")?
  3. Risk of the mechanism: among steps where greedy was correct, on
     how many does control introduce a new error (the majority vote
     can also get wrong a step where greedy was right)?
"""
import argparse
import csv
from pathlib import Path


def carica(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def numeri_passi(righe):
    n = 1
    while righe and f"passo{n}_greedy" in righe[0]:
        n += 1
    return n - 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", help="risultati_*.csv file produced by esegui_controllo.py")
    args = ap.parse_args()

    righe = carica(args.csv)
    n_passi = numeri_passi(righe)
    passo_finale = n_passi
    print(f"Total rows: {len(righe)}  |  steps per question: {n_passi}  |  final step: {passo_finale}")

    varianti = [("greedy", "greedy_corretto"), ("voto_sempre", "voto_corretto"),
                ("controllo (v1, naive)", "controllo_corretto")]
    if righe and f"passo{passo_finale}_controllo_v2_corretto" in righe[0]:
        varianti.append(("controllo (v2, true majority only)", "controllo_v2_corretto"))
    for etichetta, campo in varianti:
        corretti = sum(int(r[f"passo{passo_finale}_{campo}"]) for r in righe)
        print(f"Final-step accuracy, {etichetta}: {corretti}/{len(righe)} ({corretti / len(righe) * 100:.1f}%)")

    print()
    n_rischio_tot, n_passi_tot = 0, 0
    n_regressioni, n_correzioni, n_base_errati = 0, 0, 0
    for n in range(1, n_passi + 1):
        for r in righe:
            n_passi_tot += 1
            a_rischio = r[f"passo{n}_a_rischio"] == "1"
            n_rischio_tot += int(a_rischio)
            greedy_ok = r[f"passo{n}_greedy_corretto"] == "1"
            controllo_ok = r[f"passo{n}_controllo_corretto"] == "1"
            if not greedy_ok:
                n_base_errati += 1
                if controllo_ok:
                    n_correzioni += 1
            elif not controllo_ok:
                n_regressioni += 1

    pct_rischio = n_rischio_tot / n_passi_tot * 100
    print(f"Cost: steps flagged 'at risk' (= need sampling) = "
          f"{n_rischio_tot}/{n_passi_tot} ({pct_rischio:.1f}%)")
    print(f"[v1] Of the {n_base_errati} steps greedy got wrong, control fixes {n_correzioni} "
          f"({n_correzioni / n_base_errati * 100:.1f}%)" if n_base_errati else "No steps wrong from greedy")
    print(f"[v1] Regressions: steps right with greedy and wrong with control = {n_regressioni}")

    if righe and f"passo1_controllo_v2_corretto" in righe[0]:
        n_correzioni2, n_regressioni2, n_azionati2 = 0, 0, 0
        for n in range(1, n_passi + 1):
            for r in righe:
                a_rischio = r[f"passo{n}_a_rischio"] == "1"
                if not a_rischio:
                    continue
                agito = r[f"passo{n}_controllo_v2"] != r[f"passo{n}_greedy"]
                n_azionati2 += int(agito)
                greedy_ok = r[f"passo{n}_greedy_corretto"] == "1"
                v2_ok = r[f"passo{n}_controllo_v2_corretto"] == "1"
                if not greedy_ok and v2_ok:
                    n_correzioni2 += 1
                elif greedy_ok and not v2_ok:
                    n_regressioni2 += 1
        print(f"\n[v2] Of the {n_rischio_tot} at-risk steps, the true majority (after escalation) "
              f"replaced greedy in {n_azionati2} cases")
        print(f"[v2] Corrections: {n_correzioni2}  |  Regressions: {n_regressioni2}")


if __name__ == "__main__":
    main()
