#!/usr/bin/env python3
"""Confronta, sullo stesso CSV prodotto da esegui_controllo.py, tre varianti:
  - greedy: baseline di sempre (un solo campionamento a temperatura 0).
  - voto_sempre: voto di maggioranza su N campionamenti, su OGNI passo
    (il limite superiore di accuratezza, costo massimo).
  - controllo: voto solo sui passi che il segnale di self-consistency
    segnala "a rischio", greedy altrove (l'idea del punto 2: agire solo
    dove il segnale indica che vale la pena).

Tre domande:
  1. Accuratezza sul passo finale: il controllo recupera la maggior parte
     del guadagno di voto_sempre?
  2. Costo: su che frazione dei passi il controllo ha dovuto campionare
     (cioè quanti dei passi erano "a rischio")?
  3. Rischio del meccanismo: tra i passi dove il greedy era corretto, su
     quanti il controllo introduce un errore nuovo (il voto di maggioranza
     può anche sbagliare un passo su cui il greedy era giusto)?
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
    ap.add_argument("csv", help="File risultati_*.csv prodotto da esegui_controllo.py")
    args = ap.parse_args()

    righe = carica(args.csv)
    n_passi = numeri_passi(righe)
    passo_finale = n_passi
    print(f"Righe totali: {len(righe)}  |  passi per domanda: {n_passi}  |  passo finale: {passo_finale}")

    varianti = [("greedy", "greedy_corretto"), ("voto_sempre", "voto_corretto"),
                ("controllo (v1, naive)", "controllo_corretto")]
    if righe and f"passo{passo_finale}_controllo_v2_corretto" in righe[0]:
        varianti.append(("controllo (v2, solo con maggioranza vera)", "controllo_v2_corretto"))
    for etichetta, campo in varianti:
        corretti = sum(int(r[f"passo{passo_finale}_{campo}"]) for r in righe)
        print(f"Accuratezza passo finale, {etichetta}: {corretti}/{len(righe)} ({corretti / len(righe) * 100:.1f}%)")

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
    print(f"Costo: passi segnalati 'a rischio' (= richiedono campionamento) = "
          f"{n_rischio_tot}/{n_passi_tot} ({pct_rischio:.1f}%)")
    print(f"[v1] Tra i {n_base_errati} passi sbagliati dal greedy, il controllo ne corregge {n_correzioni} "
          f"({n_correzioni / n_base_errati * 100:.1f}%)" if n_base_errati else "Nessun passo sbagliato dal greedy")
    print(f"[v1] Regressioni: passi giusti col greedy e sbagliati dal controllo = {n_regressioni}")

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
        print(f"\n[v2] Tra i {n_rischio_tot} passi a rischio, la vera maggioranza (dopo escalation) "
              f"ha sostituito il greedy in {n_azionati2} casi")
        print(f"[v2] Correzioni: {n_correzioni2}  |  Regressioni: {n_regressioni2}")


if __name__ == "__main__":
    main()
