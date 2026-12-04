#!/usr/bin/env python3
"""POST-HOC analysis (no new model calls) on CSVs already collected by
livello4_esecuzione.py: propagating step 1's CORRECT value (instead of
the one declared by the model) inside step 2's expression, the same
idea already validated for Logica ("giorni", see the main README's v2
section) -- here applied to Matematica for the first time.

Only triggers when:
  - step 1 was corrected (passo1_coerente=0, i.e. the model had
    declared a result different from its own expression), AND
  - step 2's expression contains (as a whole number, not as a
    substring of a longer number) step 1's DECLARED value.

In that case the declared value is substituted in the expression with
Python's corrected one, and re-evaluated. Never touches cases where
step 2 was already coherent (by construction introduces no
regressions), nor cases where step 1 was already correct (propagating
an identical value changes nothing).
"""
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verifica_esterna import valuta_espressione, numero_quasi_uguale  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "00-data-collection"))
from run_calibrazione import risposta_corretta  # noqa: E402


def propaga(espressione, valore_dichiarato_p1, valore_corretto_p1):
    if valore_dichiarato_p1 == valore_corretto_p1:
        return espressione, False
    pattern = r"(?<!\d)" + re.escape(str(valore_dichiarato_p1)) + r"(?!\d)"
    nuova, n = re.subn(pattern, str(valore_corretto_p1), espressione)
    return nuova, n > 0


def main():
    if len(sys.argv) != 2:
        print("usage: python3 propaga_livello4.py risultati_livello4_<etichetta>.csv")
        sys.exit(1)
    path = Path(sys.argv[1])
    import json
    bench = {x["id"]: x for x in json.loads(
        (Path(__file__).resolve().parent / "benchmark_livello4.json").read_text(encoding="utf-8"))}

    with open(path, encoding="utf-8") as f:
        righe = list(csv.DictReader(f))

    tot = liv3_ok = liv3b_ok = correzioni_propagazione = regressioni_propagazione = applicata = 0
    dettagli = []
    for r in righe:
        if r["passo2_risultato"] == "":
            continue
        tot += 1
        atteso_p2 = bench[r["id"]]["passi_attesi"][1]
        liv3_ok_riga = r["passo2_livello3_corretto"] == "1"
        liv3_ok += liv3_ok_riga

        if r["passo1_coerente"] == "0" and r["passo1_risultato"] and r["passo1_valore_calcolato"]:
            nuova_espr, applicata_qui = propaga(
                r["passo2_espressione"], r["passo1_risultato"], r["passo1_valore_calcolato"])
        else:
            nuova_espr, applicata_qui = r["passo2_espressione"], False

        if applicata_qui:
            applicata += 1
            valore_propagato = valuta_espressione(nuova_espr)
            coerente_prop = (
                valore_propagato is not None
                and numero_quasi_uguale(valore_propagato, r["passo2_risultato"])
            )
            if not coerente_prop and valore_propagato is not None:
                risultato_liv3b = str(valore_propagato)
            else:
                risultato_liv3b = r["passo2_risultato"]
        else:
            risultato_liv3b = (
                r["passo2_valore_calcolato"]
                if r["passo2_coerente"] == "0" and r["passo2_valore_calcolato"]
                else r["passo2_risultato"]
            )

        liv3b_ok_riga = risposta_corretta(risultato_liv3b, atteso_p2) if risultato_liv3b else False
        liv3b_ok += liv3b_ok_riga
        if applicata_qui:
            dettagli.append((r["id"], r["passo2_espressione"], nuova_espr, liv3_ok_riga, liv3b_ok_riga))
        if not liv3_ok_riga and liv3b_ok_riga:
            correzioni_propagazione += 1
        if liv3_ok_riga and not liv3b_ok_riga:
            regressioni_propagazione += 1

    print(f"{path.name}: {tot} valid questions on step 2.\n")
    print(f"level 3 (external verification, no propagation): {liv3_ok}/{tot} = {liv3_ok/tot:.1%}")
    print(f"level 3b (+ propagating corrected step1->step2 value): {liv3b_ok}/{tot} = {liv3b_ok/tot:.1%}")
    print(f"propagation applied in {applicata} cases "
          f"({correzioni_propagazione} corrections, {regressioni_propagazione} regressions)\n")
    for id_, prima, dopo, ok_prima, ok_dopo in dettagli:
        print(f"  {id_}: '{prima}' -> '{dopo}'  (lvl3 correct={int(ok_prima)} -> lvl3b correct={int(ok_dopo)})")


if __name__ == "__main__":
    main()
