#!/usr/bin/env python3
"""Analisi POST-HOC (nessuna nuova chiamata al modello) sui CSV già raccolti
da livello4_esecuzione.py: la propagazione del valore CORRETTO del passo 1
(invece di quello dichiarato dal modello) dentro l'espressione del passo 2,
stessa idea già validata per la Logica ("giorni", vedi README principale,
sezione v2) -- qui applicata per la prima volta a Matematica.

Si attiva solo quando:
  - il passo 1 è stato corretto (passo1_coerente=0, cioè il modello aveva
    dichiarato un risultato diverso dalla propria espressione), E
  - l'espressione del passo 2 contiene (come numero intero, non come
    sottostringa di un numero più lungo) il valore DICHIARATO del passo 1.

In quel caso si sostituisce nell'espressione il valore dichiarato con quello
corretto da Python, e si ri-valuta. Non tocca mai i casi dove il passo 2 era
già coerente (per costruzione non introduce regressioni), né i casi dove il
passo 1 era già corretto (propagare un valore identico non cambia nulla).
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
        print("uso: python3 propaga_livello4.py risultati_livello4_<etichetta>.csv")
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

    print(f"{path.name}: {tot} domande valide sul passo 2.\n")
    print(f"livello 3 (verifica esterna, senza propagazione): {liv3_ok}/{tot} = {liv3_ok/tot:.1%}")
    print(f"livello 3b (+ propagazione valore corretto p1->p2): {liv3b_ok}/{tot} = {liv3b_ok/tot:.1%}")
    print(f"propagazione applicata in {applicata} casi "
          f"({correzioni_propagazione} correzioni, {regressioni_propagazione} regressioni)\n")
    for id_, prima, dopo, ok_prima, ok_dopo in dettagli:
        print(f"  {id_}: '{prima}' -> '{dopo}'  (liv3 corretto={int(ok_prima)} -> liv3b corretto={int(ok_dopo)})")


if __name__ == "__main__":
    main()
