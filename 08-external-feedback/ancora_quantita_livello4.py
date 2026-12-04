#!/usr/bin/env python3
"""Analisi POST-HOC (nessuna nuova chiamata al modello) che prova un
possibile fix per il "tipo B" del residuo isolato in propaga_livello4.py:
casi dove il passo 2 è incoerente non perché un numero è stato ricopiato
male (tipo A, risolto dalla propagazione), ma perché l'espressione OMETTE
un'intera operazione -- usa una quantità grezza del problema (es. "222",
il numero di lotti) al posto del prodotto già calcolato al passo 1 (es.
"7326").

Idea: se il valore CORRETTO del passo 1 non appare da nessuna parte
nell'espressione del passo 2, e invece vi appare -- come termine isolato,
non moltiplicato -- uno dei numeri grezzi della domanda (diverso dal valore
del passo 1), è plausibile che quel numero sia un surrogato sbagliato del
valore del passo 1. Si prova a sostituirlo e si ri-valuta.

A differenza della propagazione (tipo A, dove si sa con certezza qual è il
valore giusto perché è lo stesso identico numero dichiarato al passo 1,
solo non riportato correttamente), qui si EURISTICA: si assume che il
modello intendesse usare il risultato del passo 1 ma abbia scritto invece
uno degli input grezzi della domanda. Va quindi testata onestamente per
regressioni su TUTTE le domande, non solo sui casi residui già noti.
"""
import ast
import csv
import json
import re
import sys
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR))
from verifica_esterna import valuta_espressione, numero_quasi_uguale  # noqa: E402

sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
from run_calibrazione import risposta_corretta  # noqa: E402


def numeri_grezzi_domanda(domanda):
    return {int(n) for n in re.findall(r"\d+", domanda)}


def termini_additivi_isolati(espressione):
    """I numeri che compaiono come termine autonomo (non moltiplicato) a
    livello Add/Sub di primo livello nell'espressione -- es. in
    "222+128*56" solo 222 (128 e 56 sono dentro una moltiplicazione)."""
    try:
        albero = ast.parse(espressione, mode="eval").body
    except SyntaxError:
        return []

    isolati = []

    def visita(nodo):
        if isinstance(nodo, ast.BinOp) and isinstance(nodo.op, (ast.Add, ast.Sub)):
            visita(nodo.left)
            visita(nodo.right)
        elif isinstance(nodo, ast.Constant) and isinstance(nodo.value, (int, float)):
            isolati.append(nodo.value)
        # un nodo Mult/Div a questo livello non è un termine isolato: si ignora.

    visita(albero)
    return isolati


def prova_ancora_quantita(espressione, risultato_dichiarato, valore_corretto_p1, numeri_domanda):
    if valore_corretto_p1 is None:
        return espressione, False
    pattern_p1 = r"(?<!\d)" + re.escape(str(valore_corretto_p1)) + r"(?!\d)"
    if re.search(pattern_p1, espressione):
        return espressione, False  # il valore del passo 1 c'è già, non è "tipo B"

    isolati = termini_additivi_isolati(espressione)
    candidati = [n for n in isolati if n in numeri_domanda and n != valore_corretto_p1]
    if len(candidati) != 1:
        return espressione, False  # ambiguo o assente, non si tocca nulla

    candidato = candidati[0]
    pattern = r"(?<!\d)" + re.escape(str(candidato)) + r"(?!\d)"
    nuova, n = re.subn(pattern, str(valore_corretto_p1), espressione, count=1)
    return nuova, n > 0


def main():
    if len(sys.argv) != 2:
        print("uso: python3 ancora_quantita_livello4.py risultati_livello4_<etichetta>.csv")
        sys.exit(1)
    path = Path(sys.argv[1])
    bench = {x["id"]: x for x in json.loads(
        (QUESTO_DIR / "benchmark_livello4.json").read_text(encoding="utf-8"))}

    with open(path, encoding="utf-8") as f:
        righe = list(csv.DictReader(f))

    tot = liv3_ok = liv3c_ok = applicata = correzioni = regressioni = 0
    dettagli = []
    for r in righe:
        if r["passo2_risultato"] == "":
            continue
        tot += 1
        atteso_p2 = bench[r["id"]]["passi_attesi"][1]
        liv3_ok_riga = r["passo2_livello3_corretto"] == "1"
        liv3_ok += liv3_ok_riga

        numeri_domanda = numeri_grezzi_domanda(r["domanda"])
        valore_p1 = r["passo1_valore_calcolato"] or None
        # passo2_espressione può già contenere l'annotazione "[propagato:...]"
        # della propagazione (tipo A): si lavora sulla versione già propagata.
        espr_base = r["passo2_espressione"].split("[propagato:")[-1].rstrip("]") \
            if "[propagato:" in r["passo2_espressione"] else r["passo2_espressione"]

        nuova_espr, applicata_qui = prova_ancora_quantita(
            espr_base, r["passo2_risultato"], valore_p1, numeri_domanda)

        if applicata_qui:
            applicata += 1
            valore_nuovo = valuta_espressione(nuova_espr)
            coerente_nuova = (
                valore_nuovo is not None
                and numero_quasi_uguale(valore_nuovo, r["passo2_risultato"])
            )
            risultato_liv3c = str(valore_nuovo) if (not coerente_nuova and valore_nuovo is not None) else r["passo2_risultato"]
        else:
            risultato_liv3c = (
                r["passo2_valore_calcolato"]
                if r["passo2_coerente"] == "0" and r["passo2_valore_calcolato"]
                else r["passo2_risultato"]
            )

        liv3c_ok_riga = risposta_corretta(risultato_liv3c, atteso_p2) if risultato_liv3c else False
        liv3c_ok += liv3c_ok_riga
        if applicata_qui:
            dettagli.append((r["id"], espr_base, nuova_espr, liv3_ok_riga, liv3c_ok_riga))
        if not liv3_ok_riga and liv3c_ok_riga:
            correzioni += 1
        if liv3_ok_riga and not liv3c_ok_riga:
            regressioni += 1

    print(f"{path.name}: {tot} domande valide sul passo 2.\n")
    print(f"livello 3 (verifica esterna + propagazione, se già applicata): {liv3_ok}/{tot} = {liv3_ok/tot:.1%}")
    print(f"livello 3c (+ ancora quantità grezza): {liv3c_ok}/{tot} = {liv3c_ok/tot:.1%}")
    print(f"euristica applicata in {applicata} casi ({correzioni} correzioni, {regressioni} regressioni)\n")
    for id_, prima, dopo, ok_prima, ok_dopo in dettagli:
        print(f"  {id_}: '{prima}' -> '{dopo}'  (liv3 corretto={int(ok_prima)} -> liv3c corretto={int(ok_dopo)})")


if __name__ == "__main__":
    main()
