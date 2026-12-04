#!/usr/bin/env python3
"""Ingerisce uno o più CSV di 00-data-collection/ nello store persistente
(memoria.db). Idempotente: si può rilanciare sullo stesso CSV o su CSV
diversi quante volte si vuole, ogni (modello, id_domanda) sovrascrive solo
se stesso.
"""
import argparse
import csv
from pathlib import Path

from memoria import connetti, registra_risposta

QUESTO_DIR = Path(__file__).resolve().parent


def float_o_none(valore):
    if valore is None or valore == "":
        return None
    return float(valore)


def ingerisci_csv(conn, csv_path):
    n = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        for riga in csv.DictReader(f):
            registra_risposta(
                conn,
                modello=riga["modello"],
                domanda_id=riga["id"],
                categoria=riga["categoria"],
                corretto=int(riga["corretto"]),
                confidenza_dichiarata=float_o_none(riga.get("confidenza_dichiarata")),
                entropia=float_o_none(riga.get("entropia")),
                self_consistency=float_o_none(riga.get("self_consistency")),
            )
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", nargs="+", help="Uno o più file risultati_*.csv")
    args = ap.parse_args()

    conn = connetti()
    try:
        for percorso in args.csv:
            n = ingerisci_csv(conn, percorso)
            print(f"{percorso}: {n} righe ingerite/aggiornate")
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    main()
