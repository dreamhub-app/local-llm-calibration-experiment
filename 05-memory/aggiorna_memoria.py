#!/usr/bin/env python3
"""Ingests one or more CSVs from 00-data-collection/ into the persistent
store (memoria.db). Idempotent: can be rerun on the same CSV or on
different CSVs as many times as needed, each (model, question_id) only
ever overwrites itself.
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
    ap.add_argument("csv", nargs="+", help="One or more risultati_*.csv files")
    args = ap.parse_args()

    conn = connetti()
    try:
        for percorso in args.csv:
            n = ingerisci_csv(conn, percorso)
            print(f"{percorso}: {n} rows ingested/updated")
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    main()
