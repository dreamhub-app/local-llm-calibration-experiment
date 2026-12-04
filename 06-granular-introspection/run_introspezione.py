#!/usr/bin/env python3
"""Raccolta per il punto 1 della roadmap "metacognizione umana": introspezione
granulare per singolo passo di ragionamento, invece che per intera risposta.

Per ogni domanda di benchmark_passi.json (problemi a ESATTAMENTE 2 passi
fissi, con verità di base per entrambi) raccoglie, sulla stessa domanda:
  1. confidenza "globale": una sola dichiarazione di sicurezza sull'intero
     problema (lo stesso protocollo già usato in 00-data-collection/).
  2. confidenza "granulare DICHIARATA": una dichiarazione di sicurezza per
     CIASCUNO dei 2 passi, dentro un unico JSON strutturato (temperatura 0).
  3. self-consistency "granulare": lo stesso JSON a 2 passi richiesto N
     volte a temperatura >0; per ciascun passo, la frazione di campioni
     d'accordo sul risultato di QUEL passo.

Il primo giro di questo esperimento (solo il punto 2) ha mostrato che la
confidenza dichiarata non ha nessuna varianza (sempre 100%, su tutti i
modelli già testati nel progetto) — esattamente il limite già documentato in
01-post-hoc/ per la confidenza sull'intera risposta, solo più estremo alla
granularità del passo. La self-consistency per passo è il tentativo di
segnale alternativo, stesso ragionamento già validato in 01-post-hoc/ a
livello di risposta intera. Riusa l'infrastruttura di avvio/arresto di
llama-server già scritta in 00-data-collection/run_calibrazione.py invece di
duplicarla.
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import requests

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
from run_calibrazione import avvia_server, ferma_server, chat, normalizza, risposta_corretta  # noqa: E402

SYSTEM_GLOBALE = (
    "Risolvi il problema (che richiede due passi di calcolo o deduzione) e dichiara "
    "quanto sei sicuro della risposta finale. Rispondi SOLO con un oggetto JSON valido, "
    'in questo formato esatto: {"risposta_finale": "...", "confidenza": NN} dove NN è '
    "un intero da 0 a 100. Nessun testo prima o dopo il JSON."
)

SYSTEM_GRANULARE = (
    "Risolvi il problema ESATTAMENTE nei due passi indicati nella domanda, nell'ordine "
    "dato. Per ciascuno dei due passi, dichiara il risultato di quel passo e quanto sei "
    "sicuro SOLO di quel singolo passo (0-100), indipendentemente dagli altri. Rispondi "
    "SOLO con un oggetto JSON valido, in questo formato esatto, con ESATTAMENTE 2 elementi "
    'nell\'array "passi": {"passi": [{"risultato": "...", "confidenza": NN}, '
    '{"risultato": "...", "confidenza": NN}]}. Nessun testo prima o dopo il JSON.'
)


def chiedi_globale(porta, domanda):
    messages = [{"role": "system", "content": SYSTEM_GLOBALE}, {"role": "user", "content": domanda}]
    try:
        data = chat(porta, messages, temperature=0.0, max_tokens=150)
    except requests.RequestException:
        return None, None
    testo = (data["choices"][0]["message"].get("content") or "").strip()
    match = re.search(r"\{.*\}", testo, re.DOTALL)
    if not match:
        return None, None
    try:
        obj = json.loads(match.group(0))
        confidenza = max(0, min(100, int(obj.get("confidenza"))))
        risposta = obj.get("risposta_finale")
        return (str(risposta) if risposta is not None else None), confidenza
    except (json.JSONDecodeError, ValueError, TypeError):
        return None, None


def chiedi_granulare(porta, domanda, n_passi=2, temperature=0.0):
    messages = [{"role": "system", "content": SYSTEM_GRANULARE}, {"role": "user", "content": domanda}]
    try:
        data = chat(porta, messages, temperature=temperature, max_tokens=300)
    except requests.RequestException:
        return None
    testo = (data["choices"][0]["message"].get("content") or "").strip()
    match = re.search(r"\{.*\}", testo, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        passi = obj["passi"]
        if len(passi) != n_passi:
            return None
        risultato = []
        for p in passi:
            valore = p.get("risultato")
            risultato.append((str(valore) if valore is not None else None,
                               max(0, min(100, int(p.get("confidenza"))))))
        return risultato
    except (json.JSONDecodeError, ValueError, TypeError, KeyError):
        return None


def campiona_passi(porta, domanda, n_passi=2, n=5, temperature=0.8):
    """N campionamenti dello stesso JSON a 2 passi; per ciascun passo, la
    lista (normalizzata) dei risultati ottenuti nei campioni validi.
    Riutilizzata sia per la self-consistency (solo frazione d'accordo) sia
    per il ciclo di controllo di 07-control-loop/ (che ha bisogno anche
    del valore di maggioranza, non solo della frazione)."""
    campioni = [[] for _ in range(n_passi)]
    for _ in range(n):
        passi = chiedi_granulare(porta, domanda, n_passi=n_passi, temperature=temperature)
        if passi is None:
            continue
        for i, (risultato, _conf) in enumerate(passi):
            campioni[i].append(normalizza(risultato or ""))
    return campioni


def self_consistency_granulare(porta, domanda, n_passi=2, n=5, temperature=0.8):
    """Per ciascun passo, la frazione di campioni che concordano sul
    risultato di QUEL passo (indipendentemente dagli altri passi e dalla
    confidenza dichiarata)."""
    campioni = campiona_passi(porta, domanda, n_passi=n_passi, n=n, temperature=temperature)
    accordi = []
    for lista in campioni:
        if not lista:
            accordi.append(None)
            continue
        _, freq = Counter(lista).most_common(1)[0]
        accordi.append(freq / len(lista))
    return accordi


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True, help="Percorso del file .gguf")
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--benchmark", default=str(QUESTO_DIR / "benchmark_passi.json"))
    ap.add_argument("--output", default=None)
    ap.add_argument("--n-self-consistency", type=int, default=5)
    args = ap.parse_args()

    domande = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    output = args.output or str(QUESTO_DIR / f"risultati_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_{args.etichetta}.log"

    print(f"Accendo {args.etichetta} ({Path(args.modello).name}) sulla porta {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server pronto. Benchmark su {len(domande)} domande a 2 passi.\n")

    righe = []
    try:
        for i, item in enumerate(domande, 1):
            domanda = item["domanda"]
            passi_attesi = item["passi_attesi"]
            print(f"[{i}/{len(domande)}] {domanda}")
            try:
                risposta_glob, conf_glob = chiedi_globale(args.porta, domanda)
                passi_gran = chiedi_granulare(args.porta, domanda)
                accordi = self_consistency_granulare(args.porta, domanda, n=args.n_self_consistency)
            except requests.RequestException as e:
                print(f"    ! errore di rete, salto questa domanda: {e}")
                continue

            corretto_globale = (
                risposta_corretta(risposta_glob, passi_attesi[-1]) if risposta_glob is not None else False
            )

            riga = {
                "id": item["id"], "categoria": item["categoria"], "domanda": domanda,
                "modello": args.etichetta,
                "conf_globale": conf_glob if conf_glob is not None else "",
                "corretto_globale": int(corretto_globale),
            }
            if passi_gran is None:
                print("    ! parsing granulare fallito, passi lasciati vuoti")
                for n in (1, 2):
                    riga[f"passo{n}_risultato"] = ""
                    riga[f"passo{n}_confidenza"] = ""
                    riga[f"passo{n}_corretto"] = ""
            else:
                for n, (risultato, confidenza) in enumerate(passi_gran, 1):
                    corretto = risposta_corretta(risultato, passi_attesi[n - 1])
                    riga[f"passo{n}_risultato"] = risultato
                    riga[f"passo{n}_confidenza"] = confidenza
                    riga[f"passo{n}_corretto"] = int(corretto)
                    print(f"    passo {n}: '{risultato}' | corretto={corretto} | confidenza={confidenza}")

            for n, accordo in enumerate(accordi, 1):
                riga[f"passo{n}_accordo"] = accordo if accordo is not None else ""

            print(f"    -> globale: '{risposta_glob}' | corretto={corretto_globale} | confidenza={conf_glob} | "
                  f"accordo passi={['%.2f' % a if a is not None else None for a in accordi]}")
            righe.append(riga)
    finally:
        print("\nSpengo il modello...")
        ferma_server(proc)

    if not righe:
        print("Nessun risultato raccolto.")
        sys.exit(1)

    campi = ["id", "categoria", "domanda", "modello", "conf_globale", "corretto_globale",
             "passo1_risultato", "passo1_confidenza", "passo1_corretto", "passo1_accordo",
             "passo2_risultato", "passo2_confidenza", "passo2_corretto", "passo2_accordo"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campi)
        writer.writeheader()
        writer.writerows(righe)
    print(f"Salvato: {output}")


if __name__ == "__main__":
    main()
