#!/usr/bin/env python3
"""Punto 3 della roadmap "metacognizione umana" (vedi memoria
calibrazione-llm-metacognizione-umana): feedback ESTERNO/verifica reale,
invece di fidarsi del modello (punto 1, confidenza/self-consistency) o di
rifare la stessa domanda al modello più volte (punto 2, resampling+voto).

Motivazione: in 07-ciclo-controllo/ il resampling lasciava ~13/16 passi
flaggati genuinamente irrisolti anche dopo l'escalation — la self-consistency
non basta quando il modello è sistematicamente diviso, non solo rumoroso.
Qui si cambia tipo di segnale: invece di chiedere ancora al modello,
si fa VERIFICARE A PYTHON l'aritmetica che il modello dice di aver fatto.

Si applica solo alla categoria "Matematica" di benchmark_passi.json (la
Logica non ha un'espressione numerica da ricalcolare in questo modo — primo
giro scope-ato così deliberatamente, vedi README). Per ciascuno dei 2 passi
si chiede al modello non solo il risultato ma anche l'ESPRESSIONE aritmetica
usata (es. "4*3+2"); Python la valuta con un parser ad-hoc che accetta SOLO
numeri e operatori (mai eval() su testo del modello, che sarebbe code
injection). Se il valore calcolato da Python non coincide con il numero
dichiarato dal modello, il passo è "incoerente" e si usa il valore calcolato
da Python come correzione — zero richieste aggiuntive al modello, a
differenza del resampling di 07-ciclo-controllo/.
"""
import argparse
import ast
import csv
import json
import operator
import re
import sys
from pathlib import Path

import requests

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR.parent / "00-raccolta-dati"))
from run_calibrazione import avvia_server, ferma_server, chat, risposta_corretta  # noqa: E402

SYSTEM_GRANULARE_ESPR = (
    "Risolvi il problema ESATTAMENTE nei due passi indicati nella domanda, nell'ordine dato. "
    "Per ciascuno dei due passi scrivi: l'espressione aritmetica usata (SOLO cifre e operatori "
    "+ - * / //, senza simboli di valuta né testo, es. \"4*3+2\"), il risultato numerico di "
    "quell'espressione, e quanto sei sicuro SOLO di quel singolo passo (0-100). Rispondi SOLO "
    "con un oggetto JSON valido, in questo formato esatto, con ESATTAMENTE 2 elementi "
    'nell\'array "passi": {"passi": [{"espressione": "...", "risultato": "...", "confidenza": NN}, '
    '{"espressione": "...", "risultato": "...", "confidenza": NN}]}. Nessun testo prima o dopo il JSON.'
)

OPERATORI = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def valuta_espressione(expr):
    """Valuta in modo sicuro un'espressione aritmetica scritta dal modello:
    MAI eval() su testo arbitrario (code injection). Accetta solo numeri,
    parentesi e i pochi operatori in OPERATORI; qualunque altro nodo AST
    (nomi, chiamate, attributi, ...) fa fallire la valutazione."""
    if not expr or len(expr) > 60:
        return None
    try:
        albero = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def visita(nodo):
        if isinstance(nodo, ast.Expression):
            return visita(nodo.body)
        if isinstance(nodo, ast.Constant) and isinstance(nodo.value, (int, float)) and not isinstance(nodo.value, bool):
            return nodo.value
        if isinstance(nodo, ast.BinOp) and type(nodo.op) in OPERATORI:
            return OPERATORI[type(nodo.op)](visita(nodo.left), visita(nodo.right))
        if isinstance(nodo, ast.UnaryOp) and type(nodo.op) in OPERATORI:
            return OPERATORI[type(nodo.op)](visita(nodo.operand))
        raise ValueError("nodo AST non permesso")

    try:
        return visita(albero)
    except (ValueError, ZeroDivisionError, TypeError, OverflowError):
        return None


def numero_quasi_uguale(a, b, tolleranza=1e-6):
    try:
        return abs(float(a) - float(b)) < tolleranza
    except (TypeError, ValueError):
        return False


def chiedi_granulare_espr(porta, domanda, n_passi=2, temperature=0.0):
    messages = [{"role": "system", "content": SYSTEM_GRANULARE_ESPR}, {"role": "user", "content": domanda}]
    try:
        data = chat(porta, messages, temperature=temperature, max_tokens=350)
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
        out = []
        for p in passi:
            risultato = p.get("risultato")
            espressione = p.get("espressione")
            confidenza = max(0, min(100, int(p.get("confidenza"))))
            out.append((str(risultato) if risultato is not None else None,
                        str(espressione) if espressione is not None else None,
                        confidenza))
        return out
    except (json.JSONDecodeError, ValueError, TypeError, KeyError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True, help="Percorso del file .gguf")
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--benchmark",
                     default=str(QUESTO_DIR.parent / "06-introspezione-granulare" / "benchmark_passi.json"))
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    tutte = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    domande = [d for d in tutte if d["categoria"] == "Matematica"]
    output = args.output or str(QUESTO_DIR / f"risultati_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_{args.etichetta}.log"

    print(f"Accendo {args.etichetta} ({Path(args.modello).name}) sulla porta {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server pronto. Verifica esterna su {len(domande)} domande di Matematica.\n")

    righe = []
    try:
        for i, item in enumerate(domande, 1):
            domanda = item["domanda"]
            passi_attesi = item["passi_attesi"]
            n_passi = len(passi_attesi)
            print(f"[{i}/{len(domande)}] {domanda}")
            try:
                passi = chiedi_granulare_espr(args.porta, domanda, n_passi=n_passi)
            except requests.RequestException as e:
                print(f"    ! errore di rete, salto questa domanda: {e}")
                continue

            riga = {"id": item["id"], "categoria": item["categoria"], "domanda": domanda, "modello": args.etichetta}
            if passi is None:
                print("    ! parsing fallito, riga vuota")
                for n in range(1, n_passi + 1):
                    for suffisso in ("risultato", "espressione", "valore_calcolato", "coerente",
                                     "greedy_corretto", "controllo_corretto"):
                        riga[f"passo{n}_{suffisso}"] = ""
                righe.append(riga)
                continue

            for n, (risultato, espressione, confidenza) in enumerate(passi, 1):
                idx = n - 1
                valore_calcolato = valuta_espressione(espressione)
                coerente = (
                    valore_calcolato is not None and risultato is not None
                    and numero_quasi_uguale(valore_calcolato, risultato)
                )
                corretto_greedy = risposta_corretta(risultato, passi_attesi[idx]) if risultato else False
                if not coerente and valore_calcolato is not None:
                    risultato_controllo = str(valore_calcolato)
                else:
                    risultato_controllo = risultato
                corretto_controllo = risposta_corretta(risultato_controllo, passi_attesi[idx]) if risultato_controllo else False

                riga[f"passo{n}_risultato"] = risultato if risultato is not None else ""
                riga[f"passo{n}_espressione"] = espressione if espressione is not None else ""
                riga[f"passo{n}_valore_calcolato"] = valore_calcolato if valore_calcolato is not None else ""
                riga[f"passo{n}_coerente"] = int(coerente)
                riga[f"passo{n}_greedy_corretto"] = int(corretto_greedy)
                riga[f"passo{n}_controllo_corretto"] = int(corretto_controllo)
                print(f"    passo {n}: risultato='{risultato}' espr='{espressione}' -> python={valore_calcolato} "
                      f"coerente={coerente} | greedy_corretto={int(corretto_greedy)} "
                      f"controllo_corretto={int(corretto_controllo)}")
            righe.append(riga)
    finally:
        print("\nSpengo il modello...")
        ferma_server(proc)

    if not righe:
        print("Nessun risultato raccolto.")
        sys.exit(1)

    n_passi_max = max(len(item["passi_attesi"]) for item in domande)
    campi = ["id", "categoria", "domanda", "modello"]
    for n in range(1, n_passi_max + 1):
        campi += [f"passo{n}_risultato", f"passo{n}_espressione", f"passo{n}_valore_calcolato",
                  f"passo{n}_coerente", f"passo{n}_greedy_corretto", f"passo{n}_controllo_corretto"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campi)
        writer.writeheader()
        writer.writerows(righe)
    print(f"Salvato: {output}")


if __name__ == "__main__":
    main()
