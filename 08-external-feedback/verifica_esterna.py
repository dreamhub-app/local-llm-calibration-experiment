#!/usr/bin/env python3
"""Roadmap point 3, "human metacognition" (see the calibrazione-llm-
metacognizione-umana memory): EXTERNAL feedback/real verification,
instead of trusting the model (point 1, confidence/self-consistency)
or asking the model the same question again multiple times (point 2,
resampling+vote).

Motivation: in 07-control-loop/, resampling left ~13/16 flagged steps
genuinely unresolved even after escalation — self-consistency isn't
enough when the model is systematically split, not just noisy. Here
the type of signal changes: instead of asking the model again, PYTHON
VERIFIES the arithmetic the model says it performed.

Only applies to the "Matematica" category of benchmark_passi.json
(Logica has no numeric expression to recompute this way — the first
pass is deliberately scoped this way, see README). For each of the 2
steps, the model is asked not just for the result but also for the
arithmetic EXPRESSION used (e.g. "4*3+2"); Python evaluates it with an
ad-hoc parser that accepts ONLY numbers and operators (never eval() on
model text, which would be code injection). If the value Python
computes doesn't match the number the model declared, the step is
"incoherent" and Python's computed value is used as the correction —
zero additional requests to the model, unlike 07-control-loop/'s
resampling.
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
sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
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
    """Safely evaluates an arithmetic expression written by the model:
    NEVER eval() on arbitrary text (code injection). Accepts only
    numbers, parentheses and the few operators in OPERATORI; any other
    AST node (names, calls, attributes, ...) fails the evaluation."""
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
        raise ValueError("AST node not allowed")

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
    ap.add_argument("--modello", required=True, help="Path to the .gguf file")
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--benchmark",
                     default=str(QUESTO_DIR.parent / "06-granular-introspection" / "benchmark_passi.json"))
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    tutte = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    domande = [d for d in tutte if d["categoria"] == "Matematica"]
    output = args.output or str(QUESTO_DIR / f"risultati_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_{args.etichetta}.log"

    print(f"Starting {args.etichetta} ({Path(args.modello).name}) on port {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server ready. External verification on {len(domande)} Matematica questions.\n")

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
                print(f"    ! network error, skipping this question: {e}")
                continue

            riga = {"id": item["id"], "categoria": item["categoria"], "domanda": domanda, "modello": args.etichetta}
            if passi is None:
                print("    ! parsing failed, empty row")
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
                print(f"    step {n}: result='{risultato}' expr='{espressione}' -> python={valore_calcolato} "
                      f"coherent={coerente} | greedy_correct={int(corretto_greedy)} "
                      f"control_correct={int(corretto_controllo)}")
            righe.append(riga)
    finally:
        print("\nShutting down the model...")
        ferma_server(proc)

    if not righe:
        print("No results collected.")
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
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
