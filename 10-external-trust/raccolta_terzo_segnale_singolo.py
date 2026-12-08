#!/usr/bin/env python3
"""Re-tests the third signal (flag_verifica) on a benchmark with REAL
accuracy variance for Qwen3.5-4B/9B, after `raccolta_terzo_segnale.py`'s
first attempt turned out degenerate for both (0% correct on
`livello4`'s raw single-shot call -- no error variance to validate
against). Root cause found investigating it: `chiedi_risposta_terse`'s
60-token cap, combined with a model that keeps "showing its work" on a
2-STEP question despite the terse instruction, makes the raw call's
correctness genuinely UNSTABLE across reruns (a sanity check against
`08-external-feedback/risultati_livello4_lfm3_v3.csv` found LFM3's own
raw accuracy swung 3.3% -> 36% between two runs on the exact same
questions/model/temperature=0 -- truncation lands wherever thread-
interleaved float non-determinism happens to put it, not a stable
ground truth). The fix isn't a different 2-step benchmark: it's going
back to SINGLE-step questions, where this project's terse-call ground
truth is already known to be stable (it's the same mechanism
`00-data-collection/`'s original 240-question benchmark has used
throughout, with reproducible numbers across sessions).

Benchmark: a hand-picked, expression-verifiable subset of
`00-data-collection/benchmark.json`'s Matematica questions (32/40 --
excludes "fattoriale", not expressible with the safe AST evaluator's
operator set, and 4 word problems with unit conversions too ambiguous
to parse a single canonical expression from). For LFM3 and Qwen3.5-9B,
`corretto`/`confidenza_dichiarata`/`self_consistency` are REUSED from
the already-collected, already-validated `risultati_lfm3.csv` /
`risultati_qwen35.csv` (zero new calls -- same stable ground truth the
rest of the project relies on). Qwen3.5-4B was never run on this
benchmark, so it gets a fresh terse+confidence+margin pass. All three
models get ONE NEW call each: a single-step "state the expression"
check (`SYSTEM_SINGOLO_ESPR`), Python-verified the same way as
`verifica_esterna.py`'s 2-step version but for n=1."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
RACCOLTA_DIR = QUESTO_DIR.parent / "00-data-collection"
sys.path.insert(0, str(RACCOLTA_DIR))
sys.path.insert(0, str(QUESTO_DIR.parent / "08-external-feedback"))
from run_calibrazione import (  # noqa: E402
    avvia_server, ferma_server, chat, chiedi_risposta_terse, chiedi_confidenza,
    self_consistency, risposta_corretta,
)
from verifica_esterna import valuta_espressione, numero_quasi_uguale  # noqa: E402

# IDs whose question is expressible as a single arithmetic expression with
# the safe evaluator's operator set (+ - * / // % ** only, no functions):
# excludes "fattoriale" (m08/m18/m28/m38, no factorial operator available)
# and word problems needing a unit conversion the model might phrase several
# equally valid ways (m10/m20/m30/m40, speed/time/weight).
ID_VERIFICABILI = {
    "m01", "m02", "m03", "m04", "m05", "m06", "m07",
    "m09", "m11", "m12", "m13", "m14", "m15", "m16", "m17", "m19",
    "m21", "m22", "m23", "m24", "m25", "m26", "m27", "m29",
    "m31", "m32", "m33", "m34", "m35", "m36", "m37", "m39",
}

SYSTEM_SINGOLO_ESPR = (
    "Risolvi il problema e scrivi l'espressione aritmetica che porta al risultato finale "
    "(SOLO cifre, operatori + - * / // % ** e parentesi, senza simboli di valuta, percentuale o testo, "
    'es. "4*3+2" oppure "169**0.5" per una radice quadrata), il risultato numerico di quell\'espressione, '
    "e quanto sei sicuro della risposta (0-100). Rispondi SOLO con un oggetto JSON valido, in questo "
    'formato esatto: {"espressione": "...", "risultato": "...", "confidenza": NN}. '
    "Nessun testo prima o dopo il JSON."
)


def chiedi_espressione_singola(porta, domanda, temperature=0.0):
    messages = [{"role": "system", "content": SYSTEM_SINGOLO_ESPR}, {"role": "user", "content": domanda}]
    try:
        data = chat(porta, messages, temperature=temperature, max_tokens=150)
    except Exception:
        return None
    testo = (data["choices"][0]["message"].get("content") or "").strip()
    match = re.search(r"\{.*\}", testo, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        risultato = obj.get("risultato")
        espressione = obj.get("espressione")
        return (str(risultato) if risultato is not None else None,
                str(espressione) if espressione is not None else None)
    except (json.JSONDecodeError, TypeError):
        return None


def carica_esistenti(csv_path, id_set):
    out = {}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if r["id"] in id_set:
                out[r["id"]] = {
                    "corretto": int(r["corretto"]),
                    "confidenza_dichiarata": r["confidenza_dichiarata"],
                    "margine": r["self_consistency"],
                }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True, help="Path to the .gguf file")
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--benchmark", default=str(RACCOLTA_DIR / "benchmark.json"))
    ap.add_argument("--csv-esistente", default=None,
                     help="If given, reuses corretto/confidenza/margine from this CSV instead of "
                          "making new calls for them -- still makes ONE new call per question for "
                          "flag_verifica (not in the old CSV).")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    tutte = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    domande = [d for d in tutte if d["id"] in ID_VERIFICABILI]
    output = args.output or str(QUESTO_DIR / f"risultati_terzo_segnale_singolo_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_terzo_segnale_singolo_{args.etichetta}.log"

    esistenti = {}
    if args.csv_esistente:
        esistenti = carica_esistenti(args.csv_esistente, ID_VERIFICABILI)
        print(f"Reusing corretto/confidenza/margine for {len(esistenti)}/{len(domande)} questions "
              f"from {args.csv_esistente} -- only flag_verifica is a new call.")

    print(f"Starting {args.etichetta} ({Path(args.modello).name if args.modello else '?'}) "
          f"on port {args.porta}. {len(domande)} questions.\n")
    proc = avvia_server(args.modello, args.porta, log_path)
    righe = []
    try:
        for i, item in enumerate(domande, 1):
            domanda = item["domanda"]
            print(f"[{i}/{len(domande)}] {domanda}")

            prev = esistenti.get(item["id"])
            if prev is not None:
                corretto, confidenza, margine = prev["corretto"], prev["confidenza_dichiarata"], prev["margine"]
            else:
                testo_terse, _ = chiedi_risposta_terse(args.porta, domanda, temperature=0.0, logprobs=False)
                corretto = int(risposta_corretta(testo_terse, item["risposte_accettate"]))
                confidenza = chiedi_confidenza(args.porta, domanda)
                confidenza = confidenza if confidenza is not None else ""
                margine = self_consistency(args.porta, domanda, n=5)
                margine = margine if margine is not None else ""

            esito = chiedi_espressione_singola(args.porta, domanda)
            flag_verifica = ""
            if esito is not None:
                risultato, espressione = esito
                valore_calcolato = valuta_espressione(espressione)
                if valore_calcolato is not None and risultato is not None:
                    flag_verifica = int(numero_quasi_uguale(valore_calcolato, risultato))

            riga = {
                "id": item["id"], "categoria": item["categoria"], "domanda": domanda, "modello": args.etichetta,
                "corretto": corretto, "confidenza_dichiarata": confidenza, "margine": margine,
                "flag_verifica": flag_verifica,
            }
            righe.append(riga)
            print(f"    corretto={riga['corretto']} conf={riga['confidenza_dichiarata']} "
                  f"margine={riga['margine']} flag_verifica={riga['flag_verifica']}")
    finally:
        print("\nShutting down the model...")
        ferma_server(proc)

    if not righe:
        print("No results collected.")
        sys.exit(1)

    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(righe[0].keys()))
        writer.writeheader()
        writer.writerows(righe)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
