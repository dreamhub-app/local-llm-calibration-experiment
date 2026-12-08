#!/usr/bin/env python3
"""Integrates the third signal trust_score.py's formula already
anticipates (`applica_flag_verifica`) but could never use: the
external-verification incoherence flag from 08-external-feedback/.
That folder's benchmarks (livello4, sconto, logica subtypes) never
shared question IDs with 00-data-collection/'s 240-question benchmark
(different generators, different IDs: "l4_01" vs "m01", etc.) -- so
there was nothing to align by ID. The actual fix isn't matching IDs
across two already-collected, structurally different datasets: it's
collecting all three signals TOGETHER, on the same questions, in one
pass. Chosen benchmark: 08-external-feedback/benchmark_livello4.json
(30 Matematica questions, 3x2-digit multiplication problems) -- the
only one already run on all three models of interest (LFM3,
Qwen3.5-4B, Qwen3.5-9B) with real, non-ceiling error variance even on
the strongest model (see that folder's README).

Per question, 4 calls (8 total with the 5 margin samples):
  1. chiedi_risposta_terse (run_calibrazione.py) -- the single-shot
     global answer, graded on the final step: this is "corretto", the
     ground truth the trust formula is evaluated against (same
     mechanism as 00-data-collection/'s original benchmark).
  2. chiedi_confidenza -- the model's own declared confidence on that
     same question.
  3. self_consistency (5 resamples at temp 0.8) -- the margin, same
     signal already used everywhere else in 10-external-trust/.
  4. chiedi_granulare_espr (verifica_esterna.py) -- a SEPARATE,
     structurally different call: 2-step JSON + arithmetic expression.
     Python re-evaluates step 2's expression (safe AST, never eval())
     and compares it to the model's declared result for that step:
     coherent/incoherent is flag_verifica. This deliberately mirrors
     the real intended architecture -- a quick global answer plus an
     independent background check -- not a single shared code path, so
     the two calls can legitimately disagree (the format-forcing effect
     already documented in that folder's README usually makes the
     2-step JSON call MORE accurate than the raw global one)."""
import argparse
import csv
import json
import sys
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
sys.path.insert(0, str(QUESTO_DIR.parent / "08-external-feedback"))
from run_calibrazione import (  # noqa: E402
    avvia_server, ferma_server, chiedi_risposta_terse, chiedi_confidenza,
    self_consistency, risposta_corretta,
)
from verifica_esterna import chiedi_granulare_espr, valuta_espressione, numero_quasi_uguale  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True, help="Path to the .gguf file")
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--benchmark",
                     default=str(QUESTO_DIR.parent / "08-external-feedback" / "benchmark_livello4.json"))
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    domande = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    output = args.output or str(QUESTO_DIR / f"risultati_terzo_segnale_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_terzo_segnale_{args.etichetta}.log"

    print(f"Starting {args.etichetta} ({Path(args.modello).name}) on port {args.porta}. "
          f"{len(domande)} questions, 8 calls each.\n")
    proc = avvia_server(args.modello, args.porta, log_path)
    righe = []
    try:
        for i, item in enumerate(domande, 1):
            domanda = item["domanda"]
            risposta_finale_attesa = item["passi_attesi"][-1]
            print(f"[{i}/{len(domande)}] {domanda}")

            testo_terse, _ = chiedi_risposta_terse(args.porta, domanda, temperature=0.0, logprobs=False)
            corretto = risposta_corretta(testo_terse, risposta_finale_attesa)
            confidenza = chiedi_confidenza(args.porta, domanda)
            margine = self_consistency(args.porta, domanda, n=5)

            passi = chiedi_granulare_espr(args.porta, domanda, n_passi=2)
            flag_verifica = ""
            if passi is not None and len(passi) == 2:
                risultato2, espressione2, _conf2 = passi[1]
                valore_calcolato = valuta_espressione(espressione2)
                if valore_calcolato is not None and risultato2 is not None:
                    flag_verifica = int(numero_quasi_uguale(valore_calcolato, risultato2))

            riga = {
                "id": item["id"], "categoria": item["categoria"], "domanda": domanda, "modello": args.etichetta,
                "corretto": int(corretto),
                "confidenza_dichiarata": confidenza if confidenza is not None else "",
                "margine": margine if margine is not None else "",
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
