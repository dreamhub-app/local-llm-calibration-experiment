#!/usr/bin/env python3
"""Runs benchmark_sequenza.json (20 NEW Matematica questions, never seen
by LFM3) one after another on the same server, started only once,
registering each answer in 05-memory/'s live DB IMMEDIATELY after
evaluating it (so the next question sees an already-updated history).
Answers two questions:

1. (this script + analizza_convergenza.py) does the self-updating
   history make the accuracy estimate CONVERGE over time, or does it
   stay noisy?
2. (this script + analizza_intervento.py) can a low trust score really
   CHANGE behavior (not just observe it)? For this we need to know not
   just the agreement margin but also WHICH answer won the resampling
   -- self_consistency() in 00-data-collection/run_calibrazione.py only
   returns the margin, so the same resampling is reimplemented locally
   here to also get the winning answer, without modifying that shared
   file.

A single llama-server startup for all 20 questions (7 calls/question:
1 terse + 1 confidence + 5 resampling = 140 total calls)."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR))
sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
sys.path.insert(0, str(QUESTO_DIR.parent / "05-memory"))
from run_calibrazione import (  # noqa: E402
    avvia_server, ferma_server, chiedi_risposta_terse, chiedi_confidenza,
    risposta_corretta, normalizza, estrai_risposta_finale,
)
from memoria import connetti, registra_risposta  # noqa: E402
from trust_live import statistiche_estese  # noqa: E402
from trust_score import confidenza_esterna, trust_score  # noqa: E402

MODELLO_PATH = Path.home() / "ia" / "modelli" / "LFM3-1.7B-Q8_0.gguf"
ETICHETTA = "lfm3"
PORTA = 8098
GAMMA = 0.3
N_RESAMPLING = 5


def resampling_con_vincitore(porta, domanda, n=N_RESAMPLING):
    campioni = []
    for _ in range(n):
        testo, _ = chiedi_risposta_terse(porta, domanda, temperature=0.8, logprobs=False)
        campioni.append(normalizza(estrai_risposta_finale(testo)))
    vincitore, freq = Counter(campioni).most_common(1)[0]
    margine = freq / len(campioni)
    return campioni, vincitore, margine


def main():
    domande = json.loads((QUESTO_DIR / "benchmark_sequenza.json").read_text())
    conn = connetti()
    log_path = QUESTO_DIR / "server_sequenza_convergenza.log"

    print(f"Starting {MODELLO_PATH.name} on port {PORTA} for {len(domande)} questions...")
    proc = avvia_server(MODELLO_PATH, PORTA, log_path)
    righe = []
    try:
        for i, q in enumerate(domande, 1):
            stat_prima = statistiche_estese(conn, ETICHETTA, q["categoria"])

            testo_terse, _ = chiedi_risposta_terse(PORTA, q["domanda"], temperature=0.0, logprobs=False)
            corretto = risposta_corretta(testo_terse, q["risposte_accettate"])
            confidenza = chiedi_confidenza(PORTA, q["domanda"])
            campioni, vincitore, margine = resampling_con_vincitore(PORTA, q["domanda"])
            vincitore_corretto = risposta_corretta(vincitore, q["risposte_accettate"])

            if stat_prima is not None:
                ce = confidenza_esterna(stat_prima["accuratezza_pct"], margine, stat_prima["margine_medio"], GAMMA)
                ts = trust_score(confidenza, ce)
                n_storico = stat_prima["n"]
                acc_storica = stat_prima["accuratezza_pct"]
            else:
                ce = ts = n_storico = acc_storica = None

            registra_risposta(conn, ETICHETTA, q["id"], q["categoria"], corretto,
                               confidenza_dichiarata=confidenza, self_consistency=margine)
            conn.commit()

            riga = {
                "step": i, "id": q["id"], "domanda": q["domanda"],
                "corretto": int(corretto), "confidenza": confidenza, "margine": margine,
                "campioni": "|".join(campioni), "vincitore": vincitore,
                "vincitore_corretto": int(vincitore_corretto),
                "n_storico_prima": n_storico, "accuratezza_storica_prima": acc_storica,
                "confidenza_esterna": ce, "trust_score": ts,
            }
            righe.append(riga)
            print(f"[{i:2d}/20] {q['id']}: correct={corretto} conf={confidenza} margin={margine:.2f} "
                  f"trust={ts if ts is None else round(ts, 1)} (history before: n={n_storico}, acc={acc_storica})")
    finally:
        ferma_server(proc)
        print("Server stopped.")

    out_path = QUESTO_DIR / "risultati_sequenza_convergenza.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(righe[0].keys()))
        w.writeheader()
        w.writerows(righe)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
