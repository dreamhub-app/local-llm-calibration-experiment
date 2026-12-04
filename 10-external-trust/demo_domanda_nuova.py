#!/usr/bin/env python3
"""End-to-end test: a NEW question (never seen before, not in the
original benchmark), a real answer from the model running on
llama-server, a trust score computed from 05-memory/'s live DB, then
the new answer gets registered in that same DB -- the full operational
cycle, not just a retrospective validation on the CSVs."""
import sys
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR))
sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
sys.path.insert(0, str(QUESTO_DIR.parent / "05-memory"))
from run_calibrazione import (  # noqa: E402
    avvia_server, ferma_server, chiedi_risposta_terse, chiedi_confidenza,
    self_consistency, risposta_corretta,
)
from memoria import connetti, registra_risposta  # noqa: E402
from trust_live import valuta_domanda_live, statistiche_estese  # noqa: E402

MODELLO_PATH = Path.home() / "ia" / "modelli" / "LFM3-1.7B-Q8_0.gguf"
ETICHETTA = "lfm3"
PORTA = 8098
CATEGORIA = "Matematica"
DOMANDA_ID = "trust_live_demo_01"
DOMANDA = "Quanto fa 34 moltiplicato 28?"
RISPOSTE_ACCETTATE = ["952"]


def main():
    log_path = QUESTO_DIR / "server_demo_trust_live.log"
    conn = connetti()

    print(f"History BEFORE (live DB, {ETICHETTA}/{CATEGORIA}): {statistiche_estese(conn, ETICHETTA, CATEGORIA)}")

    print(f"Starting {MODELLO_PATH.name} on port {PORTA}...")
    proc = avvia_server(MODELLO_PATH, PORTA, log_path)
    try:
        testo_terse, _ = chiedi_risposta_terse(PORTA, DOMANDA, temperature=0.0, logprobs=False)
        corretto = risposta_corretta(testo_terse, RISPOSTE_ACCETTATE)
        confidenza = chiedi_confidenza(PORTA, DOMANDA)
        margine = self_consistency(PORTA, DOMANDA, n=5)
    finally:
        ferma_server(proc)
        print("Server stopped.")

    print(f"\nQuestion: {DOMANDA}")
    print(f"Model's terse answer: {testo_terse!r} -> correct={corretto}")
    print(f"Declared confidence: {confidenza}")
    print(f"Agreement margin (self-consistency, 5 samples): {margine}")

    esito = valuta_domanda_live(conn, ETICHETTA, CATEGORIA, confidenza, margine, gamma=0.3)
    print(f"\nconfidenza_esterna (from the live DB, {ETICHETTA}/{CATEGORIA} history): {esito['confidenza_esterna']:.1f}")
    print(f"trust_score (declared<->external agreement): {esito['trust_score']:.1f}")
    print(f"(historical n used for this estimate: {esito['n_storico']})")

    registra_risposta(conn, ETICHETTA, DOMANDA_ID, CATEGORIA, corretto,
                       confidenza_dichiarata=confidenza, self_consistency=margine)
    conn.commit()
    print(f"\nRegistered in memoria.db as ({ETICHETTA}, {DOMANDA_ID}).")
    print(f"History AFTER: {statistiche_estese(conn, ETICHETTA, CATEGORIA)}")


if __name__ == "__main__":
    main()
