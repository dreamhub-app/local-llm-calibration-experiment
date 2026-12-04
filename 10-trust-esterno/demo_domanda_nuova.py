#!/usr/bin/env python3
"""Prova end-to-end: una domanda NUOVA (mai vista prima, non nel benchmark
originale), risposta vera dal modello acceso su llama-server, trust-score
calcolato dal DB live di 05-memoria/, poi la nuova risposta viene
registrata nello stesso DB -- il ciclo operativo completo, non solo una
validazione retrospettiva sui CSV."""
import sys
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR))
sys.path.insert(0, str(QUESTO_DIR.parent / "00-raccolta-dati"))
sys.path.insert(0, str(QUESTO_DIR.parent / "05-memoria"))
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

    print(f"Storico PRIMA (DB live, {ETICHETTA}/{CATEGORIA}): {statistiche_estese(conn, ETICHETTA, CATEGORIA)}")

    print(f"Avvio {MODELLO_PATH.name} sulla porta {PORTA}...")
    proc = avvia_server(MODELLO_PATH, PORTA, log_path)
    try:
        testo_terse, _ = chiedi_risposta_terse(PORTA, DOMANDA, temperature=0.0, logprobs=False)
        corretto = risposta_corretta(testo_terse, RISPOSTE_ACCETTATE)
        confidenza = chiedi_confidenza(PORTA, DOMANDA)
        margine = self_consistency(PORTA, DOMANDA, n=5)
    finally:
        ferma_server(proc)
        print("Server fermato.")

    print(f"\nDomanda: {DOMANDA}")
    print(f"Risposta terse del modello: {testo_terse!r} -> corretto={corretto}")
    print(f"Confidenza dichiarata: {confidenza}")
    print(f"Margine di accordo (self-consistency, 5 campioni): {margine}")

    esito = valuta_domanda_live(conn, ETICHETTA, CATEGORIA, confidenza, margine, gamma=0.3)
    print(f"\nconfidenza_esterna (dal DB live, storico {ETICHETTA}/{CATEGORIA}): {esito['confidenza_esterna']:.1f}")
    print(f"trust_score (accordo dichiarata<->esterna): {esito['trust_score']:.1f}")
    print(f"(n storico usato per questa stima: {esito['n_storico']})")

    registra_risposta(conn, ETICHETTA, DOMANDA_ID, CATEGORIA, corretto,
                       confidenza_dichiarata=confidenza, self_consistency=margine)
    conn.commit()
    print(f"\nRegistrata in memoria.db come ({ETICHETTA}, {DOMANDA_ID}).")
    print(f"Storico DOPO: {statistiche_estese(conn, ETICHETTA, CATEGORIA)}")


if __name__ == "__main__":
    main()
