#!/usr/bin/env python3
"""Fa girare benchmark_sequenza.json (20 domande NUOVE di Matematica, mai
viste da LFM3) una dopo l'altra sullo stesso server acceso una sola volta,
registrando ogni risposta nel DB live di 05-memory/ SUBITO dopo averla
valutata (cosi' la domanda successiva vede uno storico già aggiornato).
Serve a rispondere a due domande:

1. (questo script + analizza_convergenza.py) lo storico che si
   auto-aggiorna fa CONVERGERE la stima di accuratezza nel tempo, o resta
   rumorosa?
2. (questo script + analizza_intervento.py) un trust-score basso può
   davvero CAMBIARE il comportamento (non solo osservarlo)? Per questo
   serve sapere non solo il margine di accordo ma anche QUALE risposta ha
   vinto il resampling -- self_consistency() di 00-data-collection/
   run_calibrazione.py ritorna solo il margine, qui si reimplica localmente
   lo stesso resampling per avere anche la risposta vincente, senza
   modificare quel file condiviso.

Un solo avvio di llama-server per tutte e 20 le domande (7 chiamate/
domanda: 1 terse + 1 confidenza + 5 resampling = 140 chiamate totali)."""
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

    print(f"Avvio {MODELLO_PATH.name} sulla porta {PORTA} per {len(domande)} domande...")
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
            print(f"[{i:2d}/20] {q['id']}: corretto={corretto} conf={confidenza} margine={margine:.2f} "
                  f"trust={ts if ts is None else round(ts, 1)} (storico prima: n={n_storico}, acc={acc_storica})")
    finally:
        ferma_server(proc)
        print("Server fermato.")

    out_path = QUESTO_DIR / "risultati_sequenza_convergenza.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(righe[0].keys()))
        w.writeheader()
        w.writerows(righe)
    print(f"\nSalvato: {out_path}")


if __name__ == "__main__":
    main()
