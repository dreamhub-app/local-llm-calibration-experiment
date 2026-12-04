#!/usr/bin/env python3
"""Versione OPERATIVA di trust_score.py: invece del leave-one-out statico
sui CSV di 00-raccolta-dati/ (usato solo per validare la formula in
valida_trust_score.py), legge lo storico dal DB LIVE di 05-memoria/
(memoria.db) -- lo stesso database che si aggiorna ogni volta che arriva
una risposta nuova. Pensato per una domanda NUOVA, non ancora vista: non
c'è nessun leave-one-out da fare perché la domanda non è ancora nello
storico. Dopo la valutazione, registra la nuova risposta nel DB (se
corretto è noto) cosi' lo storico cresce per la prossima domanda."""
import sys
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR))
sys.path.insert(0, str(QUESTO_DIR.parent / "05-memoria"))
from trust_score import confidenza_esterna, trust_score  # noqa: E402
from memoria import connetti, registra_risposta  # noqa: E402

N_MINIMO = 5  # stessa soglia di riassunto_per_prompt() in 05-memoria/memoria.py


def statistiche_estese(conn, modello, categoria):
    """Come statistiche_categoria() di 05-memoria/memoria.py, ma include
    anche la media di self_consistency (il margine), che qui serve e che
    quella funzione non restituisce."""
    row = conn.execute(
        "SELECT COUNT(*), AVG(corretto), AVG(self_consistency) "
        "FROM risposte WHERE modello = ? AND categoria = ? "
        "AND self_consistency IS NOT NULL",
        (modello, categoria),
    ).fetchone()
    n, accuratezza, margine_medio = row
    if not n or n < N_MINIMO:
        return None
    return {"n": n, "accuratezza_pct": accuratezza * 100, "margine_medio": margine_medio}


def valuta_domanda_live(conn, modello, categoria, confidenza_dichiarata_pct, margine_domanda, gamma=0.3):
    """Ritorna None se non c'e' ancora abbastanza storico (stesso principio
    di riassunto_per_prompt: niente statistiche rumorose su pochi dati),
    altrimenti un dict con confidenza_esterna e trust_score per la domanda
    corrente, piu' quante domande storiche sono state usate."""
    stat = statistiche_estese(conn, modello, categoria)
    if stat is None:
        return None
    ce = confidenza_esterna(stat["accuratezza_pct"], margine_domanda, stat["margine_medio"], gamma)
    ts = trust_score(confidenza_dichiarata_pct, ce)
    return {"confidenza_esterna": ce, "trust_score": ts, "n_storico": stat["n"]}


if __name__ == "__main__":
    # Demo da riga di comando: mostra, per ogni (modello, categoria) gia'
    # presente nel DB live, quale sarebbe confidenza_esterna/trust_score per
    # una domanda ipotetica con margine di resampling alto (1.0, piena
    # unanimita') o basso (0.4, forte disaccordo) e confidenza dichiarata
    # 100 (il caso piu' comune osservato in questo progetto).
    conn = connetti()
    modelli_categorie = conn.execute(
        "SELECT DISTINCT modello, categoria FROM risposte ORDER BY modello, categoria"
    ).fetchall()
    print(f"{'Modello':14s} {'Categoria':12s} {'n storico':>9s} {'margine=1.0':>12s} {'margine=0.4':>12s}")
    for modello, categoria in modelli_categorie:
        alto = valuta_domanda_live(conn, modello, categoria, 100.0, 1.0)
        basso = valuta_domanda_live(conn, modello, categoria, 100.0, 0.4)
        if alto is None:
            continue
        print(f"{modello:14s} {categoria:12s} {alto['n_storico']:9d} "
              f"trust={alto['trust_score']:5.1f}  trust={basso['trust_score']:5.1f}")
