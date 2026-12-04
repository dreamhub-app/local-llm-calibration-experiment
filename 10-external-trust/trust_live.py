#!/usr/bin/env python3
"""OPERATIONAL version of trust_score.py: instead of the static
leave-one-out over 00-data-collection/'s CSVs (used only to validate the
formula in valida_trust_score.py), reads history from 05-memory/'s LIVE
DB (memoria.db) -- the same database that gets updated every time a new
answer comes in. Meant for a NEW question, not seen yet: there's no
leave-one-out to do because the question isn't in the history yet.
After evaluation, registers the new answer in the DB (if "correct" is
known) so the history grows for the next question."""
import sys
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR))
sys.path.insert(0, str(QUESTO_DIR.parent / "05-memory"))
from trust_score import confidenza_esterna, trust_score  # noqa: E402
from memoria import connetti, registra_risposta  # noqa: E402

N_MINIMO = 5  # same threshold as riassunto_per_prompt() in 05-memory/memoria.py


def statistiche_estese(conn, modello, categoria):
    """Like statistiche_categoria() in 05-memory/memoria.py, but also
    includes the average self_consistency (the margin), needed here and
    not returned by that function."""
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
    """Returns None if there isn't enough history yet (same principle as
    riassunto_per_prompt: no noisy statistics on little data), otherwise
    a dict with confidenza_esterna and trust_score for the current
    question, plus how many historical questions were used."""
    stat = statistiche_estese(conn, modello, categoria)
    if stat is None:
        return None
    ce = confidenza_esterna(stat["accuratezza_pct"], margine_domanda, stat["margine_medio"], gamma)
    ts = trust_score(confidenza_dichiarata_pct, ce)
    return {"confidenza_esterna": ce, "trust_score": ts, "n_storico": stat["n"]}


if __name__ == "__main__":
    # Command-line demo: shows, for every (model, category) already in
    # the live DB, what confidenza_esterna/trust_score would be for a
    # hypothetical question with a high resampling margin (1.0, full
    # unanimity) or a low one (0.4, strong disagreement) and declared
    # confidence 100 (the most common case observed in this project).
    conn = connetti()
    modelli_categorie = conn.execute(
        "SELECT DISTINCT modello, categoria FROM risposte ORDER BY modello, categoria"
    ).fetchall()
    print(f"{'Model':14s} {'Category':12s} {'hist. n':>9s} {'margin=1.0':>12s} {'margin=0.4':>12s}")
    for modello, categoria in modelli_categorie:
        alto = valuta_domanda_live(conn, modello, categoria, 100.0, 1.0)
        basso = valuta_domanda_live(conn, modello, categoria, 100.0, 0.4)
        if alto is None:
            continue
        print(f"{modello:14s} {categoria:12s} {alto['n_storico']:9d} "
              f"trust={alto['trust_score']:5.1f}  trust={basso['trust_score']:5.1f}")
