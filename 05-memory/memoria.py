#!/usr/bin/env python3
"""Store persistente di calibrazione per categoria (punto 0 della roadmap
"metacognizione umana": rompere la staticità, dare al modello una memoria
esterna che sopravvive tra run e tra sessioni).

Non è training: è un diario esterno. Ogni risposta già vista (CSV di
00-data-collection/ o nuove chiamate) viene registrata una volta per
(modello, id_domanda) — un rerun della stessa domanda sovrascrive la riga
precedente invece di farla contare due volte. Le statistiche per categoria
(accuratezza reale vs. confidenza media dichiarata) si ricalcolano al volo
da questa tabella con una query SQL: sono sempre aggiornate, accumulano nel
tempo man mano che arrivano domande nuove, e non serve nessun passo di
"addestramento" separato.
"""
import sqlite3
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
DB_PATH = QUESTO_DIR / "memoria.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS risposte (
    modello TEXT NOT NULL,
    domanda_id TEXT NOT NULL,
    categoria TEXT NOT NULL,
    corretto INTEGER NOT NULL,
    confidenza_dichiarata REAL,
    entropia REAL,
    self_consistency REAL,
    timestamp TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (modello, domanda_id)
);
"""


def connetti(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.execute(SCHEMA)
    return conn


def registra_risposta(conn, modello, domanda_id, categoria, corretto,
                       confidenza_dichiarata=None, entropia=None, self_consistency=None):
    conn.execute(
        "REPLACE INTO risposte "
        "(modello, domanda_id, categoria, corretto, confidenza_dichiarata, entropia, self_consistency) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (modello, domanda_id, categoria, int(corretto),
         confidenza_dichiarata, entropia, self_consistency),
    )


def statistiche_categoria(conn, modello, categoria):
    """Ritorna (n, accuratezza_reale, confidenza_media_dichiarata) per
    (modello, categoria), oppure None se non c'è ancora storia."""
    row = conn.execute(
        "SELECT COUNT(*), AVG(corretto), AVG(confidenza_dichiarata) "
        "FROM risposte WHERE modello = ? AND categoria = ? "
        "AND confidenza_dichiarata IS NOT NULL",
        (modello, categoria),
    ).fetchone()
    n, accuratezza, confidenza_media = row
    if not n:
        return None
    return {"n": n, "accuratezza": accuratezza, "confidenza_media": confidenza_media * 1.0 if confidenza_media is not None else None}


def riassunto_per_prompt(conn, modello, categoria, soglia_divario=15.0, n_minimo=5, target_numerico=False):
    """Costruisce il testo da iniettare nel system prompt prima di chiedere
    la confidenza, basato sulla storia reale per questo modello+categoria.
    Ritorna None se non c'è ancora abbastanza storia (n_minimo) per dire
    qualcosa di utile, invece di inventare una statistica rumorosa.

    Con target_numerico=False (stile "qualitativo", testato il 01/12/2026 su
    LFM3: Brier 0,262->0,226): dà solo un'etichetta sovra/sotto-confidente.
    Il modello modera la confidenza ma non converge al vero tasso d'errore.
    Con target_numerico=True (stile "numerico"): dà anche il numero esatto a
    cui puntare, per vedere se chiude quel divario residuo — ipotesi non
    ancora verificata al momento in cui questo commento è stato scritto."""
    stat = statistiche_categoria(conn, modello, categoria)
    if stat is None or stat["n"] < n_minimo or stat["confidenza_media"] is None:
        return None
    n = stat["n"]
    accuratezza_pct = stat["accuratezza"] * 100
    confidenza_pct = stat["confidenza_media"]
    divario = confidenza_pct - accuratezza_pct
    base = (
        f"Nota di calibrazione (categoria '{categoria}', {n} domande passate): "
        f"la tua accuratezza reale è stata {accuratezza_pct:.0f}%, mentre la tua "
        f"confidenza media dichiarata era {confidenza_pct:.0f}%."
    )
    if target_numerico:
        if abs(divario) <= soglia_divario:
            return base + " La tua confidenza dichiarata è storicamente ben calibrata in questa categoria: continua così."
        return (
            base + f" Quando dichiari la confidenza su una domanda di questo tipo, punta a un valore "
            f"vicino a {accuratezza_pct:.0f}% (non a 100%), a meno che questa domanda specifica non sia "
            f"visibilmente più facile o più difficile della media della categoria."
        )
    if divario > soglia_divario:
        return base + " Storicamente in questa categoria sei SOVRACONFIDENTE: modera la confidenza che dichiari."
    if divario < -soglia_divario:
        return base + " Storicamente in questa categoria sei SOTTOCONFIDENTE rispetto a quanto giustificato."
    return base + " La tua confidenza dichiarata è storicamente ben calibrata in questa categoria."
