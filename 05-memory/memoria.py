#!/usr/bin/env python3
"""Persistent per-category calibration store (roadmap point 0, "human
metacognition": break statelessness, give the model an external memory
that survives across runs and sessions).

This isn't training: it's an external diary. Every answer already seen
(CSVs from 00-data-collection/ or new calls) is registered once per
(model, question_id) -- rerunning the same question overwrites the
previous row instead of counting it twice. Per-category statistics
(real accuracy vs. average declared confidence) are recomputed on the
fly from this table with a SQL query: always up to date, accumulating
over time as new questions arrive, with no separate "training" step
needed.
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
    """Returns (n, real_accuracy, average_declared_confidence) for
    (model, category), or None if there's no history yet."""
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
    """Builds the text to inject into the system prompt before asking
    for confidence, based on the real history for this model+category.
    Returns None if there isn't enough history yet (n_minimo) to say
    something useful, instead of inventing a noisy statistic.

    With target_numerico=False ("qualitative" style, tested on
    2026-12-01 on LFM3: Brier 0.262->0.226): gives only an over/under-
    confident label. The model moderates its confidence but doesn't
    converge to the real error rate.
    With target_numerico=True ("numeric" style): also gives the exact
    number to aim for, to see whether it closes that residual gap --
    a hypothesis not yet verified at the time this comment was
    written."""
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
