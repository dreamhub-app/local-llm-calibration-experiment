#!/usr/bin/env python3
"""Punto 4 della roadmap, seconda via (la prima, 09-meta-meta/, ha chiesto al
modello di parlare di se stesso in linguaggio naturale -- e lì si rompe
sempre: copia meccanica di un numero, bias di posizione, stereotipo di
dominio, rumore senza ancoraggio. Qui non si chiede NULLA al modello: il
punteggio è calcolato da un orchestratore esterno, da segnali già misurati
altrove nel progetto, zero introspezione testuale.

Due quantità distinte, da non confondere:

- confidenza_esterna(q): una RICOSTRUZIONE esterna di "quanto fidarsi che
  questa risposta sia corretta", calcolata da (a) l'accuratezza storica
  della categoria (05-memory/, qui ricalcolata leave-one-out dai CSV
  originali per non validare sugli stessi dati con cui si costruisce la
  stima) e (b) il margine di accordo nel resampling (già in
  00-data-collection/, colonna self_consistency -- quanto è netta la
  maggioranza, non solo qual è). Gioca lo stesso ruolo della confidenza
  dichiarata dal modello: si valuta con lo stesso punteggio di Brier, per un
  confronto diretto con i numeri già noti (baseline/Platt/composito).

- trust_score(q): quanto il giudizio del modello (la SUA confidenza
  dichiarata) è d'accordo con la ricostruzione esterna. Risponde alla
  domanda originale ("quanto fidarsi del giudizio del modello") senza mai
  chiederglielo: è basso esattamente quando il modello si dichiara sicuro
  ma la ricostruzione esterna non lo è (o viceversa).

Un terzo segnale, il flag di incoerenza della verifica esterna
(08-external-feedback/), è previsto nella formula ma opzionale: i benchmark
di quella cartella non condividono gli ID domanda con quelli di
00-data-collection/, quindi qui è sempre None. Integrarlo richiede allineare
gli ID delle domande, lasciato come estensione futura (vedi README.md)."""
from __future__ import annotations


def clip(x, lo=0.0, hi=100.0):
    return max(lo, min(hi, x))


def confidenza_esterna(accuratezza_storica_pct, margine, margine_medio_categoria, gamma):
    """accuratezza_storica_pct: accuratezza reale storica della categoria (0-100),
    calcolata SENZA includere la domanda corrente (leave-one-out).
    margine: self_consistency di QUESTA domanda (0-1, frazione d'accordo sulla
    risposta più frequente in un resampling indipendente).
    margine_medio_categoria: media di self_consistency sulle ALTRE domande
    della stessa categoria (leave-one-out), usata come riferimento -- un
    margine sopra la media della categoria alza la stima, uno sotto la abbassa.
    gamma: quanto pesare lo scostamento del margine (tarato per grid search,
    vedi valida_trust_score.py)."""
    scostamento = margine - margine_medio_categoria
    return clip(accuratezza_storica_pct + gamma * scostamento * 100)


def applica_flag_verifica(stima_pct, flag_verifica):
    """flag_verifica: None (dominio non verificabile / non allineato), True
    (Python ha verificato il procedimento ed è risultato coerente), False
    (la verifica ha flaggato un'incoerenza). Quando disponibile è
    un'evidenza diretta, non un proxy: pesa più degli altri due segnali."""
    if flag_verifica is None:
        return stima_pct
    if flag_verifica is False:
        return min(stima_pct, 15.0)
    return clip(stima_pct + 10.0)


def trust_score(confidenza_dichiarata_pct, confidenza_esterna_pct):
    """Quanto la confidenza DICHIARATA dal modello è d'accordo con la
    ricostruzione esterna. 100 = coincidono, 0 = massima distanza possibile
    (100 punti). Nota: essendo una differenza assoluta, è invariante per
    scala rispetto a qualunque costante moltiplicativa su entrambi i lati --
    non ha parametri da tarare."""
    return clip(100.0 - abs(confidenza_dichiarata_pct - confidenza_esterna_pct))
