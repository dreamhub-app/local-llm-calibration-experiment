#!/usr/bin/env python3
"""La seconda domanda lasciata aperta: un trust-score basso può davvero
CAMBIARE il comportamento, non solo osservarlo?

Prima idea provata e scartata qui sotto (vedi il controllo di coerenza):
sovrascrivere la risposta con la maggioranza del resampling quando il
trust-score è basso -- esattamente il meccanismo di `07-ciclo-controllo/`,
ma innescato dal trust-score invece che da un flag di rischio per passo.
Il controllo di coerenza mostra che qui NON scatta mai: `margine` entra sia
nella formula del trust-score sia nella regola "vera maggioranza" richiesta
per agire, quindi un trust basso (spesso causato da un margine basso) e una
vera maggioranza disponibile per agire sono quasi mutuamente esclusivi per
costruzione, su questi dati.

Azione scelta invece, che non richiede una maggioranza su cui agire:
ASTENERSI (segnalare la risposta come "da verificare") quando il trust-score
è sotto soglia, invece di accettarla silenziosamente -- previsione selettiva
("selective prediction"): si rinuncia a rispondere su una parte delle
domande per alzare l'accuratezza su quelle restanti."""
import csv
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
SOGLIA = 60.0


def main():
    with open(QUESTO_DIR / "risultati_sequenza_convergenza.csv") as f:
        righe = list(csv.DictReader(f))
    for r in righe:
        r["trust_score"] = float(r["trust_score"])
        r["margine"] = float(r["margine"])
        r["corretto"] = int(r["corretto"])

    # --- controllo di coerenza: la via "sovrascrivi con la maggioranza" ---
    VERA_MAGGIORANZA = 0.6  # con 5 campioni, >50% vuol dire almeno 3/5
    overridabili = [r for r in righe if r["trust_score"] < SOGLIA and r["margine"] >= VERA_MAGGIORANZA]
    print(f"Domande con trust<{SOGLIA} E vera maggioranza disponibile per sovrascrivere: {len(overridabili)}/{len(righe)}")
    bassi = [r for r in righe if r["trust_score"] < SOGLIA]
    print(f"Margine di resampling nelle {len(bassi)} domande a trust basso: "
          f"{sorted(r['margine'] for r in bassi)} -- per costruzione, trust basso e vera maggioranza "
          f"quasi non coesistono mai (entrambi dipendono dallo stesso segnale di margine).")
    print("-> azione scelta invece: ASTENERSI sotto soglia, non richiede una maggioranza su cui agire.\n")

    # --- astensione selettiva ---
    accettate = [r for r in righe if r["trust_score"] >= SOGLIA]
    astenute = [r for r in righe if r["trust_score"] < SOGLIA]

    acc_totale = 100 * sum(r["corretto"] for r in righe) / len(righe)
    acc_accettate = 100 * sum(r["corretto"] for r in accettate) / len(accettate) if accettate else float("nan")
    acc_astenute = 100 * sum(r["corretto"] for r in astenute) / len(astenute) if astenute else float("nan")
    copertura = 100 * len(accettate) / len(righe)

    print(f"Soglia di astensione: trust_score < {SOGLIA}")
    print(f"Accuratezza SENZA intervento (tutte le 20 risposte accettate): {acc_totale:.1f}%")
    print(f"Copertura (% di domande a cui si risponde comunque): {copertura:.1f}% ({len(accettate)}/{len(righe)})")
    print(f"Accuratezza SELETTIVA sulle {len(accettate)} domande accettate: {acc_accettate:.1f}%"
          f"  ({'migliore' if acc_accettate > acc_totale else 'NON migliore'} della accuratezza totale)")
    print(f"Accuratezza sulle {len(astenute)} domande astenute (quelle NON mostrate all'utente): {acc_astenute:.1f}%")

    catture_buone = sum(1 for r in astenute if r["corretto"] == 0)
    falsi_allarmi = sum(1 for r in astenute if r["corretto"] == 1)
    print(f"\nDelle {len(astenute)} domande astenute: {catture_buone} erano REALMENTE sbagliate "
          f"(astensione corretta) e {falsi_allarmi} erano in realtà giuste "
          f"(falso allarme, costo d'opportunità).")

    print(f"\n{'id':8s} {'trust':>6s} {'margine':>8s} {'corretto':>9s} {'azione':>12s}")
    for r in righe:
        azione = "ASTIENITI" if r["trust_score"] < SOGLIA else "accetta"
        print(f"{r['id']:8s} {r['trust_score']:6.1f} {r['margine']:8.2f} {r['corretto']:9d} {azione:>12s}")


if __name__ == "__main__":
    main()
