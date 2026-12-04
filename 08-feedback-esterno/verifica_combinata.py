#!/usr/bin/env python3
"""Combina i due meccanismi della roadmap "metacognizione umana" invece di
tenerli separati, come suggerito dalla lezione di verifica_esterna.py: la
verifica esterna (Python ricalcola l'espressione) e il resampling+voto di
../07-ciclo-controllo/ catturano classi di errore DIVERSE — esecuzione vs.
impostazione — e sono quindi complementari, non alternativi.

Pipeline per ciascun passo (solo categoria Matematica):
  1. Chiedi una volta (greedy) risultato + espressione (come in
     verifica_esterna.py). 1 chiamata per domanda.
  2. Python ricalcola l'espressione.
     - Se INCOERENTE (il numero dichiarato non corrisponde alla propria
       espressione): è un errore di ESECUZIONE che la verifica esterna sa
       già risolvere da sola (vedi verifica_esterna.py, 71% precisione).
       Si usa la correzione esterna. Zero chiamate aggiuntive: non ha senso
       spendere resampling su un passo che l'esterno ha già deciso.
     - Se COERENTE (espressione e risultato dichiarato si accordano): la
       verifica esterna non può dire nulla — potrebbe essere giusto, o
       essere un errore di IMPOSTAZIONE (approccio sbagliato ma eseguito
       "correttamente"). È esattamente il residuo che verifica_esterna.py
       lascia scoperto (i 3/8 errori non flaggati su LFM3). SOLO su questi
       passi si spende il resampling di 07-ciclo-controllo/ (self-consistency
       + escalation + soglia di maggioranza vera), nella speranza che la
       self-consistency catturi almeno una parte degli errori di
       impostazione che l'esterno non vede.
  3. Il resampling si fa UNA VOLTA per domanda (non per singolo passo),
     perché chiedi_granulare_espr risponde a entrambi i passi in un solo
     JSON — i campioni serviranno solo ai passi coerenti, quelli
     incoerenti li ignorano. Se NESSUN passo della domanda è coerente
     (tutti risolti dalla correzione esterna), il resampling si salta del
     tutto: risparmio totale per quella domanda.
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import requests

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR))
from verifica_esterna import chiedi_granulare_espr, valuta_espressione, numero_quasi_uguale  # noqa: E402

sys.path.insert(0, str(QUESTO_DIR.parent / "00-raccolta-dati"))
from run_calibrazione import avvia_server, ferma_server, normalizza, risposta_corretta  # noqa: E402


def campiona_risultati(porta, domanda, n_passi, n, temperature):
    """N campionamenti dello stesso JSON (risultato+espressione); per
    ciascun passo, la lista (normalizzata) dei SOLI risultati dichiarati —
    l'espressione non serve qui, il resampling vota solo il numero finale,
    come in 07-ciclo-controllo/."""
    campioni = [[] for _ in range(n_passi)]
    for _ in range(n):
        passi = chiedi_granulare_espr(porta, domanda, n_passi=n_passi, temperature=temperature)
        if passi is None:
            continue
        for i, (risultato, _espr, _conf) in enumerate(passi):
            campioni[i].append(normalizza(risultato or ""))
    return campioni


def voto_e_accordo(campioni_passo):
    if not campioni_passo:
        return None, None
    valore, freq = Counter(campioni_passo).most_common(1)[0]
    return valore, freq / len(campioni_passo)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True, help="Percorso del file .gguf")
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--benchmark",
                     default=str(QUESTO_DIR.parent / "06-introspezione-granulare" / "benchmark_passi.json"))
    ap.add_argument("--output", default=None)
    ap.add_argument("--n-campioni", type=int, default=5)
    ap.add_argument("--soglia", type=float, default=0.6,
                     help="Sotto questa frazione d'accordo un passo COERENTE è 'a rischio' (stesso significato di 07-ciclo-controllo/).")
    ap.add_argument("--n-escalazione", type=int, default=5)
    ap.add_argument("--soglia-voto", type=float, default=0.5)
    args = ap.parse_args()

    tutte = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    domande = [d for d in tutte if d["categoria"] == "Matematica"]
    output = args.output or str(QUESTO_DIR / f"risultati_combinata_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_combinata_{args.etichetta}.log"

    print(f"Accendo {args.etichetta} ({Path(args.modello).name}) sulla porta {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server pronto. Verifica combinata su {len(domande)} domande di Matematica.\n")

    totale_chiamate_resampling = 0
    righe = []
    try:
        for i, item in enumerate(domande, 1):
            domanda = item["domanda"]
            passi_attesi = item["passi_attesi"]
            n_passi = len(passi_attesi)
            print(f"[{i}/{len(domande)}] {domanda}")
            try:
                passi_greedy = chiedi_granulare_espr(args.porta, domanda, n_passi=n_passi, temperature=0.0)
            except requests.RequestException as e:
                print(f"    ! errore di rete, salto questa domanda: {e}")
                continue
            if passi_greedy is None:
                print("    ! parsing fallito, riga vuota")
                continue

            # Primo giro: decidi quali passi sono coerenti (candidati al resampling)
            # e quali incoerenti (già risolti dalla correzione esterna, gratis).
            coerenza, valori_calcolati = [], []
            for idx in range(n_passi):
                risultato, espressione, _conf = passi_greedy[idx]
                valore_calcolato = valuta_espressione(espressione)
                coerente = (
                    valore_calcolato is not None and risultato is not None
                    and numero_quasi_uguale(valore_calcolato, risultato)
                )
                coerenza.append(coerente)
                valori_calcolati.append(valore_calcolato)

            passi_coerenti = [idx for idx in range(n_passi) if coerenza[idx]]

            # Resampling SOLO se almeno un passo è coerente (serve a decidere quelli,
            # non quelli già risolti dalla correzione esterna). Se tutti i passi sono
            # incoerenti, si salta del tutto: zero chiamate extra per questa domanda.
            accordi_iniziali = [None] * n_passi
            voti_iniziali = [None] * n_passi
            accordi_finali = [None] * n_passi
            voti_finali = [None] * n_passi
            a_rischio = [False] * n_passi
            if passi_coerenti:
                campioni = campiona_risultati(args.porta, domanda, n_passi, args.n_campioni, temperature=0.8)
                totale_chiamate_resampling += args.n_campioni
                for idx in passi_coerenti:
                    voto, accordo = voto_e_accordo(campioni[idx])
                    voti_iniziali[idx] = voto
                    accordi_iniziali[idx] = accordo
                    a_rischio[idx] = accordo is not None and accordo < args.soglia

                if args.n_escalazione > 0 and any(a_rischio[idx] for idx in passi_coerenti):
                    extra = campiona_risultati(args.porta, domanda, n_passi, args.n_escalazione, temperature=0.8)
                    totale_chiamate_resampling += args.n_escalazione
                    campioni = [campioni[idx] + extra[idx] for idx in range(n_passi)]

                for idx in passi_coerenti:
                    if a_rischio[idx]:
                        voto, accordo = voto_e_accordo(campioni[idx])
                    else:
                        voto, accordo = voti_iniziali[idx], accordi_iniziali[idx]
                    voti_finali[idx] = voto
                    accordi_finali[idx] = accordo

            riga = {"id": item["id"], "categoria": item["categoria"], "domanda": domanda, "modello": args.etichetta}
            for n in range(1, n_passi + 1):
                idx = n - 1
                risultato, espressione, _conf = passi_greedy[idx]
                corretto_greedy = risposta_corretta(risultato, passi_attesi[idx]) if risultato else False

                if not coerenza[idx] and valori_calcolati[idx] is not None:
                    azione = "correzione_esterna"
                    risultato_finale = str(valori_calcolati[idx])
                elif a_rischio[idx] and accordi_finali[idx] is not None and accordi_finali[idx] > args.soglia_voto \
                        and voti_finali[idx] is not None:
                    azione = "voto_resampling"
                    risultato_finale = voti_finali[idx]
                else:
                    azione = "greedy_invariato"
                    risultato_finale = risultato

                corretto_finale = risposta_corretta(risultato_finale, passi_attesi[idx]) if risultato_finale else False

                riga[f"passo{n}_risultato"] = risultato if risultato is not None else ""
                riga[f"passo{n}_espressione"] = espressione if espressione is not None else ""
                riga[f"passo{n}_coerente"] = int(coerenza[idx])
                riga[f"passo{n}_accordo"] = accordi_finali[idx] if accordi_finali[idx] is not None else ""
                riga[f"passo{n}_a_rischio"] = int(a_rischio[idx])
                riga[f"passo{n}_azione"] = azione
                riga[f"passo{n}_risultato_finale"] = risultato_finale if risultato_finale is not None else ""
                riga[f"passo{n}_greedy_corretto"] = int(corretto_greedy)
                riga[f"passo{n}_finale_corretto"] = int(corretto_finale)

                print(f"    passo {n}: risultato='{risultato}' coerente={coerenza[idx]} azione={azione} "
                      f"-> finale='{risultato_finale}' | greedy_corretto={int(corretto_greedy)} "
                      f"finale_corretto={int(corretto_finale)}")
            righe.append(riga)
    finally:
        print("\nSpengo il modello...")
        ferma_server(proc)

    if not righe:
        print("Nessun risultato raccolto.")
        sys.exit(1)

    print(f"\nChiamate di resampling totali spese: {totale_chiamate_resampling} "
          f"(su {len(righe)} domande, {len(righe) * 1} chiamate greedy)")

    n_passi_max = max(len(item["passi_attesi"]) for item in domande)
    campi = ["id", "categoria", "domanda", "modello"]
    for n in range(1, n_passi_max + 1):
        campi += [f"passo{n}_risultato", f"passo{n}_espressione", f"passo{n}_coerente",
                  f"passo{n}_accordo", f"passo{n}_a_rischio", f"passo{n}_azione",
                  f"passo{n}_risultato_finale", f"passo{n}_greedy_corretto", f"passo{n}_finale_corretto"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campi)
        writer.writeheader()
        writer.writerows(righe)
    print(f"Salvato: {output}")


if __name__ == "__main__":
    main()
