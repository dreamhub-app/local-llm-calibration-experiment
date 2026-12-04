#!/usr/bin/env python3
"""Punto 2 della roadmap "metacognizione umana": un ciclo di controllo che
AGISCE sul segnale di localizzazione di ../06-introspezione-granulare/
(self-consistency per passo), invece di solo misurarlo.

Per ogni domanda a 2 passi:
  1. risolve una volta a temperatura 0 (greedy) -> baseline, come sempre.
  2. campiona lo stesso JSON a 2 passi N volte a temperatura 0,8 (riusa
     campiona_passi() di 06-introspezione-granulare/run_introspezione.py),
     da cui per ciascun passo si ricavano SIA la frazione d'accordo (il
     segnale) SIA il valore di maggioranza (il "voto").
  3. il ciclo di controllo: se l'accordo su un passo è sotto --soglia, quel
     passo è "a rischio" e il risultato usato è il voto di maggioranza
     invece del greedy; altrimenti si tiene il greedy (non si butta via un
     passo su cui il modello è già risultato concorde).

Confronta tre varianti sullo stesso campione:
  - "greedy": sempre il passo singolo a temperatura 0 (baseline di sempre).
  - "voto_sempre": sempre il voto di maggioranza su 5 campionamenti, anche
    quando il segnale non segnalava rischio (il limite superiore di costo:
    richiede sempre il campionamento completo).
  - "controllo": il voto solo sui passi segnalati a rischio dal segnale,
    altrimenti il greedy (l'idea del punto 2: agire selettivamente).

L'obiettivo non è solo l'accuratezza finale, ma se "controllo" si avvicina
a "voto_sempre" usando il campionamento completo solo su una minoranza di
passi (il costo che il segnale fa risparmiare).
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import requests

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR.parent / "06-introspezione-granulare"))
from run_introspezione import chiedi_granulare, campiona_passi  # noqa: E402

sys.path.insert(0, str(QUESTO_DIR.parent / "00-raccolta-dati"))
from run_calibrazione import avvia_server, ferma_server, risposta_corretta  # noqa: E402


def voto_e_accordo(campioni_passo):
    """Da una lista di risultati normalizzati per UN passo, il valore di
    maggioranza e la frazione d'accordo. None, None se non c'è nessun
    campione valido per quel passo."""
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
                     help="Sotto questa frazione d'accordo un passo è considerato a rischio.")
    ap.add_argument("--n-escalazione", type=int, default=5,
                     help="Campioni aggiuntivi (stessa domanda, stessa temperatura) SOLO per le "
                          "domande con almeno un passo a rischio, per decidere 'controllo_v2' con "
                          "un pool più ampio prima di fidarsi del voto. 0 disattiva l'escalation.")
    ap.add_argument("--soglia-voto", type=float, default=0.5,
                     help="controllo_v2 sostituisce il greedy solo se, DOPO l'escalation, il voto "
                          "ha una maggioranza reale (fraz. > soglia-voto), non solo una pluralità "
                          "tra tanti campioni discordanti.")
    args = ap.parse_args()

    domande = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    output = args.output or str(QUESTO_DIR / f"risultati_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_{args.etichetta}.log"

    print(f"Accendo {args.etichetta} ({Path(args.modello).name}) sulla porta {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server pronto. Benchmark su {len(domande)} domande a 2 passi, soglia={args.soglia}.\n")

    righe = []
    try:
        for i, item in enumerate(domande, 1):
            domanda = item["domanda"]
            passi_attesi = item["passi_attesi"]
            n_passi = len(passi_attesi)
            print(f"[{i}/{len(domande)}] {domanda}")
            try:
                passi_greedy = chiedi_granulare(args.porta, domanda, n_passi=n_passi, temperature=0.0)
                campioni = campiona_passi(args.porta, domanda, n_passi=n_passi, n=args.n_campioni, temperature=0.8)
            except requests.RequestException as e:
                print(f"    ! errore di rete, salto questa domanda: {e}")
                continue

            # Prima passata: accordo/voto a 1 round (n_campioni), per decidere quali passi
            # sono "a rischio". controllo_v1 (il giro precedente) agisce già su questo.
            accordi_iniziali, voti_iniziali = [], []
            for idx in range(n_passi):
                voto, accordo = voto_e_accordo(campioni[idx])
                voti_iniziali.append(voto)
                accordi_iniziali.append(accordo)
            rischi_iniziali = [a is not None and a < args.soglia for a in accordi_iniziali]

            # Escalation: se la domanda ha almeno un passo a rischio, un secondo round di
            # campionamenti SOLO per quella domanda, unito al primo, per decidere controllo_v2
            # con un pool più ampio (una vera maggioranza, non solo la pluralità tra 5 campioni
            # discordanti) prima di fidarsi del voto abbastanza da sovrascrivere il greedy.
            campioni_v2 = campioni
            if args.n_escalazione > 0 and any(rischi_iniziali):
                try:
                    extra = campiona_passi(args.porta, domanda, n_passi=n_passi,
                                            n=args.n_escalazione, temperature=0.8)
                    campioni_v2 = [campioni[idx] + extra[idx] for idx in range(n_passi)]
                except requests.RequestException:
                    pass

            riga = {"id": item["id"], "categoria": item["categoria"], "domanda": domanda,
                    "modello": args.etichetta}
            for n in range(1, n_passi + 1):
                idx = n - 1
                risultato_greedy = passi_greedy[idx][0] if passi_greedy is not None else None
                corretto_greedy = risposta_corretta(risultato_greedy, passi_attesi[idx]) if risultato_greedy else False

                voto, accordo = voti_iniziali[idx], accordi_iniziali[idx]
                corretto_voto = risposta_corretta(voto, passi_attesi[idx]) if voto else False
                a_rischio = rischi_iniziali[idx]

                # controllo_v1 (naive): se a rischio, fidati sempre del voto a 1 round.
                if a_rischio and voto is not None:
                    risultato_controllo, corretto_controllo = voto, corretto_voto
                else:
                    risultato_controllo, corretto_controllo = risultato_greedy, corretto_greedy

                # controllo_v2: se a rischio, guarda il voto DOPO l'escalation, e sovrascrive
                # il greedy solo se quel voto ha una maggioranza reale (> soglia-voto); altrimenti
                # il segnale resta "a rischio" ma non si corregge alla cieca.
                if a_rischio:
                    voto_v2, accordo_v2 = voto_e_accordo(campioni_v2[idx])
                else:
                    voto_v2, accordo_v2 = voto, accordo
                maggioranza_vera = accordo_v2 is not None and accordo_v2 > args.soglia_voto
                if a_rischio and maggioranza_vera and voto_v2 is not None:
                    corretto_voto_v2 = risposta_corretta(voto_v2, passi_attesi[idx])
                    risultato_controllo_v2, corretto_controllo_v2 = voto_v2, corretto_voto_v2
                else:
                    risultato_controllo_v2, corretto_controllo_v2 = risultato_greedy, corretto_greedy

                riga[f"passo{n}_greedy"] = risultato_greedy if risultato_greedy is not None else ""
                riga[f"passo{n}_greedy_corretto"] = int(corretto_greedy)
                riga[f"passo{n}_accordo"] = accordo if accordo is not None else ""
                riga[f"passo{n}_voto"] = voto if voto is not None else ""
                riga[f"passo{n}_voto_corretto"] = int(corretto_voto)
                riga[f"passo{n}_a_rischio"] = int(a_rischio)
                riga[f"passo{n}_controllo"] = risultato_controllo if risultato_controllo is not None else ""
                riga[f"passo{n}_controllo_corretto"] = int(corretto_controllo)
                riga[f"passo{n}_accordo_v2"] = accordo_v2 if accordo_v2 is not None else ""
                riga[f"passo{n}_controllo_v2"] = risultato_controllo_v2 if risultato_controllo_v2 is not None else ""
                riga[f"passo{n}_controllo_v2_corretto"] = int(corretto_controllo_v2)

                print(f"    passo {n}: greedy='{risultato_greedy}'({int(corretto_greedy)}) "
                      f"accordo={accordo} voto='{voto}'({int(corretto_voto)}) a_rischio={a_rischio} "
                      f"-> controllo='{risultato_controllo}'({int(corretto_controllo)}) "
                      f"| v2: accordo={accordo_v2} -> '{risultato_controllo_v2}'({int(corretto_controllo_v2)})")
            righe.append(riga)
    finally:
        print("\nSpengo il modello...")
        ferma_server(proc)

    if not righe:
        print("Nessun risultato raccolto.")
        sys.exit(1)

    campi = ["id", "categoria", "domanda", "modello"]
    n_passi_max = max(len(item["passi_attesi"]) for item in domande)
    for n in range(1, n_passi_max + 1):
        campi += [f"passo{n}_greedy", f"passo{n}_greedy_corretto", f"passo{n}_accordo",
                  f"passo{n}_voto", f"passo{n}_voto_corretto", f"passo{n}_a_rischio",
                  f"passo{n}_controllo", f"passo{n}_controllo_corretto",
                  f"passo{n}_accordo_v2", f"passo{n}_controllo_v2", f"passo{n}_controllo_v2_corretto"]
    with open(output, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=campi)
        writer.writeheader()
        writer.writerows(righe)
    print(f"Salvato: {output}")


if __name__ == "__main__":
    main()
