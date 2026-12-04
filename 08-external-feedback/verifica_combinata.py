#!/usr/bin/env python3
"""Combines the two "human metacognition" roadmap mechanisms instead of
keeping them separate, as suggested by verifica_esterna.py's lesson:
external verification (Python recomputing the expression) and
../07-control-loop/'s resampling+vote catch DIFFERENT error classes —
execution vs. setup — and are therefore complementary, not
alternatives.

Pipeline for each step (Matematica category only):
  1. Ask once (greedy) for result + expression (as in
     verifica_esterna.py). 1 call per question.
  2. Python recomputes the expression.
     - If INCOHERENT (the declared number doesn't match its own
       expression): this is an EXECUTION error external verification
       already knows how to resolve on its own (see
       verifica_esterna.py, 71% precision). The external correction is
       used. Zero extra calls: no point spending resampling on a step
       the external check already decided.
     - If COHERENT (expression and declared result agree): external
       verification can't say anything — it could be right, or it
       could be a SETUP error (wrong approach but "correctly"
       executed). This is exactly the residual verifica_esterna.py
       leaves uncovered (the 3/8 unflagged errors on LFM3). Resampling
       from 07-control-loop/ (self-consistency + escalation + true-
       majority threshold) is spent ONLY on these steps, hoping self-
       consistency catches at least some of the setup errors the
       external check can't see.
  3. Resampling happens ONCE per question (not per step), because
     chiedi_granulare_espr answers both steps in a single JSON — the
     samples will only be used for the coherent steps, incoherent ones
     ignore them. If NO step in the question is coherent (all resolved
     by external correction), resampling is skipped entirely: total
     savings for that question.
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

sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
from run_calibrazione import avvia_server, ferma_server, normalizza, risposta_corretta  # noqa: E402


def campiona_risultati(porta, domanda, n_passi, n, temperature):
    """N samples of the same JSON (result+expression); for each step,
    the (normalized) list of ONLY the declared results — the
    expression isn't needed here, resampling only votes on the final
    number, as in 07-control-loop/."""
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
    ap.add_argument("--modello", required=True, help="Path to the .gguf file")
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--benchmark",
                     default=str(QUESTO_DIR.parent / "06-granular-introspection" / "benchmark_passi.json"))
    ap.add_argument("--output", default=None)
    ap.add_argument("--n-campioni", type=int, default=5)
    ap.add_argument("--soglia", type=float, default=0.6,
                     help="Below this agreement fraction a COHERENT step is 'at risk' (same meaning as 07-control-loop/).")
    ap.add_argument("--n-escalazione", type=int, default=5)
    ap.add_argument("--soglia-voto", type=float, default=0.5)
    args = ap.parse_args()

    tutte = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    domande = [d for d in tutte if d["categoria"] == "Matematica"]
    output = args.output or str(QUESTO_DIR / f"risultati_combinata_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_combinata_{args.etichetta}.log"

    print(f"Starting {args.etichetta} ({Path(args.modello).name}) on port {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server ready. Combined verification on {len(domande)} Matematica questions.\n")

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
                print(f"    ! network error, skipping this question: {e}")
                continue
            if passi_greedy is None:
                print("    ! parsing failed, empty row")
                continue

            # First pass: decide which steps are coherent (resampling candidates)
            # and which incoherent (already resolved by the external correction, for free).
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

            # Resampling ONLY if at least one step is coherent (needed to decide those,
            # not the ones already resolved by the external correction). If all steps
            # are incoherent, it's skipped entirely: zero extra calls for this question.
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

                print(f"    step {n}: result='{risultato}' coherent={coerenza[idx]} action={azione} "
                      f"-> final='{risultato_finale}' | greedy_correct={int(corretto_greedy)} "
                      f"final_correct={int(corretto_finale)}")
            righe.append(riga)
    finally:
        print("\nShutting down the model...")
        ferma_server(proc)

    if not righe:
        print("No results collected.")
        sys.exit(1)

    print(f"\nTotal resampling calls spent: {totale_chiamate_resampling} "
          f"(over {len(righe)} questions, {len(righe) * 1} greedy calls)")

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
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
