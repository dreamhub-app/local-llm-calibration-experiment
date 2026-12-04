#!/usr/bin/env python3
"""Roadmap point 2, "human metacognition": a control loop that ACTS on
../06-granular-introspection/'s localization signal (per-step self-
consistency), instead of just measuring it.

For each 2-step question:
  1. solves it once at temperature 0 (greedy) -> baseline, as always.
  2. samples the same 2-step JSON N times at temperature 0.8 (reuses
     campiona_passi() from
     06-granular-introspection/run_introspezione.py), from which both
     the agreement fraction (the signal) AND the majority value (the
     "vote") are derived for each step.
  3. the control loop: if agreement on a step is below --soglia, that
     step is "at risk" and the result used is the majority vote
     instead of greedy; otherwise greedy is kept (a step the model
     already agreed with itself on isn't thrown away).

Compares three variants on the same sample:
  - "greedy": always the single temperature-0 pass (the usual
    baseline).
  - "voto_sempre" (always-vote): always the majority vote over 5
    samples, even when the signal wasn't flagging risk (the upper
    cost bound: always requires full sampling).
  - "controllo" (control): the vote only on steps the signal flags as
    at risk, greedy otherwise (point 2's idea: act selectively).

The goal isn't just final accuracy, but whether "controllo" gets close
to "voto_sempre" while using full sampling on only a minority of steps
(the cost the signal saves).
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import requests

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR.parent / "06-granular-introspection"))
from run_introspezione import chiedi_granulare, campiona_passi  # noqa: E402

sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
from run_calibrazione import avvia_server, ferma_server, risposta_corretta  # noqa: E402


def voto_e_accordo(campioni_passo):
    """From a list of normalized results for ONE step, the majority
    value and the agreement fraction. None, None if there's no valid
    sample for that step."""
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
                     help="Below this agreement fraction a step is considered at risk.")
    ap.add_argument("--n-escalazione", type=int, default=5,
                     help="Extra samples (same question, same temperature) ONLY for questions with "
                          "at least one at-risk step, to decide 'controllo_v2' with a bigger pool "
                          "before trusting the vote. 0 disables escalation.")
    ap.add_argument("--soglia-voto", type=float, default=0.5,
                     help="controllo_v2 overwrites greedy only if, AFTER escalation, the vote has "
                          "a real majority (fraction > soglia-voto), not just a plurality among "
                          "many disagreeing samples.")
    args = ap.parse_args()

    domande = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    output = args.output or str(QUESTO_DIR / f"risultati_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_{args.etichetta}.log"

    print(f"Starting {args.etichetta} ({Path(args.modello).name}) on port {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server ready. Benchmark of {len(domande)} 2-step questions, threshold={args.soglia}.\n")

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
                print(f"    ! network error, skipping this question: {e}")
                continue

            # First pass: 1-round (n_campioni) agreement/vote, to decide which
            # steps are "at risk". controllo_v1 (the earlier round) already acts on this.
            accordi_iniziali, voti_iniziali = [], []
            for idx in range(n_passi):
                voto, accordo = voto_e_accordo(campioni[idx])
                voti_iniziali.append(voto)
                accordi_iniziali.append(accordo)
            rischi_iniziali = [a is not None and a < args.soglia for a in accordi_iniziali]

            # Escalation: if the question has at least one at-risk step, a second
            # sampling round ONLY for that question, merged with the first, to decide
            # controllo_v2 with a bigger pool (a true majority, not just the plurality
            # among 5 disagreeing samples) before trusting the vote enough to overwrite greedy.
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

                # controllo_v1 (naive): if at risk, always trust the 1-round vote.
                if a_rischio and voto is not None:
                    risultato_controllo, corretto_controllo = voto, corretto_voto
                else:
                    risultato_controllo, corretto_controllo = risultato_greedy, corretto_greedy

                # controllo_v2: if at risk, look at the vote AFTER escalation, and
                # overwrite greedy only if that vote has a real majority (> soglia-voto);
                # otherwise the signal stays "at risk" but is not blindly corrected.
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

                print(f"    step {n}: greedy='{risultato_greedy}'({int(corretto_greedy)}) "
                      f"agreement={accordo} vote='{voto}'({int(corretto_voto)}) at_risk={a_rischio} "
                      f"-> control='{risultato_controllo}'({int(corretto_controllo)}) "
                      f"| v2: agreement={accordo_v2} -> '{risultato_controllo_v2}'({int(corretto_controllo_v2)})")
            righe.append(riga)
    finally:
        print("\nShutting down the model...")
        ferma_server(proc)

    if not righe:
        print("No results collected.")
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
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
