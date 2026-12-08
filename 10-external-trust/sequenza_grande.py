#!/usr/bin/env python3
"""Generalizes sequenza_convergenza.py in two directions at once (see
README's "Next steps" section):

1. A much larger sequence (benchmark_grande.json, 100 new questions by
   default instead of 20) and parametrized --modello/--etichetta, so it
   can be rerun unchanged on Qwen3.5-9B (not just LFM3).

2. INDEPENDENT resampling draws for the two uses that, in
   sequenza_convergenza.py + analizza_intervento.py, shared the same 5
   samples: the trust-score's margin, and the "true majority" gate for
   an eventual overwrite action. There, both numbers came from the same
   draw, so a low trust score (often caused by a low margin) and an
   actionable true majority were nearly mutually exclusive BY
   CONSTRUCTION -- not a property of the phenomenon, an artifact of
   reusing the same sample. Here each question gets TWO separate
   batches of 5 samples at temperature 0.8 (10 total): batch A feeds
   confidenza_esterna/trust_score (as before), batch B is used ONLY for
   the majority-vote action gate. If overwriting becomes viable more
   often with decorrelated margins, that confirms the conflict was
   structural, not fundamental.

Still a single llama-server startup for the whole sequence, answers
registered in 05-memory/'s live DB immediately after each question
(batch A's margin only, to stay comparable with the existing schema/
history -- batch B is kept only in this script's own CSV)."""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR))
sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
sys.path.insert(0, str(QUESTO_DIR.parent / "05-memory"))
from run_calibrazione import (  # noqa: E402
    avvia_server, ferma_server, chiedi_risposta_terse, chiedi_confidenza,
    risposta_corretta, normalizza, estrai_risposta_finale,
)
from memoria import connetti, registra_risposta  # noqa: E402
from trust_live import statistiche_estese  # noqa: E402
from trust_score import confidenza_esterna, trust_score  # noqa: E402

GAMMA = 0.3
N_PER_BATCH = 5


def resampling_con_vincitore(porta, domanda, n):
    campioni = []
    for _ in range(n):
        testo, _ = chiedi_risposta_terse(porta, domanda, temperature=0.8, logprobs=False)
        campioni.append(normalizza(estrai_risposta_finale(testo)))
    vincitore, freq = Counter(campioni).most_common(1)[0]
    margine = freq / len(campioni)
    return campioni, vincitore, margine


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True, help="Path to the .gguf file")
    ap.add_argument("--etichetta", required=True, help="Key used in memoria.db (model column)")
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--benchmark", default=str(QUESTO_DIR / "benchmark_grande.json"))
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    domande = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    output = args.output or str(QUESTO_DIR / f"risultati_sequenza_grande_{args.etichetta}.csv")
    conn = connetti()
    log_path = QUESTO_DIR / f"server_sequenza_grande_{args.etichetta}.log"

    print(f"Starting {args.etichetta} ({Path(args.modello).name}) on port {args.porta} "
          f"for {len(domande)} questions ({N_PER_BATCH}+{N_PER_BATCH} independent resampling batches each)...")
    proc = avvia_server(args.modello, args.porta, log_path)
    righe = []
    try:
        for i, q in enumerate(domande, 1):
            stat_prima = statistiche_estese(conn, args.etichetta, q["categoria"])

            testo_terse, _ = chiedi_risposta_terse(args.porta, q["domanda"], temperature=0.0, logprobs=False)
            corretto = risposta_corretta(testo_terse, q["risposte_accettate"])
            confidenza = chiedi_confidenza(args.porta, q["domanda"])
            campioni_a, vincitore_a, margine_a = resampling_con_vincitore(args.porta, q["domanda"], N_PER_BATCH)
            campioni_b, vincitore_b, margine_b = resampling_con_vincitore(args.porta, q["domanda"], N_PER_BATCH)
            vincitore_a_corretto = risposta_corretta(vincitore_a, q["risposte_accettate"])
            vincitore_b_corretto = risposta_corretta(vincitore_b, q["risposte_accettate"])

            if stat_prima is not None:
                ce = confidenza_esterna(stat_prima["accuratezza_pct"], margine_a, stat_prima["margine_medio"], GAMMA)
                ts = trust_score(confidenza, ce)
                n_storico = stat_prima["n"]
                acc_storica = stat_prima["accuratezza_pct"]
            else:
                ce = ts = n_storico = acc_storica = None

            registra_risposta(conn, args.etichetta, q["id"], q["categoria"], corretto,
                               confidenza_dichiarata=confidenza, self_consistency=margine_a)
            conn.commit()

            riga = {
                "step": i, "id": q["id"], "domanda": q["domanda"],
                "corretto": int(corretto), "confidenza": confidenza,
                "margine_a": margine_a, "vincitore_a": vincitore_a, "vincitore_a_corretto": int(vincitore_a_corretto),
                "margine_b": margine_b, "vincitore_b": vincitore_b, "vincitore_b_corretto": int(vincitore_b_corretto),
                "n_storico_prima": n_storico, "accuratezza_storica_prima": acc_storica,
                "confidenza_esterna": ce, "trust_score": ts,
            }
            righe.append(riga)
            print(f"[{i:3d}/{len(domande)}] {q['id']}: correct={corretto} conf={confidenza} "
                  f"margin_A={margine_a:.2f} margin_B={margine_b:.2f} "
                  f"trust={ts if ts is None else round(ts, 1)} (history before: n={n_storico}, acc={acc_storica})")
    finally:
        ferma_server(proc)
        print("Server stopped.")

    with open(output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(righe[0].keys()))
        w.writeheader()
        w.writerows(righe)
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
