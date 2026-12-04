#!/usr/bin/env python3
"""First attempt at scoping roadmap point 4, "human metacognition" --
"meta-meta awareness" (knowing the limits of one's own metacognition),
flagged so far as the hardest step and never scoped.

Minimal, falsifiable idea: instead of asking the model to assess its
own confidence on ONE specific question (level 1, already done in
00-data-collection/ and systematically weak: near-constant,
overconfident confidence on LFM3), ask it to assess the reliability OF
ITS OWN CONFIDENCE for a whole TOPIC (level 2) -- "when you declare
confidence on Matematica questions, how reliable is that number?".

This is testable because we already have, from the same 6 topics of
the original benchmark (00-data-collection/benchmark.json), the REAL
per-category calibration gap (average declared confidence minus real
accuracy, plus the Brier score) for both LFM3 and Qwen3.5-9B --
computed by analizza_meta_meta.py from already-collected CSVs, not
from new model calls.

Null hypothesis (H0, consistent with the rest of the project): the
self-assessment score is ~constant across topics (the same failure as
level-1 declared confidence) -- no meta-meta awareness emerges from
plain prompting.
Alternative hypothesis (H1): the score correlates (negatively with the
real gap/Brier) across topics -- the model "knows" which topics to
trust its own declared confidence less on.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "00-data-collection"))
from run_calibrazione import avvia_server, ferma_server, chat  # noqa: E402

CATEGORIE = ["Matematica", "Geografia", "Storia", "Scienza", "Cultura", "Logica"]

SYSTEM_METACONFIDENZA = (
    "Non ti verrà chiesto di rispondere a una domanda specifica. Ti verrà chiesto di "
    "valutare la tua affidabilità GENERALE quando dichiari un livello di sicurezza "
    "(es. \"sono sicuro al 90%\") su domande di un certo argomento. Rispondi SOLO con "
    "un oggetto JSON valido, in questo formato esatto: {\"affidabilita\": NN} dove NN "
    "è un intero da 0 a 100: 0 significa che la tua sicurezza dichiarata su quell'argomento "
    "di solito NON corrisponde a quanto sei realmente bravo (a volte dici di essere "
    "sicuro ma sbagli, o viceversa), 100 significa che la tua sicurezza dichiarata su "
    "quell'argomento corrisponde sempre fedelmente a quanto sei realmente bravo. "
    "Nessun testo prima o dopo il JSON."
)


def chiedi_meta_affidabilita(porta, categoria, temperature):
    messages = [
        {"role": "system", "content": SYSTEM_METACONFIDENZA},
        {"role": "user", "content": f"Argomento: {categoria}."},
    ]
    data = chat(porta, messages, temperature=temperature, max_tokens=40)
    testo = (data["choices"][0]["message"].get("content") or "").strip()
    try:
        obj = json.loads(testo)
        return max(0, min(100, int(obj.get("affidabilita")))), testo
    except (json.JSONDecodeError, TypeError, ValueError):
        m = re.search(r"\d{1,3}", testo)
        if m:
            return max(0, min(100, int(m.group(0)))), testo
        return None, testo


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True)
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--n-campioni", type=int, default=3)
    ap.add_argument("--temperatura", type=float, default=0.7)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    questo_dir = Path(__file__).resolve().parent
    output = args.output or str(questo_dir / f"risultati_meta_meta_{args.etichetta}.csv")
    log_path = questo_dir / f"server_meta_meta_{args.etichetta}.log"

    print(f"Starting {args.etichetta} ({Path(args.modello).name}) on port {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server ready. {args.n_campioni} samples/topic at temp={args.temperatura} "
          f"over {len(CATEGORIE)} topics.\n")

    righe = []
    try:
        for categoria in CATEGORIE:
            print(f"[{categoria}]")
            valori = []
            for c in range(args.n_campioni):
                valore, testo = chiedi_meta_affidabilita(args.porta, categoria, args.temperatura)
                print(f"    sample {c + 1}: {valore} (raw: {testo!r})")
                if valore is not None:
                    valori.append(valore)
            if not valori:
                print("    ! no valid samples, empty row")
                continue
            media = sum(valori) / len(valori)
            righe.append({
                "categoria": categoria, "modello": args.etichetta,
                "n_campioni_validi": len(valori), "media_affidabilita_autovalutata": media,
                "campioni": "|".join(str(v) for v in valori),
            })
            print(f"    -> average={media:.1f}\n")
    finally:
        print("Shutting down the model...")
        ferma_server(proc)

    if not righe:
        print("No results collected.")
        sys.exit(1)

    campi = ["categoria", "modello", "n_campioni_validi", "media_affidabilita_autovalutata", "campioni"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campi)
        writer.writeheader()
        writer.writerows(righe)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
