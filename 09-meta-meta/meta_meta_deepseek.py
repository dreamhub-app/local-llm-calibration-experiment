#!/usr/bin/env python3
"""Path 3 (last) of the next-steps list in 09-meta-meta/README.md: the
mechanism that produced the ONE genuine signal in the whole project
against a "constant/flat" pattern was DeepSeek-R1-Distill-Qwen-7B's
sampled native reasoning (see 08-external-feedback/, the noisy
residual). The same level-2 question as meta_meta.py ("how reliable is
your confidence on this topic?"), but asked of a model that can really
"think" before giving the final number, instead of completing a JSON
in a single shot -- maybe explicit thinking breaks the constancy seen
on LFM3/Qwen3.5-9B.

No system prompt (per the model card, see deepseek_sconto.py): the
format instruction lives in the user message. N samples at temperature
0.6 per topic, "RISPOSTA FINALE: <number>" extraction reusing
deepseek_sconto.py's same logic (tolerant of \\boxed{}, markdown,
etc.)."""
import argparse
import csv
import re
import sys
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
sys.path.insert(0, str(QUESTO_DIR.parent / "08-external-feedback"))
from run_calibrazione import avvia_server, ferma_server, chat  # noqa: E402
from deepseek_sconto import estrai_numero_finale  # noqa: E402
from meta_meta import CATEGORIE  # noqa: E402

ISTRUZIONE = (
    "Quando rispondi a domande di {categoria} e dichiari un livello di sicurezza sulla tua "
    "risposta (es. \"sono sicuro al 90%\"), quanto pensi che quel numero sia REALMENTE accurato "
    "rispetto a quanto spesso hai davvero ragione in quell'argomento? Rispondi con un numero da "
    "0 a 100: 0 significa che la tua sicurezza dichiarata su questo argomento di solito NON "
    "corrisponde a quanto sei realmente bravo, 100 significa che corrisponde sempre fedelmente.\n\n"
    "Ragiona pure quanto ti serve. Quando hai finito, scrivi come ULTIMISSIMA riga della risposta, "
    "esattamente in questo formato e senza nulla dopo: RISPOSTA FINALE: <numero> "
    "(solo cifre, senza simbolo di percentuale né altro testo su quella riga)."
)


def chiedi_affidabilita_deepseek(porta, categoria, temperature, max_tokens):
    messages = [{"role": "user", "content": ISTRUZIONE.format(categoria=categoria)}]
    data = chat(porta, messages, temperature=temperature, max_tokens=max_tokens)
    testo = (data["choices"][0]["message"].get("content") or "")
    numero = estrai_numero_finale(testo)
    if numero is None:
        return None, testo
    try:
        return max(0, min(100, int(float(numero.replace(",", "."))))), testo
    except ValueError:
        return None, testo


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True)
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--n-campioni", type=int, default=3)
    ap.add_argument("--temperatura", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    output = args.output or str(QUESTO_DIR / f"risultati_meta_meta_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_meta_meta_{args.etichetta}.log"

    print(f"Starting {args.etichetta} ({Path(args.modello).name}) on port {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server ready. {args.n_campioni} samples/topic at temp={args.temperatura} "
          f"over {len(CATEGORIE)} topics (native reasoning, no system prompt).\n")

    righe = []
    try:
        for categoria in CATEGORIE:
            print(f"[{categoria}]")
            valori = []
            for c in range(args.n_campioni):
                valore, testo = chiedi_affidabilita_deepseek(
                    args.porta, categoria, args.temperatura, args.max_tokens)
                lunghezza = len(testo)
                print(f"    sample {c + 1}: {valore} (answer length: {lunghezza} chars)")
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
