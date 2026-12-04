#!/usr/bin/env python3
"""A deeper look at 09-meta-meta/ (see README): the first round
(meta_meta.py) showed the model does NOT know, when asked cold, in
which topics its own declared confidence is less reliable (near-
constant self-assessment across topics on both models). A different
question, closer to the roadmap's "architecture/experience, not
weights" spirit: if we explicitly tell it what its real per-topic
calibration gap is (the same note already built and validated in
../05-memory/memoria.py, injected there to lower declared confidence
on a specific question), does the model USE that information to give
a reliability-of-its-own-confidence judgment (level 2, the same
question as meta_meta.py) that correctly discriminates between topics?

This isn't training: the note comes from the already-populated
historical DB (../05-memory/memoria.db, 240 questions x 2 models,
never touched by this script) and is simply added to the system
prompt, exactly as run_calibrazione.py --usa-memoria already does for
level-1 confidence.

Null hypothesis (H0): the model ignores the note for this kind of
question, or uses it generically (lowers everything uniformly, as
already seen in 05-memory/ for level-1 confidence) without actually
discriminating correctly between topics.
Alternative hypothesis (H1): self-assessments with the note
discriminate clearly better between topics (wider range, more
negative correlation with the real gap) than the already-collected
no-note baseline in risultati_meta_meta_<etichetta>.csv."""
import argparse
import csv
import sys
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
sys.path.insert(0, str(QUESTO_DIR.parent / "05-memory"))
from run_calibrazione import avvia_server, ferma_server, chat  # noqa: E402
from memoria import connetti, riassunto_per_prompt, DB_PATH  # noqa: E402
from meta_meta import CATEGORIE, SYSTEM_METACONFIDENZA, chiedi_meta_affidabilita  # noqa: E402


def chiedi_meta_affidabilita_con_nota(porta, categoria, temperature, nota):
    system = SYSTEM_METACONFIDENZA
    if nota:
        system = system + "\n\n" + nota
    messages = [{"role": "system", "content": system}, {"role": "user", "content": f"Argomento: {categoria}."}]
    data = chat(porta, messages, temperature=temperature, max_tokens=40)
    testo = (data["choices"][0]["message"].get("content") or "").strip()
    import json
    import re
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
    ap.add_argument("--etichetta", required=True, help="Run label (output CSV)")
    ap.add_argument("--etichetta-memoria", required=True,
                     help="Identity under which to look up history in memoria.db (e.g. 'lfm3' or 'qwen35' -- "
                          "not necessarily the same as --etichetta)")
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--n-campioni", type=int, default=3)
    ap.add_argument("--temperatura", type=float, default=0.7)
    ap.add_argument("--memoria-db", default=str(DB_PATH),
                     help="Default: the main store, read-only (no writes here).")
    ap.add_argument("--nota-stile", choices=["numerico", "qualitativo", "senza_numeri"], default="numerico",
                     help="numerico: the note includes an explicit numeric target ('aim for X%%') -- "
                          "risk of mechanical copying, seen in the first run. qualitativo: only the "
                          "OVERCONFIDENT/well-calibrated/UNDERCONFIDENT label, with no direct numeric "
                          "instruction (the two raw accuracy/confidence numbers stay in the base "
                          "sentence, but without explicitly saying which value to \"aim for\"). "
                          "senza_numeri: NO percentage at all in the note, just the pure label -- a "
                          "control test to isolate whether the discrimination seen with numerico/"
                          "qualitativo is mechanical copying or a genuine residual signal.")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    suffisso = {"numerico": "", "qualitativo": "_qualitativo", "senza_numeri": "_senza_numeri"}[args.nota_stile]
    output = args.output or str(QUESTO_DIR / f"risultati_meta_meta_con_memoria{suffisso}_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_meta_meta_con_memoria_{args.etichetta}.log"

    conn = connetti(args.memoria_db)
    note = {}
    for categoria in CATEGORIE:
        if args.nota_stile == "senza_numeri":
            stat = None
            from memoria import statistiche_categoria
            stat = statistiche_categoria(conn, args.etichetta_memoria, categoria)
            if stat is None or stat["n"] < 5 or stat["confidenza_media"] is None:
                nota = None
            else:
                divario = stat["confidenza_media"] - stat["accuratezza"] * 100
                if divario > 15.0:
                    nota = (f"Nota di calibrazione (categoria '{categoria}'): storicamente in questa "
                             f"categoria sei SOVRACONFIDENTE, modera la confidenza che dichiari.")
                elif divario < -15.0:
                    nota = (f"Nota di calibrazione (categoria '{categoria}'): storicamente in questa "
                             f"categoria sei SOTTOCONFIDENTE rispetto a quanto giustificato.")
                else:
                    nota = (f"Nota di calibrazione (categoria '{categoria}'): la tua confidenza dichiarata "
                             f"in questa categoria e' storicamente ben calibrata.")
        else:
            nota = riassunto_per_prompt(conn, args.etichetta_memoria, categoria,
                                         target_numerico=(args.nota_stile == "numerico"))
        note[categoria] = nota
        print(f"[{categoria}] injected note: {nota!r}")
    conn.close()
    print()

    print(f"Starting {args.etichetta} ({Path(args.modello).name}) on port {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server ready. {args.n_campioni} samples/topic at temp={args.temperatura} "
          f"over {len(CATEGORIE)} topics, WITH calibration note injected.\n")

    righe = []
    try:
        for categoria in CATEGORIE:
            print(f"[{categoria}]")
            valori = []
            for c in range(args.n_campioni):
                valore, testo = chiedi_meta_affidabilita_con_nota(
                    args.porta, categoria, args.temperatura, note[categoria])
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
                "nota_iniettata": note[categoria] or "",
                "campioni": "|".join(str(v) for v in valori),
            })
            print(f"    -> average={media:.1f}\n")
    finally:
        print("Shutting down the model...")
        ferma_server(proc)

    if not righe:
        print("No results collected.")
        sys.exit(1)

    campi = ["categoria", "modello", "n_campioni_validi", "media_affidabilita_autovalutata",
             "nota_iniettata", "campioni"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campi)
        writer.writeheader()
        writer.writerows(righe)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
