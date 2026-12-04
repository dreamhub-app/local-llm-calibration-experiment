#!/usr/bin/env python3
"""Approfondimento di 09-meta-meta/ (vedi README): il primo giro (meta_meta.py)
ha mostrato che il modello NON sa, se interrogato a freddo, in quali
argomenti la propria confidenza dichiarata è meno affidabile (autovalutazione
quasi costante tra argomenti su entrambi i modelli). Domanda diversa, più
vicina allo spirito "architettura/esperienza, non pesi" della roadmap: se
gli diciamo esplicitamente qual è il proprio divario di calibrazione reale
per argomento (la stessa nota già costruita e validata in
../05-memoria/memoria.py, iniettata là per abbassare la confidenza
dichiarata su una domanda specifica), il modello USA quell'informazione per
dare un giudizio di affidabilità-della-propria-confidenza (livello 2, la
stessa domanda di meta_meta.py) che discrimina correttamente tra argomenti?

Non e' training: la nota viene dal DB storico già popolato
(../05-memoria/memoria.db, 240 domande x 2 modelli, mai toccato da questo
script) e viene semplicemente aggiunta al system prompt, esattamente come
run_calibrazione.py --usa-memoria fa già per la confidenza di livello 1.

Ipotesi nulla (H0): il modello ignora la nota per questo tipo di domanda, o
la usa in modo generico (abbassa tutto uniformemente, come già visto in
05-memoria/ per la confidenza di livello 1) senza arrivare a discriminare
correttamente tra argomenti.
Ipotesi alternativa (H1): le autovalutazioni con nota discriminano
chiaramente meglio tra argomenti (range più ampio, correlazione più
negativa col gap reale) rispetto al baseline senza nota già raccolto in
risultati_meta_meta_<etichetta>.csv."""
import argparse
import csv
import sys
from pathlib import Path

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR.parent / "00-raccolta-dati"))
sys.path.insert(0, str(QUESTO_DIR.parent / "05-memoria"))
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
    ap.add_argument("--etichetta", required=True, help="Etichetta del run (CSV di output)")
    ap.add_argument("--etichetta-memoria", required=True,
                     help="Identita' sotto cui cercare la storia in memoria.db (es. 'lfm3' o 'qwen35' -- "
                          "non necessariamente uguale a --etichetta)")
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--n-campioni", type=int, default=3)
    ap.add_argument("--temperatura", type=float, default=0.7)
    ap.add_argument("--memoria-db", default=str(DB_PATH),
                     help="Default: lo store principale, in sola lettura (nessuna scrittura qui).")
    ap.add_argument("--nota-stile", choices=["numerico", "qualitativo", "senza_numeri"], default="numerico",
                     help="numerico: la nota include un target numerico esplicito ('punta a X%%') -- "
                          "rischio di copia meccanica, visto nel primo run. qualitativo: solo "
                          "l'etichetta SOVRACONFIDENTE/ben-calibrato/SOTTOCONFIDENTE, senza istruzione "
                          "numerica diretta (i due numeri grezzi accuratezza/confidenza restano nella "
                          "frase base, ma senza dire esplicitamente quale valore \"puntare\"). "
                          "senza_numeri: NESSUNA percentuale nella nota, solo l'etichetta pura -- test "
                          "di controllo per isolare se la discriminazione vista con numerico/qualitativo "
                          "e' copia meccanica o un segnale genuino residuo.")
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
        print(f"[{categoria}] nota iniettata: {nota!r}")
    conn.close()
    print()

    print(f"Accendo {args.etichetta} ({Path(args.modello).name}) sulla porta {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server pronto. {args.n_campioni} campioni/argomento a temp={args.temperatura} "
          f"su {len(CATEGORIE)} argomenti, CON nota di calibrazione iniettata.\n")

    righe = []
    try:
        for categoria in CATEGORIE:
            print(f"[{categoria}]")
            valori = []
            for c in range(args.n_campioni):
                valore, testo = chiedi_meta_affidabilita_con_nota(
                    args.porta, categoria, args.temperatura, note[categoria])
                print(f"    campione {c + 1}: {valore} (grezzo: {testo!r})")
                if valore is not None:
                    valori.append(valore)
            if not valori:
                print("    ! nessun campione valido, riga vuota")
                continue
            media = sum(valori) / len(valori)
            righe.append({
                "categoria": categoria, "modello": args.etichetta,
                "n_campioni_validi": len(valori), "media_affidabilita_autovalutata": media,
                "nota_iniettata": note[categoria] or "",
                "campioni": "|".join(str(v) for v in valori),
            })
            print(f"    -> media={media:.1f}\n")
    finally:
        print("Spengo il modello...")
        ferma_server(proc)

    if not righe:
        print("Nessun risultato raccolto.")
        sys.exit(1)

    campi = ["categoria", "modello", "n_campioni_validi", "media_affidabilita_autovalutata",
             "nota_iniettata", "campioni"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campi)
        writer.writeheader()
        writer.writerows(righe)
    print(f"Salvato: {output}")


if __name__ == "__main__":
    main()
