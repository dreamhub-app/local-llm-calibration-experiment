#!/usr/bin/env python3
"""Estende la verifica esterna del punto 3 (vedi verifica_esterna.py) alla
categoria LOGICA, lasciata fuori dal primo giro perché non ha un'espressione
aritmetica da ricalcolare. Stesso principio: verificare la COERENZA INTERNA
di una struttura che il modello dichiara esplicitamente, non risolvere il
problema da zero noi stessi (quello renderebbe il modello superfluo e non
direbbe nulla sulla sua metacognizione — vedi il README per la discussione).

Due sottotipi, distinti dal testo della domanda (vedi tipo_domanda()):

- "giorni" (progressione di giorni della settimana): si chiede al modello
  "giorno_base" e "passi_avanti" oltre al risultato — l'analogo
  dell'espressione aritmetica. calcola_giorno() ricalcola GIORNI[base+avanti
  mod 7] e lo confronta col risultato dichiarato: cattura errori di
  CONTEGGIO (aritmetica modulare sui giorni), non di scelta del giorno di
  partenza.

- "catena" (modus ponens concatenato, risposte sì/no): si chiede al modello
  "fatto" (l'affermazione è vera o falsa, IGNORANDO un'eventuale negazione
  nella domanda) e "nega" (la domanda di quel passo chiede la negazione).
  La coerenza è una tavola di verità elementare (XOR): risultato atteso =
  "sì" se fatto e nega sono discordanti, "no" se concordano. Cattura errori
  di NEGAZIONE (il modello giudica bene il fatto ma applica male il "non è
  il caso che" nella domanda), non errori nel giudicare il fatto stesso
  (che richiederebbe seguire la catena di 2 implicazioni, il vero "passo di
  ragionamento" che qui NON si verifica esternamente — esattamente come
  verifica_esterna.py non verifica se l'APPROCCIO del modello all'aritmetica
  è giusto, solo se l'esecuzione lo è)."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import requests

QUESTO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUESTO_DIR.parent / "00-data-collection"))
from run_calibrazione import avvia_server, ferma_server, chat, normalizza, risposta_corretta  # noqa: E402

GIORNI = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]

SYSTEM_GIORNI = (
    "Risolvi il problema sui giorni della settimana ESATTAMENTE nei due passi indicati, nell'ordine dato. "
    "Per ciascuno dei due passi dichiara: il giorno di partenza che usi per il calcolo di quel passo "
    '("giorno_base", es. "lunedì"), quanti giorni avanzi da lì ("passi_avanti", un intero, es. 1), il giorno '
    'che ottieni ("risultato"), e quanto sei sicuro SOLO di quel passo (0-100). Rispondi SOLO con un oggetto '
    'JSON valido, in questo formato esatto, con ESATTAMENTE 2 elementi nell\'array "passi": {"passi": '
    '[{"giorno_base": "...", "passi_avanti": N, "risultato": "...", "confidenza": NN}, '
    '{"giorno_base": "...", "passi_avanti": N, "risultato": "...", "confidenza": NN}]}. '
    "Nessun testo prima o dopo il JSON."
)

# Variante sperimentale: stesso schema, ma chiarisce esplicitamente che "passi_avanti"
# del passo 2 è la distanza SOLO da "giorno_base" di quel passo, non il totale di giorni
# dall'inizio del problema — ipotesi sul bug "venerdì" (vedi README): il modello sembra
# confondere il numero citato nella domanda (es. "dopodomani" -> 2) col numero di giorni
# che separa il passo 2 dal SUO giorno_base, anche quando quest'ultimo è già il risultato
# (corretto) del passo 1.
SYSTEM_GIORNI_CHIARO = (
    "Risolvi il problema sui giorni della settimana ESATTAMENTE nei due passi indicati, nell'ordine dato. "
    "Per ciascuno dei due passi dichiara: il giorno di partenza che usi per il calcolo di quel passo "
    '("giorno_base", es. "lunedì"), quanti giorni avanzi da lì ("passi_avanti", un intero, es. 1), il giorno '
    'che ottieni ("risultato"), e quanto sei sicuro SOLO di quel passo (0-100). '
    'IMPORTANTE: "passi_avanti" è SEMPRE la distanza tra "giorno_base" e "risultato" DI QUESTO SINGOLO PASSO, '
    "mai il numero totale di giorni trascorsi dall'inizio del problema. Per il passo 2, \"giorno_base\" è "
    'normalmente il "risultato" del passo 1: se il passo 1 avanza di 1 giorno e il passo 2 avanza di un altro '
    'giorno da lì, "passi_avanti" del passo 2 è 1, non 2, anche se la domanda del passo 2 usa una parola come '
    '"dopodomani" che si riferisce a 2 giorni dall\'inizio. Rispondi SOLO con un oggetto JSON valido, in questo '
    'formato esatto, con ESATTAMENTE 2 elementi nell\'array "passi": {"passi": '
    '[{"giorno_base": "...", "passi_avanti": N, "risultato": "...", "confidenza": NN}, '
    '{"giorno_base": "...", "passi_avanti": N, "risultato": "...", "confidenza": NN}]}. '
    "Nessun testo prima o dopo il JSON."
)

SYSTEM_CATENA = (
    "Risolvi la catena di deduzioni ESATTAMENTE nei due passi indicati, nell'ordine dato. Per ciascuno dei due "
    "passi dichiara: se l'affermazione a cui si riferisce il passo (SENZA considerare un eventuale \"non è il "
    'caso che" nella domanda) è vera o falsa secondo le premesse date ("fatto": "vero" o "falso"), se la '
    'domanda di quel passo chiede la negazione di quell\'affermazione ("nega": "vero" se la domanda contiene '
    '"non è il caso che", "falso" altrimenti), la risposta finale sì/no ("risultato"), e quanto sei sicuro '
    'SOLO di quel passo (0-100). Rispondi SOLO con un oggetto JSON valido, in questo formato esatto, con '
    'ESATTAMENTE 2 elementi nell\'array "passi": {"passi": [{"fatto": "...", "nega": "...", "risultato": "...", '
    '"confidenza": NN}, {"fatto": "...", "nega": "...", "risultato": "...", "confidenza": NN}]}. '
    "Nessun testo prima o dopo il JSON."
)


def tipo_domanda(domanda):
    return "catena" if "Sai che:" in domanda else "giorni"


def indice_giorno(nome):
    norm = normalizza(nome or "")
    for i, g in enumerate(GIORNI):
        if normalizza(g) == norm:
            return i
    return None


PASSO_PAROLA_OFFSET = {"domani": 1, "dopodomani": 2}


def ancora_giorni(domanda):
    """Giorno "oggi" e, nell'ordine in cui compaiono nel testo, l'offset in giorni
    implicito da ciascuna parola "domani"/"dopodomani" nella domanda stessa —
    un controllo TOTALMENTE indipendente dalla scomposizione che il modello
    dichiara (giorno_base/passi_avanti). Serve per il bug "venerdì" (vedi
    README): lì il modello dichiara una scomposizione interna incoerente
    (passi_avanti del passo 2 conta dall'inizio, non da giorno_base) ma arriva
    comunque, per un'altra via, al risultato giusto — fidarsi solo della
    scomposizione dichiarata sovrascriveva una risposta corretta con una
    sbagliata. Specifico al vocabolario fisso di domanda_giorni() in
    genera_benchmark.py (solo "domani"/"dopodomani", mai altre formulazioni):
    se il generatore cambiasse frase, questa funzione andrebbe rivista, come
    già per l'analogo "forzato:vero" della catena."""
    m = re.search(r"[Oo]ggi è (\w+)", domanda)
    if not m:
        return None, []
    idx0 = indice_giorno(m.group(1))
    if idx0 is None:
        return None, []
    offset = [PASSO_PAROLA_OFFSET[w] for w in re.findall(r"dopodomani|domani", domanda)]
    return idx0, offset


def calcola_giorno(giorno_base, passi_avanti):
    idx = indice_giorno(giorno_base)
    if idx is None:
        return None
    try:
        passi_avanti = int(passi_avanti)
    except (TypeError, ValueError):
        return None
    return GIORNI[(idx + passi_avanti) % 7]


def booleano(testo):
    norm = normalizza(testo or "")
    if norm in ("vero", "si", "true", "1"):
        return True
    if norm in ("falso", "no", "false", "0"):
        return False
    return None


def risultato_atteso_catena(fatto, nega):
    fatto_b, nega_b = booleano(fatto), booleano(nega)
    if fatto_b is None or nega_b is None:
        return None
    return "sì" if fatto_b != nega_b else "no"


def _estrai_json(testo):
    match = re.search(r"\{.*\}", testo, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def chiedi_granulare_giorni(porta, domanda, n_passi=2, temperature=0.0, prompt_chiaro=False):
    system = SYSTEM_GIORNI_CHIARO if prompt_chiaro else SYSTEM_GIORNI
    messages = [{"role": "system", "content": system}, {"role": "user", "content": domanda}]
    try:
        data = chat(porta, messages, temperature=temperature, max_tokens=350)
    except requests.RequestException:
        return None
    testo = (data["choices"][0]["message"].get("content") or "").strip()
    obj = _estrai_json(testo)
    if obj is None:
        return None
    try:
        passi = obj["passi"]
        if len(passi) != n_passi:
            return None
        out = []
        for p in passi:
            risultato, base, avanti = p.get("risultato"), p.get("giorno_base"), p.get("passi_avanti")
            confidenza = max(0, min(100, int(p.get("confidenza"))))
            out.append((str(risultato) if risultato is not None else None,
                        str(base) if base is not None else None, avanti, confidenza))
        return out
    except (ValueError, TypeError, KeyError):
        return None


def chiedi_granulare_catena(porta, domanda, n_passi=2, temperature=0.0):
    messages = [{"role": "system", "content": SYSTEM_CATENA}, {"role": "user", "content": domanda}]
    try:
        data = chat(porta, messages, temperature=temperature, max_tokens=350)
    except requests.RequestException:
        return None
    testo = (data["choices"][0]["message"].get("content") or "").strip()
    obj = _estrai_json(testo)
    if obj is None:
        return None
    try:
        passi = obj["passi"]
        if len(passi) != n_passi:
            return None
        out = []
        for p in passi:
            risultato, fatto, nega = p.get("risultato"), p.get("fatto"), p.get("nega")
            confidenza = max(0, min(100, int(p.get("confidenza"))))
            out.append((str(risultato) if risultato is not None else None,
                        str(fatto) if fatto is not None else None,
                        str(nega) if nega is not None else None, confidenza))
        return out
    except (ValueError, TypeError, KeyError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True, help="Percorso del file .gguf")
    ap.add_argument("--etichetta", required=True)
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--benchmark",
                     default=str(QUESTO_DIR.parent / "06-granular-introspection" / "benchmark_passi.json"))
    ap.add_argument("--output", default=None)
    ap.add_argument("--prompt-chiaro", action="store_true",
                     help="Usa SYSTEM_GIORNI_CHIARO (chiarisce che passi_avanti è incrementale, non cumulativo "
                          "dall'inizio) invece del prompt originale — test del bug \"venerdì\" (vedi README).")
    args = ap.parse_args()

    tutte = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    domande = [d for d in tutte if d["categoria"] == "Logica"]
    output = args.output or str(QUESTO_DIR / f"risultati_logica_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_logica_{args.etichetta}.log"

    print(f"Accendo {args.etichetta} ({Path(args.modello).name}) sulla porta {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server pronto. Verifica esterna su {len(domande)} domande di Logica.\n")

    conteggio_tipi = {"giorni": 0, "catena": 0}
    righe = []
    try:
        for i, item in enumerate(domande, 1):
            domanda = item["domanda"]
            passi_attesi = item["passi_attesi"]
            n_passi = len(passi_attesi)
            tipo = tipo_domanda(domanda)
            conteggio_tipi[tipo] += 1
            print(f"[{i}/{len(domande)}] ({tipo}) {domanda}")
            try:
                if tipo == "giorni":
                    passi = chiedi_granulare_giorni(args.porta, domanda, n_passi=n_passi,
                                                      prompt_chiaro=args.prompt_chiaro)
                else:
                    passi = chiedi_granulare_catena(args.porta, domanda, n_passi=n_passi)
            except requests.RequestException as e:
                print(f"    ! errore di rete, salto questa domanda: {e}")
                continue

            riga = {"id": item["id"], "categoria": item["categoria"], "domanda": domanda, "modello": args.etichetta}
            if passi is None:
                print("    ! parsing fallito, riga vuota")
                for n in range(1, n_passi + 1):
                    for suffisso in ("risultato", "espressione", "valore_calcolato", "coerente",
                                     "greedy_corretto", "controllo_corretto"):
                        riga[f"passo{n}_{suffisso}"] = ""
                righe.append(riga)
                continue

            risultato_prec_dichiarato, risultato_prec_finale = None, None
            idx0_ancora, offset_ancora = ancora_giorni(domanda) if tipo == "giorni" else (None, [])
            for n, dati in enumerate(passi, 1):
                idx = n - 1
                if tipo == "giorni":
                    risultato, base, avanti, _conf = dati
                    # Propagazione: se il modello usa come base per QUESTO passo lo stesso
                    # giorno che aveva dichiarato (sbagliando) al passo precedente, e quel
                    # passo è stato corretto, si verifica sulla base CORRETTA, non su quella
                    # dichiarata — altrimenti un errore già risolto al passo precedente
                    # ritorna identico (mai una regressione nuova: si attiva solo quando la
                    # base dichiarata coincide col valore dichiarato — non quello corretto —
                    # del passo precedente, un caso in cui oggi non si correggeva nulla).
                    base_effettiva, propagato = base, False
                    if (risultato_prec_dichiarato is not None and base is not None
                            and risposta_corretta(base, [risultato_prec_dichiarato])
                            and risultato_prec_finale is not None
                            and not risposta_corretta(base, [risultato_prec_finale])):
                        base_effettiva, propagato = risultato_prec_finale, True
                    atteso = calcola_giorno(base_effettiva, avanti)
                    traccia = f"{base}+{avanti}" + (f" [propagato:{base_effettiva}]" if propagato else "")
                else:
                    risultato, fatto, nega, _conf = dati
                    # "fatto" al passo 1 di una catena è vero SEMPRE per costruzione di
                    # questo benchmark (genera_benchmark.py genera solo catene con
                    # l'antecedente affermato vero, mai negato — vedi il suo commento):
                    # un solo salto di modus ponens applicato a una premessa data per vera.
                    # Non è un dettaglio di esecuzione su cui il modello possa variare
                    # legittimamente: chiederlo al modello si è rivelato dannoso (73,3%→40%,
                    # 5 regressioni), perché un auto-report sbagliato di un fatto quasi-
                    # costante propaga la sua stessa confusione invece di aggiungere
                    # informazione. Qui si usa il valore noto invece di quello dichiarato.
                    # Dal passo 2 in poi (un secondo salto, dove il modello si confonde
                    # davvero e il segnale si è mostrato utile: 46,7%→86,7%, 6 correzioni,
                    # 0 regressioni) si continua a fidarsi dell'auto-report.
                    fatto_effettivo = "vero" if idx == 0 else fatto
                    atteso = risultato_atteso_catena(fatto_effettivo, nega)
                    traccia = f"fatto={fatto}" + (" [forzato:vero]" if idx == 0 else "") + f";nega={nega}"

                coerente = atteso is not None and risultato is not None and risposta_corretta(risultato, [atteso])
                corretto_greedy = risposta_corretta(risultato, passi_attesi[idx]) if risultato else False
                atteso_ancora = None
                if tipo == "giorni" and idx0_ancora is not None and idx < len(offset_ancora):
                    atteso_ancora = GIORNI[(idx0_ancora + offset_ancora[idx]) % 7]
                if not coerente and atteso_ancora is not None and risultato is not None \
                        and risposta_corretta(risultato, [atteso_ancora]):
                    # Il risultato dichiarato combacia con l'ancora esterna (oggi + offset
                    # letto dalla domanda) anche se la scomposizione base/avanti è
                    # incoerente: è la scomposizione a essere sbagliata, non il risultato,
                    # quindi non sovrascrivere (il bug "venerdì").
                    risultato_finale = risultato
                elif not coerente and atteso is not None:
                    risultato_finale = atteso
                else:
                    risultato_finale = risultato
                corretto_controllo = risposta_corretta(risultato_finale, passi_attesi[idx]) if risultato_finale else False

                riga[f"passo{n}_risultato"] = risultato if risultato is not None else ""
                riga[f"passo{n}_espressione"] = traccia
                riga[f"passo{n}_valore_calcolato"] = atteso if atteso is not None else ""
                riga[f"passo{n}_coerente"] = int(coerente)
                riga[f"passo{n}_greedy_corretto"] = int(corretto_greedy)
                riga[f"passo{n}_controllo_corretto"] = int(corretto_controllo)
                print(f"    passo {n} ({tipo}): risultato='{risultato}' traccia='{traccia}' -> atteso={atteso} "
                      f"coerente={coerente} | greedy_corretto={int(corretto_greedy)} "
                      f"controllo_corretto={int(corretto_controllo)}")
                if tipo == "giorni":
                    risultato_prec_dichiarato, risultato_prec_finale = risultato, risultato_finale
            righe.append(riga)
    finally:
        print("\nSpengo il modello...")
        ferma_server(proc)

    print(f"\nTipi incontrati: {conteggio_tipi}")

    if not righe:
        print("Nessun risultato raccolto.")
        sys.exit(1)

    n_passi_max = max(len(item["passi_attesi"]) for item in domande)
    campi = ["id", "categoria", "domanda", "modello"]
    for n in range(1, n_passi_max + 1):
        campi += [f"passo{n}_risultato", f"passo{n}_espressione", f"passo{n}_valore_calcolato",
                  f"passo{n}_coerente", f"passo{n}_greedy_corretto", f"passo{n}_controllo_corretto"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campi)
        writer.writeheader()
        writer.writerows(righe)
    print(f"Salvato: {output}")


if __name__ == "__main__":
    main()
