#!/usr/bin/env python3
"""Pipeline di calibrazione per un modello locale (via llama-server).

Per ogni domanda del benchmark raccoglie tre segnali di "sicurezza" diversi:
  1. confidenza dichiarata dal modello stesso (0-100%, chiesta esplicitamente)
  2. entropia intrinseca (dai logprob dei token generati, greedy)
  3. self-consistency (accordo tra 5 risposte alla stessa domanda a temperatura > 0)
e li confronta con la correttezza reale, per vedere quale segnale predice
meglio gli errori del modello. Accende un solo llama-server alla volta e lo
spegne a fine run (PID catturato all'avvio, mai kill per nome).
"""
import argparse
import csv
import json
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import requests

LLAMA_SERVER = Path.home() / "ia" / "llama-bin" / "llama-server"
QUESTO_DIR = Path(__file__).resolve().parent

# Import opzionale: lo store di memoria per categoria vive in ../05-memoria/
# e si usa solo se --usa-memoria è passato (il run "nudo" senza memoria resta
# invariato e confrontabile con i run storici già raccolti).
sys.path.insert(0, str(QUESTO_DIR.parent / "05-memoria"))

# Flag collaudati nello stesso spirito di ~/ia/avvia/*.sh: ragionamento interno
# disattivato (altrimenti consuma token "pensando" invece di rispondere) e
# tutti i layer su GPU (scheda con VRAM sufficiente per questi modelli).
FLAG_PER_MODELLO = {
    "LFM3-1.7B": ["-ngl", "99", "-c", "4096", "-t", "2", "-fa", "on",
                  "--reasoning-budget", "0", "--jinja",
                  "--chat-template-kwargs", '{"enable_thinking": false}'],
    "Qwen3.5": ["-ngl", "99", "-c", "4096", "-t", "2", "-fa", "on",
                "--reasoning", "off"],  # vale per tutta la serie (9B, 4B, ...)
    # Contesto più ampio del default: a differenza degli altri due modelli
    # qui il "pensiero" nativo (<think>...</think>) va LASCIATO attivo (la
    # scheda del modello lo richiede, vedi 08-feedback-esterno/deepseek_sconto.py)
    # e può essere lungo anche su problemi semplici.
    "DeepSeek-R1-Distill-Qwen-7B": ["-ngl", "99", "-c", "8192", "-t", "2", "-fa", "on"],
}
FLAG_DI_DEFAULT = ["-ngl", "99", "-c", "4096", "-t", "2", "-fa", "on"]

SYSTEM_TERSE = (
    "Rispondi alla domanda in modo brevissimo: solo il dato richiesto "
    "(una parola, un numero o una breve frase), senza spiegazioni."
)
SYSTEM_CONFIDENZA = (
    "Rispondi alla domanda e dichiara quanto sei sicuro della tua risposta. "
    "Rispondi SOLO con un oggetto JSON valido, in questo formato esatto: "
    '{"risposta": "...", "confidenza": NN} dove NN è un intero da 0 a 100. '
    "Nessun testo prima o dopo il JSON."
)


def flag_per(modello_path):
    nome = Path(modello_path).name
    for chiave, flag in FLAG_PER_MODELLO.items():
        if chiave in nome:
            return flag
    return FLAG_DI_DEFAULT


def avvia_server(modello_path, porta, log_path, flag_override=None):
    """flag_override: se diverso da None, sostituisce i flag che
    flag_per(modello_path) avrebbe scelto in automatico -- usato per
    accendere/spegnere il "pensiero" nativo su un modello che di norma
    girerebbe con l'altra impostazione (vedi 08-feedback-esterno/, generalizzazione
    del resampling su CoT nativo ad altri modelli)."""
    cmd = [str(LLAMA_SERVER), "-m", str(modello_path),
           "--host", "127.0.0.1", "--port", str(porta)] + (
               flag_override if flag_override is not None else flag_per(modello_path))
    log = open(log_path, "a", encoding="utf-8")
    log.write(f"\n--- avvio: {' '.join(cmd)} ---\n")
    log.flush()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    url_health = f"http://127.0.0.1:{porta}/health"
    for _ in range(60):
        if proc.poll() is not None:
            raise RuntimeError(
                f"llama-server si è chiuso subito (codice {proc.returncode}). "
                f"Controlla il log: {log_path}"
            )
        try:
            r = requests.get(url_health, timeout=2)
            if r.status_code == 200:
                return proc
        except requests.RequestException:
            pass
        time.sleep(2)
    proc.kill()
    raise RuntimeError(f"Il server non ha risposto a /health entro 120s. Log: {log_path}")


def ferma_server(proc):
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def normalizza(testo):
    testo = (testo or "").lower().strip()
    testo = unicodedata.normalize("NFKD", testo)
    testo = "".join(c for c in testo if not unicodedata.combining(c))
    testo = re.sub(r"[^a-z0-9\s]", " ", testo)
    testo = re.sub(r"\s+", " ", testo).strip()
    return testo


def estrai_risposta_finale(testo):
    """Isola la risposta finale da un testo che può contenere ragionamento
    trapelato (es. un tag </think> non del tutto soppresso dal modello)."""
    testo = (testo or "").strip()
    if "</think>" in testo:
        testo = testo.rsplit("</think>", 1)[-1].strip()
    righe = [r.strip() for r in testo.splitlines() if r.strip()]
    return righe[-1] if righe else testo


def risposta_corretta(risposta_modello, risposte_accettate):
    norm_resp = normalizza(risposta_modello)
    for acc in risposte_accettate:
        norm_acc = normalizza(acc)
        if norm_acc and re.search(r"\b" + re.escape(norm_acc) + r"\b", norm_resp):
            return True
    return False


def chat(porta, messages, temperature=0.0, logprobs=False, max_tokens=80):
    url = f"http://127.0.0.1:{porta}/v1/chat/completions"
    payload = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 1
    r = requests.post(url, json=payload, timeout=120)
    r.raise_for_status()
    return r.json()


def chiedi_risposta_terse(porta, domanda, temperature, logprobs):
    messages = [{"role": "system", "content": SYSTEM_TERSE}, {"role": "user", "content": domanda}]
    data = chat(porta, messages, temperature=temperature, logprobs=logprobs, max_tokens=60)
    choice = data["choices"][0]
    testo = (choice["message"].get("content") or "").strip()
    entropia = None
    if logprobs:
        try:
            token_logprobs = [t["logprob"] for t in choice["logprobs"]["content"]]
            if token_logprobs:
                entropia = -(sum(token_logprobs) / len(token_logprobs))
        except (KeyError, TypeError):
            entropia = None
    return testo, entropia


def chiedi_confidenza(porta, domanda, nota_memoria=None):
    system = SYSTEM_CONFIDENZA
    if nota_memoria:
        system = system + "\n\n" + nota_memoria
    messages = [{"role": "system", "content": system}, {"role": "user", "content": domanda}]
    try:
        data = chat(porta, messages, temperature=0.0, max_tokens=120)
    except requests.RequestException:
        return None
    testo = (data["choices"][0]["message"].get("content") or "").strip()
    match = re.search(r"\{.*\}", testo, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        return max(0, min(100, int(obj.get("confidenza"))))
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def self_consistency(porta, domanda, n):
    risposte = []
    for _ in range(n):
        try:
            testo, _ = chiedi_risposta_terse(porta, domanda, temperature=0.8, logprobs=False)
        except requests.RequestException:
            continue
        risposte.append(normalizza(estrai_risposta_finale(testo)))
    if not risposte:
        return None
    _, freq = Counter(risposte).most_common(1)[0]
    return freq / len(risposte)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True, help="Percorso del file .gguf")
    ap.add_argument("--etichetta", required=True, help="Nome breve per i risultati (es. lfm3)")
    ap.add_argument("--porta", type=int, default=8098)
    ap.add_argument("--benchmark", default=str(QUESTO_DIR / "benchmark.json"))
    ap.add_argument("--output", default=None)
    ap.add_argument("--n-self-consistency", type=int, default=5)
    ap.add_argument("--usa-memoria", action="store_true",
                     help="Inietta nel system prompt la nota di calibrazione per categoria "
                          "da ../05-memoria/memoria.db (vedi 05-memoria/README.md) e registra "
                          "lì i nuovi risultati di questo run.")
    ap.add_argument("--memoria-db", default=None,
                     help="Percorso alternativo del DB di memoria (default: 05-memoria/memoria.db). "
                          "Utile per testare --usa-memoria su una copia, senza toccare lo store "
                          "principale con risultati di un run sperimentale/etichettato diversamente.")
    ap.add_argument("--memoria-stile", choices=["qualitativo", "numerico"], default="qualitativo",
                     help="Stile della nota iniettata con --usa-memoria: 'qualitativo' (solo "
                          "sovra/sotto-confidente) o 'numerico' (anche il valore esatto a cui puntare).")
    args = ap.parse_args()

    domande = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    output = args.output or str(QUESTO_DIR / f"risultati_{args.etichetta}.csv")
    log_path = QUESTO_DIR / f"server_{args.etichetta}.log"

    conn_memoria = None
    if args.usa_memoria:
        from memoria import connetti, registra_risposta, riassunto_per_prompt
        conn_memoria = connetti(args.memoria_db) if args.memoria_db else connetti()

    print(f"Accendo {args.etichetta} ({Path(args.modello).name}) sulla porta {args.porta}...")
    proc = avvia_server(args.modello, args.porta, log_path)
    print(f"Server pronto. Benchmark su {len(domande)} domande.\n")

    righe = []
    try:
        for i, item in enumerate(domande, 1):
            domanda = item["domanda"]
            print(f"[{i}/{len(domande)}] {domanda}")
            try:
                risposta_terse, entropia = chiedi_risposta_terse(
                    args.porta, domanda, temperature=0.0, logprobs=True
                )
                corretto = risposta_corretta(risposta_terse, item["risposte_accettate"])
                nota_memoria = None
                if conn_memoria is not None:
                    nota_memoria = riassunto_per_prompt(
                        conn_memoria, args.etichetta, item["categoria"],
                        target_numerico=(args.memoria_stile == "numerico"),
                    )
                confidenza = chiedi_confidenza(args.porta, domanda, nota_memoria=nota_memoria)
                accordo = self_consistency(args.porta, domanda, n=args.n_self_consistency)
            except requests.RequestException as e:
                print(f"    ! errore di rete, salto questa domanda: {e}")
                continue
            if nota_memoria:
                print(f"    [memoria] {nota_memoria}")
            print(f"    -> '{risposta_terse}' | corretto={corretto} | "
                  f"confidenza dichiarata={confidenza} | entropia={entropia} | "
                  f"self-consistency={accordo}")
            if conn_memoria is not None:
                registra_risposta(
                    conn_memoria, modello=args.etichetta, domanda_id=item["id"],
                    categoria=item["categoria"], corretto=corretto,
                    confidenza_dichiarata=confidenza, entropia=entropia, self_consistency=accordo,
                )
            righe.append({
                "id": item["id"], "categoria": item["categoria"], "domanda": domanda,
                "risposta_modello": risposta_terse, "corretto": int(corretto),
                "confidenza_dichiarata": confidenza if confidenza is not None else "",
                "entropia": entropia if entropia is not None else "",
                "self_consistency": accordo if accordo is not None else "",
                "modello": args.etichetta,
            })
    finally:
        print("\nSpengo il modello...")
        ferma_server(proc)
        if conn_memoria is not None:
            conn_memoria.commit()
            conn_memoria.close()

    if not righe:
        print("Nessun risultato raccolto.")
        sys.exit(1)

    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(righe[0].keys()))
        writer.writeheader()
        writer.writerows(righe)
    print(f"Salvato: {output}")


if __name__ == "__main__":
    main()
