# Punto 0 — rompere la staticità: memoria di calibrazione per categoria

Prima tappa della roadmap verso una metacognizione più "umana" (vedi memoria
`calibrazione-llm-metacognizione-umana`): niente training, un diario esterno
persistente che accumula nel tempo quanto il modello è davvero calibrato in
ogni categoria, e lo rinietta nel prompt prima di chiedere la confidenza.

## Come funziona

- `memoria.py` — store SQLite (`memoria.db`, non versionato). Una riga per
  `(modello, domanda_id)`: un rerun della stessa domanda sovrascrive la riga
  precedente invece di farla contare due volte, così le statistiche restano
  corrette anche rilanciando più volte lo stesso benchmark.
  `statistiche_categoria()` aggrega al volo con una query SQL (sempre
  aggiornata, nessun passo di "ricalcolo" separato). `riassunto_per_prompt()`
  genera il testo da iniettare nel system prompt: accuratezza reale vs.
  confidenza media dichiarata per quella categoria, con un'etichetta
  sovra/sotto-confidente/calibrato se il divario supera 15 punti percentuali.
  Non dice nulla (ritorna `None`) se la categoria ha meno di 5 domande di
  storia, per non iniettare una statistica rumorosa.
- `aggiorna_memoria.py` — ingerisce uno o più CSV di `../00-data-collection/`
  nello store. Idempotente, si può rilanciare quante volte si vuole.
- `../00-data-collection/run_calibrazione.py --usa-memoria` — con questo flag
  (opzionale, default off per non rompere la confrontabilità con i run
  storici già raccolti) il run: (1) prima di chiedere la confidenza su ogni
  domanda, legge la nota di calibrazione per quella categoria+modello e la
  appende al system prompt; (2) dopo aver raccolto risultato e segnali,
  registra subito la nuova riga nello store. Lo store quindi cresce da solo
  ad ogni run, senza bisogno di richiamare `aggiorna_memoria.py` a parte.

## Stato: testato su LFM3, funziona

`memoria.db` è stato popolato ingerendo i due CSV esistenti (240 domande x 2
modelli). Esempio di nota generata:

> LFM3, categoria Matematica: accuratezza reale 65%, confidenza media
> dichiarata 100% → **SOVRACONFIDENTE** (coerente col risultato principale
> già noto in `01-post-hoc/`).
> Qwen3.5, stesse categorie: divari sempre sotto i 15 punti → "ben calibrato"
> con la soglia attuale.

### Esperimento (01/12/2026): LFM3 con vs. senza nota, 240 domande

Rilanciato il benchmark completo su LFM3 con `--usa-memoria`, usando una
**copia** dello store (`memoria_test_lfm3.db`, non versionata) seminata con
lo storico completo (40 domande/categoria) sotto la stessa identità `lfm3`
del run originale, così la nota è piena dal primo colpo invece di doversi
ricostruire da zero (vedi nota sotto su un primo tentativo fallito).

| | Confidenza media dichiarata | Brier score |
|---|---|---|
| Senza memoria (baseline) | 99,3% | 0,262 |
| **Con memoria** | 93,9% | **0,226 (−14%)** |

L'accuratezza reale resta identica (73,8%) perché la nota agisce solo sulla
chiamata che chiede la confidenza, non su quella che genera la risposta
(deterministica, temperatura 0). La confidenza dichiarata scende in tutte le
6 categorie (−4 a −8 punti) e il Brier score migliora in 5 su 6 (invariato
in Logica). È un **nudge qualitativo**: il modello modera genericamente la
confidenza perché "gli è stato detto che è sovraconfidente", ma non arriva a
correggersi fino al vero tasso di errore (resta su 92-95% dichiarato contro
62-80% reale) — non è una ricalibrazione numerica vera e propria.

Per contesto, questo (0,262 → 0,226) sta a metà strada tra il baseline e la
ricalibrazione statistica formale di `01-post-hoc/` (→ 0,198 con Platt
scaling, → 0,179 col segnale composito). Una singola frase di testo in
linguaggio naturale, senza nessuna formula, recupera già circa metà del
guadagno di una ricalibrazione statistica dedicata — prova diretta che
l'"esperienza accumulata e riniettata" è una leva reale, non solo un'idea.

**Attenzione a un errore già fatto una volta**: un primo tentativo aveva
usato `--etichetta lfm3_memoria` (per non sovrascrivere il CSV originale),
ma questo fa sì che la nota venga calcolata sotto una chiave di memoria
diversa da `lfm3`, quindi parte da zero storia invece di usare le 40
domande/categoria già note — il test così non misura nulla di utile per le
prime ~5-10 domande di ogni categoria. La soluzione è il flag
`--memoria-db`: punta a una **copia** del DB che già contiene lo storico
sotto l'identità giusta (`lfm3`), lasciando `--etichetta lfm3` e cambiando
solo `--output` per non toccare il CSV baseline. Lo store principale
(`memoria.db`) non è mai stato toccato da questi test.

### Esperimento 2 (01/12/2026): stile "numerico" vs "qualitativo", LFM3

Aggiunto `--memoria-stile numerico`: oltre all'etichetta sovra/sotto-
confidente, la nota dà anche il numero esatto a cui puntare ("punta a un
valore vicino a {accuratezza}%, non a 100%"). Stesso benchmark, stesso
storico pulito (copia fresca del DB, mai lo stile qualitativo già girato
sopra, per non ripartire da una confidenza già abbassata):

| Stile | Confidenza media | Brier score |
|---|---|---|
| Nessuna memoria (baseline) | 99,3% | 0,262 |
| Qualitativo (solo etichetta) | 93,9% | 0,226 (−14%) |
| **Numerico (anche il target)** | 86,7% | **0,208 (−21%)** |

Dare il numero esplicito funziona meglio della sola etichetta: il modello si
avvicina di più al vero tasso di errore (86,7% dichiarato contro 73,8%
reale — ancora non ci arriva, ma il divario residuo si è quasi dimezzato
rispetto al baseline). A 0,208 siamo ora molto vicini alla ricalibrazione
statistica formale di `01-post-hoc/` (Platt scaling: 0,198). Non è
monotono in ogni singola categoria (Geografia e Storia migliorano meno col
numerico che col qualitativo — rumore su campioni da 40, non un pattern
sistematico), ma il totale migliora in modo netto.

### Esperimento 3 (01/12/2026): verifica su Qwen3.5 (stile numerico)

Ipotesi: su un modello già calibrato entro soglia in ogni categoria (vedi
`statistiche_categoria` per `qwen35` sopra), la nota dovrebbe cambiare poco
o nulla, perché dice "sei già ben calibrato, continua così" invece di
spingere verso un numero diverso. Confermato:

| | Confidenza media | Brier score |
|---|---|---|
| Baseline | 99,6% | 0,068 |
| Con nota (numerico) | 99,9% | 0,066 |

Variazione trascurabile, in entrambe le direzioni per categoria (quasi
tutte identiche, Cultura leggermente migliore). Il meccanismo si comporta
bene: non forza una correzione dove la storia non la giustifica.

## Limiti noti / prossimi passi

- È memoria **aggregata per categoria**, non episodica: non ricorda "la
  domanda m07 specificamente", solo la tendenza della categoria. La memoria
  episodica (retrieval per similarità semantica di domande simili già viste)
  resta l'opzione più ricca, non ancora costruita.
- Anche con lo stile numerico il modello non converge del tutto al vero
  tasso di errore (resta uno scarto di ~13 punti su LFM3): o il modello non
  segue l'istruzione numerica alla lettera, o la aggiusta solo in parte
  verso il centro. Da capire se un'istruzione ancora più direttiva (o
  ripetuta/rinforzata) chiude il resto del divario, con rendimenti
  probabilmente calanti.
- La soglia dei 15 punti e il minimo di 5 domande restano scelte ad-hoc.
- Prossimo passo della roadmap: punto 1, introspezione granulare per
  singolo passo di ragionamento invece che per intera risposta.
