# Punto 4, seconda via — un trust-score ESTERNO, zero introspezione

`09-meta-meta/` ha provato quattro volte a chiedere al modello "quanto ti
fidi del tuo stesso giudizio" in linguaggio naturale — e si è rotto in
quattro modi diversi (nessuna discriminazione, copia meccanica di un
numero, segnale parziale o invertito, rumore senza ancoraggio). L'ipotesi
qui è diversa: **non chiedere nulla al modello**. Calcolare il punteggio di
fiducia da un orchestratore esterno, usando solo segnali già misurati
altrove nel progetto — nessuna chiamata nuova al modello per la prima
validazione.

## Due quantità distinte

- **`confidenza_esterna(q)`** — una ricostruzione esterna di "quanto
  fidarsi che questa risposta sia corretta", da (a) l'accuratezza storica
  della categoria (idea di `05-memoria/`, qui ricalcolata **leave-one-out**
  dai CSV di `00-raccolta-dati/` per non validare sugli stessi dati con cui
  si costruisce la stima) e (b) il margine di accordo nel resampling (già
  in quei CSV, colonna `self_consistency` — quanto è NETTA la maggioranza,
  non solo qual è, idea di `07-ciclo-controllo/`). Gioca lo stesso ruolo
  della confidenza dichiarata dal modello: si valuta con lo stesso Brier
  score, confrontabile direttamente con i numeri già noti.
- **`trust_score(q)`** — quanto la confidenza DICHIARATA dal modello è
  d'accordo con la ricostruzione esterna (`100 - |dichiarata - esterna|`).
  Risponde alla domanda originale del punto 4 senza mai interrogare il
  modello.

Un terzo segnale previsto dalla formula (`trust_score.py`, funzione
`applica_flag_verifica`) — il flag di incoerenza della verifica esterna di
`08-feedback-esterno/` — qui è sempre `None`: quei benchmark non condividono
gli ID domanda con `00-raccolta-dati/`. Integrarlo richiede allineare gli
ID, lasciato come estensione futura.

## Metodologia di validazione

`gamma` (l'unico parametro libero della formula) è tarato **solo sui dati
di LFM3** con una piccola grid search che minimizza il Brier score di
`confidenza_esterna` in leave-one-out, poi **congelato e applicato
invariato** a Qwen3.5-9B — un vero test fuori campione, non una
ri-validazione sugli stessi dati con cui si è tarata la formula, come
richiesto. Nessuna nuova chiamata al modello: tutto calcolato dai CSV già
raccolti in `00-raccolta-dati/`.

## Risultati (`python3 valida_trust_score.py`)

Gamma tarato su LFM3: **0,3** (Brier di taratura 0,191).

| Modello | Brier dichiarata | Brier `confidenza_esterna` | Rif. composito (`01-post-hoc/`) |
|---|---|---|---|
| LFM3-1.7B (taratura) | 0,262 | **0,191** (−27%) | 0,179 |
| Qwen3.5-9B (fuori campione) | 0,068 | **0,051** (−25%) | 0,041 |

**Questo è il risultato solido**: una stima costruita SENZA mai leggere la
confidenza dichiarata dal modello (solo storico di categoria + margine di
resampling) batte la confidenza dichiarata su entrambi i modelli, con
`gamma` tarato su un solo modello e applicato invariato all'altro — e lo fa
avvicinandosi parecchio al segnale composito di `01-post-hoc/`, che invece
USA la confidenza dichiarata (più entropia) come input e viene tarato con
cross-validation a 5 fold sugli stessi dati che valuta. Il confronto non è
perfettamente alla pari (il composito ha più informazione e una taratura
più sofisticata), ma il divario residuo (0,191 vs 0,179; 0,051 vs 0,041) è
piccolo.

| Modello | Pearson(trust_score, errore reale per domanda) | Spearman |
|---|---|---|
| LFM3-1.7B | −0,17 | −0,10 |
| Qwen3.5-9B | **−0,49** | −0,24 |

Segnale reale ma modesto su LFM3, più netto su Qwen3.5-9B — a differenza di
`09-meta-meta/` (dove il segnale più forte, seppur parziale, era su LFM3 e
quello su Qwen3.5-9B era invertito), qui è il modello più capace a dare la
discriminazione per-domanda più pulita.

## Un avvertimento onesto, non da nascondere

La correlazione a livello di categoria è quasi perfetta — **Pearson
(trust medio per categoria, gap reale) = −1,00 su LFM3, −0,98 su
Qwen3.5-9B** — un numero che, isolato, sembrerebbe una validazione
clamorosa (e che risolverebbe in un colpo solo l'inversione di segno vista
nella scelta forzata di `09-meta-meta/`, dove LFM3 dava −0,76 e Qwen3.5-9B
+0,75). **Non bisogna fidarsene senza il contesto**: la confidenza
dichiarata, su entrambi i modelli, è quasi piatta per categoria (98,9-100%
circa — verificato di nuovo qui, stesso fenomeno già noto dal capitolo 2
del report). Quando la confidenza dichiarata è quasi costante,
`confidenza_esterna(q)` coincide quasi solo con l'accuratezza storica della
categoria, e `trust_score` si riduce algebricamente a qualcosa di molto
vicino a `100 − gap_reale` — una correlazione vicina a −1 è allora in buona
parte una conseguenza aritmetica di un fatto già noto, non una scoperta
indipendente. Il confronto onesto su questo aspetto resta quello Brier
score sopra e la correlazione per-domanda (più debole, ma genuinamente
fuori da questo problema perché lì la confidenza dichiarata non è
perfettamente costante domanda per domanda).

## Disaggregazione per categoria (stesso giorno)

Il Pearson per-domanda aggregato su tutte e 6 le categorie insieme (-0,17
LFM3, -0,49 Qwen3.5-9B) poteva nascondere categorie dove il segnale è forte
e altre dove è assente. Ricalcolato SEPARATAMENTE dentro ciascuna categoria:

| Categoria | LFM3 Pearson | Qwen3.5-9B Pearson | Qwen3.5-9B % corretto |
|---|---|---|---|
| Cultura | +0,10 | −0,52 | 92,5% |
| Geografia | −0,23 | −0,17 | 97,5% |
| Logica | +0,21 | −0,30 | 87,5% |
| Matematica | −0,07 | **−0,75** | 87,5% |
| Scienza | −0,19 | −0,80 | 95,0% |
| Storia | −0,19 | −0,43 | 100,0% |

**Su LFM3**: debole e incoerente in ogni singola categoria (nessun segno
stabile) -- non è una media che nasconde un sottoinsieme forte, è debole
ovunque. Conferma il risultato aggregato, non lo cambia.

**Su Qwen3.5-9B**: qui la disaggregazione cambia la lettura. Ispezionando
riga per riga **Storia** (100% corretto): 39 domande su 40 sono identiche
(corretto, confidenza dichiarata 100, errore reale 0) -- tutto il "segnale"
di quel -0,43 viene da un SOLO punto fuori norma (`s22`). Una correlazione
dominata da un singolo outlier non è un risultato affidabile, a prescindere
dal segno. Lo stesso vale, in misura minore, per Geografia/Scienza/Cultura
(tutte ≥92,5% corrette: pochissimi errori, quindi pochissima varianza reale
da correlare). **Dove invece ci sono errori veri da diagnosticare**
(Matematica e Logica, 87,5% corrette) il segnale è genuino e ben
comportato: ispezionando Matematica riga per riga, le 5 risposte sbagliate
hanno tutte un margine di resampling più basso (0,20-0,60) delle risposte
giuste (quasi tutte 1,00), e il trust-score lo riflette correttamente
(68-81 sulle sbagliate contro 90 sulle giuste) -- Pearson −0,75 qui è un
risultato reale, non un artefatto.

**Lezione, coerente col resto del progetto**: il meccanismo funziona quando
ci sono errori reali su cui calibrarsi -- la stessa "zona intermedia di
capacità" già vista in `06-introspezione-granulare/` (un modello troppo
bravo su un compito non lascia abbastanza varianza da poter validare
nulla, indipendentemente da quanto sia buono il metodo).

**Bug trovato nel processo, da segnalare**: la funzione `spearman()`
riusata da `analizza_meta_meta.py` non gestisce i pareggi (rank ties) --
con molte righe identiche (comune quando l'accuratezza è alta) assegna
ranghi arbitrari invece di mediarli tra i pareggiati, producendo valori
inaffidabili proprio nei casi degeneri sopra (es. Storia: Spearman +0,75
nonostante 39/40 righe identiche). Non corretto qui per non alterare la
comparabilità con i numeri già pubblicati nel report; da tenere a mente se
si riusa `spearman()` su dati con molti pareggi.

## Versione operativa: agganciato al DB live di `05-memoria/` (stesso giorno)

Tutto sopra usa un leave-one-out statico sui CSV già raccolti, utile solo
per validare la formula. `trust_live.py` è la versione pensata per l'uso
reale: legge lo storico direttamente da `memoria.db` (lo stesso database
che `05-memoria/` aggiorna ogni volta che arriva una risposta nuova), via
una nuova funzione `statistiche_estese()` (come `statistiche_categoria()`
di `memoria.py`, ma include anche la media di `self_consistency`, che qui
serve e quella non restituiva). Stessa soglia di prudenza già usata altrove
nel progetto: se la categoria ha meno di 5 domande storiche, ritorna `None`
invece di inventare una statistica rumorosa.

**Prova end-to-end reale** (`demo_domanda_nuova.py`, non una simulazione):
una domanda nuova, mai vista prima ("Quanto fa 34 moltiplicato 28?"), posta
a LFM3 davvero acceso su `llama-server`. Il modello dichiara confidenza
100% (il solito pattern), ma il resampling a 5 campioni mostra un accordo
bassissimo (margine 0,2 — il modello esplora anche la via sbagliata 2772
prima di convergere su 952 nella risposta finale, corretta). Combinando
questo con lo storico live di LFM3/Matematica (accuratezza 65%, margine
medio storico 0,525), `confidenza_esterna` scende a **55,2** e
`trust_score` segnala che la confidenza dichiarata (100) NON è ben
supportata (55,2) — un avviso corretto nel merito (il resampling mostra
davvero forte incertezza) anche se in questo caso specifico la risposta
finale è risultata giusta: il trust-score misura quanto la sicurezza
dichiarata è GIUSTIFICATA dall'evidenza, non se la risposta è corretta.
La risposta è poi stata registrata in `memoria.db` (`n` per
LFM3/Matematica: 40→41), chiudendo il ciclo operativo completo
(domanda → risposta → trust-score → aggiornamento dello storico per la
prossima domanda).

## Come rilanciare

```bash
cd 10-trust-esterno
python3 valida_trust_score.py       # nessuna chiamata al modello, legge i CSV di 00-raccolta-dati/
python3 trust_live.py               # nessuna chiamata al modello, legge il DB live di 05-memoria/
python3 demo_domanda_nuova.py       # vera chiamata al modello (accende/spegne llama-server da solo)
```

## Convergenza nel tempo (20 domande nuove in sequenza, stesso giorno)

`sequenza_convergenza.py` fa girare 20 domande nuove di Matematica (mai
viste da LFM3, `benchmark_sequenza.json`) una dopo l'altra sullo stesso
server, registrando ogni risposta in `memoria.db` SUBITO dopo averla
valutata, cosi' la domanda successiva vede uno storico già aggiornato —
vero utilizzo in sequenza, non 20 chiamate indipendenti. `analizza_convergenza.py`
(nessuna chiamata nuova al modello) guarda se la stima di accuratezza
storica si stabilizza o continua a oscillare liberamente:

- La stima storica (accuratezza per `lfm3/Matematica`) è rimasta in un
  intervallo di **5,6 punti** (61,8%-67,4%) per tutte le 20 domande nuove,
  mentre n cresceva da 41 a 60.
- Per confronto, l'errore standard binomiale ATTESO a n=41 (p≈0,66) è
  ±7,4 punti, a n=61 è ±6,1 punti — l'intervallo osservato sta dentro la
  banda di rumore attesa per questo n, niente che suggerisca una deriva
  sistematica (ma 20 domande sono troppo poche per dimostrare rigorosamente
  una convergenza asintotica, solo per escludere un comportamento
  chiaramente instabile).
- L'accuratezza calcolata SOLO sulle 20 domande nuove (indipendente dallo
  storico pregresso) chiude al 60,0%, contro la stima storica pre-sequenza
  del 65,9% — entro meno di una deviazione standard, coerente.

**Lettura onesta**: nessuna prova spettacolare di convergenza (il campione
è troppo piccolo), ma nessun segnale di instabilità o deriva: il
meccanismo si comporta in modo sensato.

## Un intervento vero: astenersi quando il trust-score è basso (stesso giorno)

Prima idea, provata e SCARTATA da un controllo di coerenza: sovraccrivere
la risposta con la maggioranza del resampling quando il trust-score è
basso (lo stesso meccanismo di `07-ciclo-controllo/`, innescato dal
trust-score invece che da un flag per passo). Risultato: **0 casi su 20**
soddisfano contemporaneamente "trust basso" E "vera maggioranza disponibile
per agire" — tutte le 6 domande a trust basso hanno margine di resampling
0,2 (nessuna maggioranza). Non è un caso: `margine` entra sia nella
formula del trust-score sia nella regola "vera maggioranza" richiesta per
agire, quindi i due eventi sono quasi mutuamente esclusivi per
costruzione. Un limite strutturale scoperto empiricamente, non nascosto.

**Azione scelta invece**: astenersi (segnalare "da verificare" invece di
rispondere silenziosamente) quando `trust_score < 60` — non richiede una
maggioranza su cui agire, solo il trust-score stesso.

| | Accuratezza | Copertura |
|---|---|---|
| Senza intervento (tutte le 20 accettate) | 60,0% | 100% |
| **Selettiva, sulle 14 accettate** | **64,3%** | 70% |
| Sulle 6 astenute (non mostrate all'utente) | 50,0% | 30% |

Delle 6 domande astenute: 3 erano realmente sbagliate (astensione
corretta) e 3 erano in realtà giuste (falso allarme, costo d'opportunità)
— un 50/50, un effetto reale ma modesto, su un campione piccolo (n=20, solo
6 astenute). **Questo è il primo punto nel progetto in cui un segnale
calcolato esternamente cambia davvero il comportamento** (rispondere o no),
non solo lo osserva — anche se l'effetto, qui, è piccolo e va
ri-misurato su più domande prima di fidarsene.

## Prossimi passi, se si riprende

- Allineare gli ID domanda con `08-feedback-esterno/` per integrare
  davvero il terzo segnale (flag di verifica), oggi sempre `None` anche
  nella versione live.
- Ripetere la sequenza di convergenza su un campione più grande (100+
  domande) e su Qwen3.5-9B, per una prova meno rumorosa.
- L'astensione selettiva è stata misurata su un solo giro di 20 domande,
  soglia=60 scelta senza una vera taratura: ripetere con una soglia tarata
  su un set di sviluppo separato, e su più categorie/modelli.
- Risolvere il conflitto strutturale trovato (margine usato sia nel
  trust-score sia nel gate d'azione "vera maggioranza"): servirebbe un
  segnale di margine indipendente da quello usato per il trust-score (es.
  campioni diversi per i due scopi) per rendere utilizzabile anche la via
  della sovrascrittura, non solo l'astensione.
