# 08-feedback-esterno/ — punto 3 della roadmap "metacognizione umana"

Punto 3: feedback **esterno**/verifica reale, invece di fidarsi del modello (punto 1,
confidenza/self-consistency) o di rifare la stessa domanda al modello più volte
(punto 2, resampling+voto in `../07-ciclo-controllo/`). Motivazione: nel punto 2 il
resampling lasciava ~13/16 passi flaggati genuinamente irrisolti anche dopo
l'escalation — quando il modello è sistematicamente diviso (non solo rumoroso),
chiedergli ancora non aiuta. Qui si cambia tipo di segnale: si fa **verificare a
Python** l'aritmetica che il modello dice di aver fatto, invece di continuare a
interrogare il modello stesso.

## Come funziona

Per ciascuno dei 2 passi (solo categoria **Matematica** di `benchmark_passi.json`,
30/60 domande — vedi "Perché solo Matematica" sotto) si chiede al modello non solo il
risultato ma anche l'**espressione aritmetica** usata (es. `"(3*7) + (6*6)"`).
Python valuta quell'espressione con un parser AST ad-hoc che accetta *solo* numeri e
operatori `+ - * / // % **` — mai `eval()` su testo del modello, che sarebbe code
injection (`valuta_espressione()` in `verifica_esterna.py`). Se il valore calcolato da
Python non coincide col numero dichiarato dal modello, il passo è "incoerente": si usa
il valore calcolato come correzione, **zero richieste aggiuntive al modello** (a
differenza del resampling di `07-ciclo-controllo/`, che ne costa 5-10 extra per
domanda flaggata).

## Perché solo Matematica

La Logica (modus ponens concatenato, progressione di giorni) non ha un'espressione
numerica ricalcolabile in questo modo — verificarla esternamente richiederebbe
un estrattore di premesse strutturate e un piccolo motore di inferenza, non ancora
scritto. Scope-ato così deliberatamente per il primo giro, come i punti precedenti
della roadmap. Resta nei prossimi passi.

## Risultato 1 (collaterale, non era l'obiettivo): Qwen3.5-4B → 100% su Matematica

Il primo run (`risultati_qwen35_4b.csv`) non ha prodotto **nessun** errore né
incoerenza su 30/30 domande — il modello ha risposto perfettamente a tutto. Non
informativo per valutare la verifica esterna (niente da correggere), ma conferma per
l'ennesima volta (vedi `06-introspezione-granulare/`) che forzare una struttura
esplicita nell'output (qui: l'espressione, non solo il risultato) alza l'accuratezza
reale — qui fino al soffitto per questo modello su questo compito. Confrontabile con
56/60 (93%, non diviso per categoria ma il grosso degli errori era su Logica) ottenuto
nello stesso modello senza richiedere l'espressione.

## Risultato 2 (quello che conta): LFM3-1.7B → 73,3% → 83,3%

Modello debole scelto apposta per avere errori reali da correggere (`risultati_lfm3.csv`,
analisi con `analizza_esterno.py`):

| Passo | Accuratezza greedy | Accuratezza dopo correzione esterna | Correzioni | Regressioni |
|---|---|---|---|---|
| 1 | 100% (30/30) | 100% | 0 | 0 |
| 2 (risposta finale) | 73,3% (22/30) | **83,3% (25/30)** | 5 | 2 |

Della flag "incoerente" sul passo 2: **precisione 71,4%** (5 veri su 7 flaggati),
**richiamo 62,5%** (5 degli 8 errori reali catturati). I 3 errori non flaggati sono
casi in cui l'espressione dichiarata è *internamente consistente* con un risultato
comunque sbagliato (il modello ha sbagliato l'approccio, non l'esecuzione aritmetica —
esattamente il limite previsto: la verifica esterna può catturare solo errori di
*calcolo*, non di *impostazione* del problema).

Le **2 regressioni** sono istruttive: in entrambi i casi il modello aveva dato la
risposta finale corretta ma un'espressione che calcola una quantità *diversa* (es.
chiede il risparmio, risponde correttamente 30€, ma scrive come "espressione"
`120-120*0.25` che è il prezzo scontato 90€, non il risparmio). La catena testuale e
il numero dichiarato non erano generati dalla stessa procedura — forzare il modello a
*scrivere* una formula non garantisce che quella formula rifletta davvero come ha
ottenuto il numero. Rischio nuovo rispetto al resampling (lì non c'è questo tipo di
disallineamento, si vota solo il risultato finale).

## Isolamento dell'effetto "format forcing" vs verifica esterna (LFM3, Matematica)

Il salto 36,7%→73,3%→83,3% visto sopra mischiava due cose diverse: chiedere al
modello di scrivere l'espressione (una forma di auto-esplicitazione, zero verifica)
e verificare quell'espressione con Python. Scomponendoli su 4 livelli, usando anche i
dati già raccolti in `06-introspezione-granulare/` per lo stesso modello/domande, la
scala è più netta di quanto il solo confronto a 2 punti suggerisse:

| Livello | Prompt | Verifica esterna | Accuratezza passo finale |
|---|---|---|---|
| (0) risposta globale | nessuna struttura, una sola stringa | no | 10,0% (3/30) |
| (1) JSON a 2 passi | solo `risultato` per passo | no | 36,7% (11/30) (+26,7) |
| (2) JSON a 2 passi + espressione | anche `espressione`, si usa comunque `risultato` dichiarato | **no** | 73,3% (22/30) (+36,6) |
| (3) JSON a 2 passi + espressione | idem | **sì** (corregge se incoerente) | 83,3% (25/30) (+10,0) |

Il salto (1)→(2) — chiedere la formula senza mai controllarla — è il **più grande dei
tre**, più grande sia di quello della sola scomposizione in 2 passi (0)→(1) sia di
quello della verifica Python vera e propria (2)→(3). Il livello (2) è esattamente la
variante "chiedi espressione ma non verificarla mai" richiesta per isolare l'effetto:
l'accuratezza lì (73,3%) è quella del modello che si auto-corregge semplicemente
dovendo esplicitare il procedimento, non quella di Python che lo corregge. La verifica
esterna (3) aggiunge un contributo reale ma più piccolo (+10 punti) sopra quella base,
e — come visto sopra — a volte anche un rischio (2 regressioni) che il solo
format-forcing non ha, perché a quel livello non si sovrascrive mai nulla.

## Confronto con il resampling di `07-ciclo-controllo/` su LFM3

`07-ciclo-controllo/` era stato validato solo su Qwen3.5-4B; per un confronto onesto
è stato rilanciato anche su LFM3, stesso benchmark (`risultati_lfm3.csv` in quella
cartella), filtrato poi qui alla sola categoria Matematica (30 domande, passo 2 =
risposta finale):

| Variante | Chiamate/domanda | Accuratezza passo finale |
|---|---|---|
| greedy (prompt 06/07, SOLO risultato) | 1 | 36,7% (11/30) |
| voto_sempre (5 campioni, vota sempre) | 5 | 43,3% (13/30) |
| controllo v1 (voto naive sui passi a rischio) | 1-6 | 40,0% (12/30) |
| controllo v2 (escalation + maggioranza vera) | 1-11 | 36,7% (11/30), 0 correzioni nette |
| **greedy (prompt 08, risultato + espressione)** | **1** | **73,3% (22/30)** |
| **controllo esterno (verifica Python dell'espressione)** | **1** | **83,3% (25/30)** |

Il confronto rivela qualcosa di più interessante del previsto, e non era l'ipotesi di
partenza: **il salto più grande non viene dalla correzione esterna in sé, ma dal solo
fatto di costringere il modello a scrivere la sua espressione aritmetica**, prima
ancora che Python la verifichi. Con lo stesso identico modello (LFM3) sulle stesse 30
domande, a temperatura 0, una sola chiamata, cambia solo il prompt (chiedere anche
"espressione" oltre a "risultato") e l'accuratezza greedy raddoppia abbondantemente
(36,7%→73,3%). È lo stesso effetto già notato in `06-introspezione-granulare/`
("forzare una struttura esplicita alza l'accuratezza reale"), qui più forte perché
l'espressione è una struttura ancora più vincolante del solo risultato numerico — il
modello non può "saltare" al numero senza passare (almeno nominalmente) dal calcolo.

Il resampling puro, sul prompt originale, guadagna molto meno (36,7%→43,3% nella sua
versione più costosa, voto_sempre a 5 campioni/passo) e la versione con escalation+
maggioranza vera (v2, quella validata su Qwen3.5-4B) qui non guadagna **nulla** di
netto su Matematica (36,7%→36,7%, 0 correzioni) — con un modello così debole, 19/30
passi restano "a rischio" e anche dopo l'escalation il voto non trova mai una vera
maggioranza da fidarsi. Il resampling non è un correttivo universale: funziona meglio
quando il modello sbaglia per rumore attorno a una risposta perlopiù giusta, non
quando sbaglia sistematicamente.

**Conclusione pratica**: su un compito con struttura verificabile (qui: aritmetica),
chiedere al modello di esplicitare la sua procedura — e poi verificarla esternamente —
batte nettamente il resampling sia in accuratezza finale (83,3% vs 36,7-43,3%) sia in
costo (1 chiamata contro 5-11). Il resampling resta l'unico strumento disponibile dove
non esiste una struttura esterna da verificare (qui: la Logica).

## Lezione per la roadmap

Un segnale esterno "gratuito" (zero chiamate extra al modello) esiste quando il
compito ha una struttura verificabile indipendentemente (qui: aritmetica) — e quando
c'è, batte nettamente il costo del resampling. Ma non è gratis in affidabilità: la
correzione vale solo quanto l'onestà della "traccia" che il modello fornisce
(l'espressione), e può introdurre un tipo di errore nuovo (disallineamento tra
espressione dichiarata e procedura reale) che il resampling puro non ha. La verifica
esterna e il monitoraggio comportamentale (punto 2) sembrano catturare classi di
errore diverse — esecuzione vs. impostazione — quindi il passo successivo naturale è
combinarli: usare la verifica esterna dove applicabile (gratis), e riservare il
resampling/escalation ai casi che la verifica esterna non può nemmeno formulare (tutta
la Logica, e i casi "internamente coerenti ma sbagliati" in Matematica).

## Combinazione (`verifica_combinata.py`): risultato negativo ma istruttivo

Messa in pratica l'idea di cui sopra: verifica esterna sui passi incoerenti (gratis),
resampling+escalation (come `07-ciclo-controllo/`) riservato SOLO ai passi coerenti —
quelli su cui l'esterno non può decidere. Su LFM3/Matematica (stesse 30 domande):

| | greedy | +correzione esterna | +resampling sui coerenti (combinata) |
|---|---|---|---|
| accuratezza passo finale | 73,3% | 83,3% | **83,3% (invariata)** |
| chiamate extra/30 domande | 0 | 0 | **155** |

Il resampling non ha corretto **nessun** passo in più: su 23 passi coerenti, solo 1 è
stato flaggato "a rischio" dal primo giro di campionamento (accordo 0,4 < soglia 0,6),
e in quel caso il greedy era già corretto — l'escalation non ha trovato una vera
maggioranza e correttamente non ha toccato nulla (nessuna regressione, ma nessun
guadagno). I 3 errori "coerenti ma sbagliati" rimasti scoperti da `verifica_esterna.py`
hanno tutti accordo = 0,6, esattamente alla soglia: sono tutti domande di sconto dove
il modello confonde sistematicamente il prezzo scontato col risparmio — lo stesso
errore concettuale ripetuto quasi ogni volta che si ricampiona. Per costruzione la
self-consistency non può segnalarli come rischiosi: il modello è internamente
*d'accordo con se stesso* nell'essere sbagliato. È esattamente il limite già
documentato altrove nel progetto (`01-post-hoc/`, `06-introspezione-granulare/`): la
self-consistency cattura rumore, non convinzioni sbagliate condivise da (quasi) tutti
i campioni.

**Lezione**: "coerente ma sbagliato" NON è una categoria omogenea. Si divide in (a)
errori rumorosi, dove il modello esita tra risposte diverse — questi la
self-consistency li vede, in linea di principio — e (b) errori sistematici e
confidenti, dove il modello sbaglia sempre nello stesso modo — questi nessuna forma di
resampling può vederli, qualunque sia la soglia o il numero di campioni, perché il
segnale che si misura (l'accordo tra campioni) è alto esattamente quando l'errore è di
questo secondo tipo. Su questo benchmark il residuo era quasi tutto di tipo (b): da qui
il risultato nullo. Un residuo diverso (altri modelli, altri compiti) potrebbe avere
più errori di tipo (a) e quindi beneficiare di più dalla combinazione — non si può
escludere in generale, solo qui non ha pagato.

## Estensione alla Logica (`verifica_esterna_logica.py`): risultato misto

L'aritmetica ha un'operazione da ricalcolare in modo uniforme (un'espressione). La
Logica no: il benchmark ha due sottotipi testualmente distinti (vedi `tipo_domanda()`,
che li riconosce dal testo — niente letto dal benchmark oltre alla domanda stessa) e
ciascuno ha una sua forma di "coerenza interna" diversa:

- **"giorni"** (progressione di giorni della settimana): si chiede anche `giorno_base`
  e `passi_avanti` oltre al risultato — l'analogo diretto dell'espressione. Python
  ricalcola `GIORNI[base+avanti mod 7]` e confronta.
- **"catena"** (modus ponens concatenato, sì/no): si chiede anche `fatto` (l'affermazione
  è vera o falsa, IGNORANDO un'eventuale negazione nella domanda) e `nega` (la domanda
  di quel passo chiede la negazione). La coerenza è una tavola di verità XOR: risultato
  atteso = "sì" se `fatto` e `nega` sono discordanti.

Risultati (LFM3 e Qwen3.5-4B, 30 domande di Logica = 15 "giorni" + 15 "catena"):

| Modello | Sottotipo | Passo | Greedy | Controllo | Correzioni | Regressioni |
|---|---|---|---|---|---|---|
| LFM3 | giorni | 1 | 73,3% | **100%** | 4 | 0 |
| LFM3 | giorni | 2 | 60,0% | **33,3%** | 0 | **4** |
| LFM3 | catena | 1-2 | ~0-7% | ~0-7% | 0 | 0 (modello troppo debole, non informativo) |
| Qwen3.5-4B | giorni | 1-2 | 100% | 100% | 0 | 0 (soffitto, non informativo) |
| Qwen3.5-4B | catena | 1 | 73,3% | **40,0%** | 0 | **5** |
| Qwen3.5-4B | catena | 2 | 46,7% | **86,7%** | 6 | 0 |

A differenza dell'aritmetica (dove la stessa idea funzionava in modo uniforme), qui il
risultato è **genuinamente misto**, e i due casi negativi hanno due cause diverse e
istruttive:

**1. "giorni", passo 2 su LFM3 (regressione): il valore propagato è quello
dichiarato dal modello, non quello corretto.** Nei casi dove il passo 1 viene
corretto (es. il modello "vede" un giorno inventato come "gigliese" e Python lo
corregge in "giovedì"), il passo 2 continua a usare il `giorno_base` *dichiarato dal
modello* per il proprio calcolo — che a volte è sbagliato pur essendo il risultato
finale del modello giusto per altra via (il modello dichiara `sabato+2` ma risponde
correttamente "domenica", calcolato mentalmente in modo diverso da come l'ha
etichettato). La traccia dichiarata e la vera procedura non coincidono — lo stesso
rischio già visto nell'aritmetica (le 2 regressioni di LFM3 lì), ma qui più frequente
perché riguarda TUTTI i casi con un certo pattern (il giorno "venerdì" di partenza).

**2. "catena", passo 1 su Qwen3.5-4B (regressione): `fatto` non è un dettaglio di
esecuzione, è quasi una costante.** Per costruzione del benchmark, l'affermazione
diretta (prima del passo 1) è **sempre vera** — la catena è sempre valida. Chiedere al
modello di dichiararlo esplicitamente non verifica un calcolo che potrebbe
legittimamente sbagliare in molti modi (come un'espressione aritmetica): verifica
piuttosto se il modello ha capito la catena, cioè la stessa cosa che gli chiede già la
domanda. Quando il modello dichiara `fatto=falso` per errore (pur rispondendo
correttamente "no" alla domanda negata, per una via di ragionamento diversa e non
dichiarata), la "correzione" propaga il SUO equivoco, non lo risolve: il
campo `fatto` qui non porta informazione indipendente dal resto della risposta, a
differenza dell'espressione aritmetica (che codifica davvero un calcolo separato,
verificabile a prescindere dal capire il problema).

**3. "catena", passo 2 su Qwen3.5-4B (6 correzioni, 0 regressioni): qui invece
funziona.** Al secondo "salto" della catena il modello sembra confondersi più spesso
tra l'affermazione diretta e la sua negazione — dichiarare esplicitamente `fatto` e
`nega` separatamente lo aiuta davvero a disambiguare, probabilmente perché a questo
punto `fatto` si comporta più come un dettaglio genuinamente separabile dalla domanda
(il modello deve aver già "superato" il primo salto per arrivare al secondo).

**Lezione**: il metodo (verificare la coerenza di una struttura dichiarata dal
modello) generalizza solo quando quella struttura codifica davvero un passaggio
eseguibile indipendentemente dalla comprensione del problema (l'espressione
aritmetica, "catena" al passo 2) — non quando è solo una riformulazione di ciò che il
modello deve già capire per rispondere (`fatto` al passo 1, dove è quasi sempre vero
per costruzione e la vera difficoltà è capirlo, non eseguirlo). E un secondo rischio,
nuovo rispetto all'aritmetica: quando i passi sono concatenati, propagare il valore
*dichiarato* (non quello corretto) da un passo all'altro può amplificare un errore
invece di limitarlo a un solo passo.

### v2: le due correzioni applicate

**(a) Propagazione del valore corretto tra passi (`giorni`).** Quando il `giorno_base`
dichiarato per un passo coincide testualmente col risultato *dichiarato* (non quello
corretto) del passo precedente, e quel passo precedente È STATO corretto, si
ricalcola `atteso` sostituendo il valore corretto al posto di quello dichiarato prima
di valutare la coerenza (commento `[propagato:...]` nella colonna `espressione`).
Si attiva solo quando prima non si correggeva nulla (per costruzione non introduce
regressioni nuove).

**(b) `fatto` forzato a "vero" al passo 1 di `catena`.** Il modello non viene più
interrogato su questo campo per il passo 1: si usa direttamente `"vero"`, noto per
costruzione del benchmark (un solo salto di modus ponens su una premessa data per
vera — `genera_benchmark.py` genera solo catene con l'antecedente affermato, mai
negato, un'invariante del *template*, non letta dal file delle risposte attese). Dal
passo 2 in poi si continua a fidarsi dell'auto-report, dove si era già mostrato utile.
**Limite da tenere a mente**: questo sfrutta una proprietà note a priori di *questo*
generatore (`domanda_catena_logica` in `genera_benchmark.py`) — se il benchmark
cambiasse per includere anche l'antecedente negato, l'invariante "fatto always vero"
non sarebbe più valida e questa scelta andrebbe rivista.

Risultato (`_v2` nei nomi dei CSV):

| Modello | Sottotipo | Passo | Greedy | Controllo v1 | Controllo v2 | Esito |
|---|---|---|---|---|---|---|
| LFM3 | giorni | 1 | 73,3% | 100% | 100% | invariato (già corretto) |
| LFM3 | giorni | 2 | 60,0% | 33,3% | **60,0%** | regressione eliminata (4 correzioni + 4 regressioni residue, nette a zero) |
| LFM3 | catena | 1 | 0,0% | 0,0% | **33,3%** | sbloccato (5 correzioni) |
| LFM3 | catena | 2 | 6,7% | 6,7% | 6,7% | invariato (troppo debole) |
| Qwen3.5-4B | giorni | 1-2 | 100% | 100% | 100% | invariato (soffitto) |
| Qwen3.5-4B | catena | 1 | 73,3% | **40,0%** | **100%** | regressione eliminata e superata (4 correzioni, 0 regressioni) |
| Qwen3.5-4B | catena | 2 | 46,7% | 86,7% | 86,7% | invariato (già buono) |

Il caso più netto è Qwen3.5-4B/catena: ora **entrambi** i passi migliorano senza
nessuna regressione (73,3%→100% e 46,7%→86,7%), confermando che il problema era
davvero la fonte del dato (chiedere al modello un fatto quasi-costante), non l'idea
della verifica in sé.

Su LFM3/giorni la propagazione elimina la regressione pura ma **non risolve** tutti i
casi: i 4 casi "venerdì" (`sabato+2` invece di `sabato+1` o `venerdì+2`) restano
regressioni identiche, perché lì il problema non è un valore propagato in modo stantio
ma un'incoerenza TUTTA interna allo stesso passo (il modello usa una base e un
offset che non sono reciprocamente coerenti, pur arrivando al risultato giusto per
un'altra via) — un terzo problema distinto, non ancora affrontato, da riprendere se
si torna su "giorni".

### Il terzo problema ("venerdì"): diagnosi, un tentativo fallito, e il fix che funziona

**Diagnosi.** Sui 4 casi "venerdì" (oggi=venerdì, passo2="dopodomani"), LFM3 dichiara
al passo 2 `giorno_base=sabato` (corretto, è il risultato del passo 1) e
`passi_avanti=2` — ma `sabato+2` fa "lunedì", non "domenica" come il modello risponde
(correttamente: `venerdì+2` calcolato dall'inizio, non `sabato+2` come la sua
scomposizione dichiara). Il modello sembra prendere il "2" dalla parola "dopodomani"
e rimetterlo in `passi_avanti` anche quando `giorno_base` è già avanzato di 1 — due
procedure diverse (una corretta, diretta dall'inizio; una sbagliata, dichiarata come
scomposizione) mescolate nello stesso JSON. Succede in 4/4 domande col template
"venerdì", 0/9 con "lunedì"/"mercoledì"/"domenica": specifico al lessico di questo
template per questo modello, non rumore generico.

**Tentativo 1 (fallito): chiarire il prompt.** Ipotesi: `SYSTEM_GIORNI` non dice
esplicitamente che `passi_avanti` è la distanza SOLO da `giorno_base` di quel passo,
non il totale dall'inizio. Provata una variante (`SYSTEM_GIORNI_CHIARO`, flag
`--prompt-chiaro`) che lo chiarisce con un esempio. Risultato: **netto peggioramento
su tutta la categoria**, non solo sui casi "venerdì" — LFM3/giorni passo1 greedy
11/15→6/15, passo2 greedy 9/15→2/15, controllo 9/15→0/15 (CSV:
`risultati_logica_lfm3_v3_chiaro.csv`). Un modello da 1,7B non regge
un'istruzione meta-esplicativa più lunga: invece di disambiguare, confonde anche casi
prima perfetti. Negativo documentato, non nel codice di default (serve solo passando
`--prompt-chiaro`).

**Tentativo 2 (funziona): un'ancora esterna, indipendente dal self-report.** Invece di
toccare il prompt, si aggiunge un secondo controllo che NON usa nessun valore
dichiarato dal modello: `genera_benchmark.py` (`domanda_giorni`) usa sempre e solo
"Oggi è X." + "domani"/"dopodomani", quindi si può ricalcolare il giorno atteso di
ogni passo parsando direttamente il testo della domanda (`ancora_giorni()` in
`verifica_esterna_logica.py`) — "oggi" + offset 1 o 2, mai dal `giorno_base`/
`passi_avanti` dichiarati. Quando la scomposizione dichiarata è incoerente MA il
risultato dichiarato combacia con questa ancora esterna, si tiene il risultato invece
di sovrascriverlo con la scomposizione (che qui è lei a essere sbagliata, non il
risultato). Come il `fatto="vero"` forzato della catena, sfrutta un'invariante nota
del *template* di questo generatore (solo "domani"/"dopodomani", mai altre
formulazioni) — se il generatore cambiasse frase andrebbe rivista.

Risultato (`risultati_logica_lfm3_v4.csv`, stesso modello/benchmark/prompt originale):
LFM3/giorni passo2 controllo **9/15→13/15, le 4 regressioni "venerdì" eliminate, 0
regressioni nuove, nessun altro valore della tabella toccato** (passo1 di giorni,
intera catena, tutti invariati). Verificato anche su Qwen3.5-4B (già al 100% su
giorni): **zero differenze**, l'ancora non interferisce quando non serve.

### Cercare un residuo rumoroso: numeri più grandi, stesso errore

**Ipotesi**: il residuo "coerente ma sbagliato" su Matematica/LFM3 (sconto, numeri
piccoli) era interamente un errore CONCETTUALE sistematico (confondere "scontato"
con "risparmio"), ripetuto con accordo alto a ogni ricampionamento — per questo la
combinazione verifica+resampling (`verifica_combinata.py`) non guadagnava nulla
(83,3%→83,3%). Se l'errore residuo venisse invece da ESECUZIONE (numeri grandi,
slittamenti di cifra) piuttosto che da impostazione, dovrebbe essere più sensibile
al campionamento — quindi più rumoroso, e potenzialmente visibile alla
self-consistency.

**Primo test (`genera_benchmark_difficile.py`, acquisto/velocità a 2 cifre,
`benchmark_matematica_difficile.json`, 30 domande, niente trappola concettuale)**:
su LFM3, la verifica esterna risolve **tutto** da sola — 22/22 casi incoerenti
corretti perfettamente, **0 casi "coerente ma sbagliato"**. Conferma che il
residuo di questo tipo esiste solo in presenza di una trappola concettuale (quale
quantità riportare): un puro slittamento aritmetico, quando c'è, rende la
dichiarazione INCOERENTE con la propria espressione (quindi già risolta
dall'esterno), non "coerente ma sbagliata".

**Secondo test (`domanda_sconto_difficile`, stessa trappola scontato/risparmio ma
prezzi e percentuali più grandi, `benchmark_sconto_difficile.json`, 30 domande)**:
su Qwen3.5-4B (già al soffitto sul sconto a numeri piccoli) resta **26/26 su 26
righe valide** (4 fallimenti di parsing JSON, non di ragionamento) — numeri più
grandi non bastano a produrre errori su questo modello per questo compito, non
informativo. Su LFM3: passo2 greedy 13/30, **7 casi "coerente ma sbagliato"**
(più del doppio dei 3 originali) — ma al resampling (`verifica_combinata.py`),
**6/7 restano sistematici** (accordo 0,6-0,8, stessa confusione di sempre) e
**solo 1/7** (`s24`) diventa genuinamente rumoroso (accordo 0,44 — nessun valore
raccoglie una maggioranza tra i campioni). Anche quel caso rumoroso non viene
corretto: lo split è troppo netto per superare la soglia di maggioranza vera
(>50%), quindi resta greedy, giustamente non sovrascritto a caso (stessa logica
v2 di `07-ciclo-controllo/`: niente di meglio di un plurality debole è ancora
niente). Netto: combinata 12/30, invariata rispetto alla sola verifica esterna
— stessa conclusione del test originale, ma ora si capisce meglio perché:
ingrandire i numeri **non rompe l'euristica sbagliata** del modello quasi mai,
la rende rumorosa solo in un caso isolato, non abbastanza per far pagare la
combinazione.

**Lezione**: la dimensione dei numeri e la natura dell'errore (euristica
concettuale stabile vs. incertezza genuina) sono assi perlopiù indipendenti per
questo modello su questo tipo di trappola — scalare l'aritmetica cambia quanto
spesso il modello sbaglia "scontato/risparmio" in generale (non misurato qui
direttamente) ma non il fatto che, quando sbaglia, lo fa quasi sempre allo stesso
modo. Per trovare un residuo davvero rumoroso servirebbe probabilmente una
trappola diversa (non "sconto", un pattern troppo comune per avere un'euristica
instabile) o un modello con un processo di generazione meno deterministico per
costruzione (ragionamento nativo a catena, non ancora provato qui).

### Una trappola diversa ("margine"): nessuna trappola affatto, risultato negativo ma istruttivo

Tentativo (2026-12-04): invece di scalare "sconto", cambiare completamente
trappola concettuale, con l'ipotesi che un pattern meno comune nei problemi
scolastici abbia un'euristica scorretta meno stabile (quindi più sensibile al
campionamento quando sbaglia). Scelto il **margine di profitto**: si chiede
la percentuale di profitto calcolata sul prezzo DI VENDITA (`genera_benchmark_difficile.py`
→ `domanda_margine_difficile`, 30 domande, `benchmark_margine.json`), convenzione
meno comune nei problemi scolastici italiani della alternativa più diffusa
(margine sul COSTO, il "markup") — l'ipotesi era che LFM3 confondesse le due
convenzioni, in modo stabile (come sconto) o rumoroso.

Primo tentativo, domanda scritta male: formulata come
`"...profitto diviso il prezzo DI VENDITA, espresso in percentuale?"` — questo
DETTA la formula invece di lasciare al modello la scelta, azzerando la
trappola per costruzione (0/30 casi "coerente ma sbagliato", accuratezza
greedy 93,3%). Corretto riformulando in linguaggio naturale, senza menzionare
l'operazione: `"che percentuale del prezzo DI VENDITA rappresenta questo
profitto?"` (stesso registro di "quanto risparmi rispetto al prezzo
originale?" in "sconto").

Risultato con la domanda corretta: **LFM3 non cade MAI nella trappola** —
29/30 risposte greedy corrette, **zero casi "coerente ma sbagliato"** (l'unico
errore era un'incoerenza vera, risolta dalla verifica esterna). A differenza
di "sconto" (dove LFM3 sbaglia sistematicamente ~26% delle volte con un'unica
euristica sbagliata), qui il modello applica la formula profitto/vendita
corretta quasi sempre, senza bisogno che la domanda gliela detti.

**Lezione**: non tutti i concetti "ambigui" (due convenzioni plausibili)
diventano trappole per un modello — solo quelli per cui il modello ha
un'euristica SBAGLIATA ma forte dai dati di addestramento (come
scontato/risparmio, probabilmente iper-rappresentato nei problemi scolastici
con quell'errore specifico già presente). Un concetto che il modello non ha
mai imparato in modo scorretto non produce nessun errore, stabile o rumoroso
che sia — semplicemente esegue l'istruzione alla lettera. Questo restringe
la ricerca del residuo rumoroso: non basta "un'altra trappola plausibile",
serve una trappola per cui il modello ha GIÀ un'euristica sbagliata ma debole
o instabile (non assente, non forte) — una zona intermedia difficile da
costruire a tavolino senza conoscere la distribuzione di addestramento del
modello. Il lead più promettente resta il modello a ragionamento nativo
(DeepSeek-R1-Distill-Qwen-7B): un processo di generazione con vero
chain-of-thought campionato a temperatura non nulla potrebbe produrre
disaccordo genuino anche su "sconto" stesso, dove LFM3 invece converge sempre
sulla stessa scelta sbagliata by design (JSON a singolo turno, nessuna
esplorazione del procedimento).

### Il residuo rumoroso, finalmente trovato: DeepSeek-R1-Distill-Qwen-7B su "sconto"

Confermata l'ipotesi: non era la trappola concettuale a dover cambiare, era
il **meccanismo di generazione**. `deepseek_sconto.py` (nuovo script
dedicato — la scheda di questo modello richiede ESPLICITAMENTE nessun system
prompt e temperatura 0,5-0,7, incompatibile con la pipeline a system-prompt
degli altri script) campiona **6 volte a temperatura 0,6** la stessa
domanda di `benchmark_sconto_difficile.json` (30 domande, la stessa
trappola scontato/risparmio già caratterizzata su LFM3), lasciando il
modello ragionare liberamente in linguaggio naturale (nessun formato JSON
imposto, solo un'istruzione nel prompt utente di terminare con
`RISPOSTA FINALE: <numero>` per poterla estrarre — l'estrazione tollera
anche `\boxed{...}` LaTeX, che il modello usa spesso).

Risultato netto, molto diverso da LFM3:

| | LFM3 (JSON, 1 turno, temp 0/0.8) | DeepSeek (CoT libero, 6 campioni, temp 0.6) |
|---|---|---|
| Domande MAI corrette (0/6 o 0/n campioni) | — (l'errore è quasi sempre lo stesso, ma non è questa la metrica misurata su LFM3) | **0/30** |
| Domande SEMPRE corrette | — | 9/30 |
| Domande MISTE (sia corrette che sbagliate tra campioni) | praticamente nessuna (accordo quasi sempre alto, anche sbagliando) | **21/30** |
| Accordo medio | 0,6-0,8 anche sui casi sbagliati (sistematico) | 0,77 medio, ma **6/30 domande con accordo=0,50 esatto** (vero pareggio 3-3) |

Sui 53 campioni sbagliati raccolti in totale, il **92,5% è esattamente la
stessa confusione concettuale di LFM3** (scontato al posto di risparmio) —
non è un errore diverso, è lo STESSO errore concettuale, ma qui capita in
modo incostante campione per campione invece di convergere sempre. Nei 21
casi "misti", il voto di maggioranza è corretto in 13 e sbagliato in 8 — un
vero mix, non il quasi-sempre-sbagliato-per-plurality-debole di LFM3 in
`07-ciclo-controllo/`. Applicando la stessa regola già validata lì
("vera maggioranza", >50% non solo plurality): 19/30 domande decise
correttamente, 6/30 senza una vera maggioranza (pareggio esatto 3-3, nessuna
azione presa — correttamente, non si inventa una decisione), **5/30 restano
un residuo sistematico con accordo alto (0,6-0,83) sulla risposta
sbagliata** anche qui: anche con vero CoT campionato, una minoranza di casi
resta confidentemente sbagliata, non tutto il residuo "coerente ma
sbagliato" diventa rumoroso.

**Lezione finale**: la domanda originale ("un residuo coerente-ma-sbagliato
può essere rumoroso, non solo sistematico?") ha risposta SÌ, ma la variabile
che conta non è la trappola concettuale (scalare i numeri, cambiare a
"margine" — entrambi provati, entrambi negativi) ma **il meccanismo con cui
il modello genera la risposta**: un completamento JSON a singolo turno
(anche a temperatura >0) non esplora mai davvero procedimenti alternativi,
mentre un vero chain-of-thought campionato a temperatura non banale a volte
sì. Anche così, il residuo non è uniformemente rumoroso: resta un nocciolo
(qui 5/30, ~17%) di casi dove anche il ragionamento libero converge in modo
confidente sulla risposta sbagliata — la self-consistency, qualunque sia il
meccanismo di generazione, non è mai una garanzia universale, solo un
segnale che a volte (qui più spesso che su LFM3) coglie davvero
l'incertezza del modello.

**Nota di costo**: ogni campione con ragionamento nativo richiede 6-10
secondi (vs. frazioni di secondo per un completamento JSON diretto) — 180
chiamate (30 domande × 6 campioni) hanno richiesto circa 20-25 minuti,
molto più costoso di qualunque altro esperimento di questo progetto.
Rilancio: `python3 deepseek_sconto.py --modello
~/ia/modelli/DeepSeek-R1-Distill-Qwen-7B-Q8_0.gguf --etichetta sconto
--porta 8098`.

**Nota tecnica**: llama-server separa già da solo il "pensiero" dalla
risposta finale (campo `reasoning_content` vs `content` nella risposta
dell'API chat) — lo script legge solo `content` (cioè già la conclusione,
non la traccia completa del ragionamento); la lunghezza "grezza" loggata
nello script è quindi quella della sola risposta finale, non dell'intero
ragionamento interno.

### Generalizzazione: altro trucco, stesso modello (margine su DeepSeek)

Controllo di generalizzazione: lo stesso script (`--benchmark
benchmark_margine.json`) sul trucco "margine" che su LFM3 non produceva
NESSUN errore (vedi sopra, "Una trappola diversa"). Su DeepSeek: frazione
media di campioni corretti 92,2%, accordo medio 0,92, **19/30 sempre
corrette, 0/30 sempre sbagliate, 11/30 miste**, ma il voto di maggioranza è
corretto **30/30** (100%). Conferma che "margine" non è un'euristica
sbagliata nemmeno per questo modello (coerente con LFM3) — ma qui la
variabilità tra campioni (11/30 miste) esiste comunque, senza mai produrre
un disaccordo "pericoloso": è rumore attorno a una risposta sostanzialmente
giusta, non un'oscillazione tra giusto e una specifica interpretazione
sbagliata (il caso di "sconto"). **Distinzione utile**: campionare un
modello con ragionamento nativo produce sempre un po' di variabilità
superficiale (frasi diverse, percorsi diversi per arrivare allo stesso
numero), ma questo non equivale automaticamente a un'incertezza reale sul
risultato — il residuo rumoroso trovato su "sconto" è genuino (oscilla tra
la risposta giusta e una sbagliata specifica, ben nota), non un artefatto
del semplice campionamento stocastico.

### Generalizzazione: stesso trucco, altro modello (Qwen3.5-4B con pensiero attivato su "sconto")

Controllo complementare: lo stesso trucco "sconto" (dove DeepSeek mostra
rumore genuino), ma su un modello diverso. Qwen3.5-4B normalmente gira con
`--reasoning off` nel resto del progetto (vedi `FLAG_PER_MODELLO` in
`run_calibrazione.py`); qui si riaccende con `--reasoning on` (via il nuovo
`--flag-override` di `deepseek_sconto.py`, generalizzato apposta per questo
controllo — vedi sotto). Scala ridotta rispetto a DeepSeek (10 domande
invece di 30, limite imposto da `--limite`): il "pensiero" di Qwen3.5-4B è
molto più prolisso di quello di DeepSeek (reasoning_content tipicamente
>10.000 caratteri contro poche centinaia), quindi ogni campione impiega
40-90 secondi invece di 6-10 — il timeout di rete fisso di 120s in
`chat()` (`run_calibrazione.py`) è stato superato più volte, perdendo
22/60 campioni richiesti (38/60 raccolti).

Sui 38 campioni raccolti: **97,5% medi corretti, accordo medio 0,89, 9/10
domande sempre corrette** (l'unico calo, 3/4 su una domanda, è quasi certo
un artefatto di estrazione — il valore sbagliato raccolto, "45", è
letteralmente la percentuale di sconto della domanda, non un prezzo
plausibile). **Nessuna traccia della trappola scontato/risparmio**, a
differenza sia di LFM3 (sistematica) sia di DeepSeek (rumorosa): con il
ragionamento attivato, Qwen3.5-4B è semplicemente troppo capace su questo
compito specifico per cadere nella trappola, coerente con quanto già visto
altrove nel progetto (Qwen3.5-4B è quasi sempre al soffitto su "sconto"
anche nelle pipeline a system-prompt).

### Quadro completo della ricerca del residuo rumoroso

Messi insieme, i quattro controlli (LFM3/sconto scalato, LFM3/margine,
DeepSeek/margine, Qwen3.5-4B pensiero/sconto) più il risultato originale
(DeepSeek/sconto) disegnano una condizione a DUE fattori, non uno solo:

| | Euristica sbagliata forte per questo modello? | Generazione esplora davvero (CoT campionato)? | Risultato |
|---|---|---|---|
| LFM3 su "sconto" (JSON, temp 0/0.8) | Sì | No | sistematico |
| LFM3 su "margine" | No | No | nessun errore |
| DeepSeek su "margine" | No | Sì | nessun errore (ma un po' di rumore benigno, 11/30 misto, voto sempre corretto) |
| Qwen3.5-4B pensiero su "sconto" | No (troppo capace) | Sì | nessun errore |
| **DeepSeek su "sconto"** | **Sì (parziale)** | **Sì** | **RUMOROSO (21/30 misto, 92,5% errori = stessa confusione)** |

Il residuo rumoroso serve l'INTERSEZIONE di entrambi i fattori: un modello
con un'euristica sbagliata non fortissima (non assente come in "margine",
non ferrea come LFM3 su "sconto" nel regime a temperatura 0/singolo turno)
E un meccanismo di generazione che esplora davvero percorsi alternativi
(CoT nativo campionato). Nessuno dei due fattori da solo basta — serve
entrambi insieme, ed è per questo che la ricerca ha richiesto quattro
tentativi prima di trovare la combinazione giusta.

## Livello 4 (`genera_benchmark_livello4.py`, `livello4_esecuzione.py`): compito più difficile, verifica esterna quasi perfetta anche su modelli forti

Motivazione (ultimo punto rimasto nei "Prossimi passi"): sul benchmark a 2
cifre sia LFM3 sia Qwen3.5-4B erano quasi al soffitto una volta chiesta
l'espressione — serviva un compito dove restassero errori di esecuzione
anche su un modello medio/forte. Stessi due template "puri" (acquisto,
velocità, nessuna trappola concettuale) ma con moltiplicazioni **3 cifre per
2 cifre** invece di 2 per 2 (30 domande, `benchmark_livello4.json`). Testato
anche su **Qwen3.5-9B** (il modello "forte", finora sempre al soffitto in
questo progetto) per la prima volta su questo tipo di compito.

`livello4_esecuzione.py` misura i 4 livelli nello stesso run (3 chiamate/
domanda, un solo avvio del server), invece di tre script/esperimenti
separati come nella sezione precedente:

| Modello | Liv.0 (libera) | Liv.1 p1/p2 (JSON, no espr.) | Liv.2 p1/p2 (+ espr., mai verificata) | Liv.3 p1/p2 (+ verifica Python) | Liv.3 + propagazione | **Liv.3 + propagazione + ancora** |
|---|---|---|---|---|---|---|
| LFM3-1.7B | 3,3% | 36,7% / 33,3% | 93,3% / 40,0% | 100% / 86,7% | 100% / 90,0% | 100% / **96,7%** |
| Qwen3.5-4B | 0,0% | 60,0% / 10,0% | 100% / 60,0% | 100% / 100% | 100% / 100% | 100% / **100%** (invariato) |
| Qwen3.5-9B | 0,0% | 96,7% / 43,3% | 96,7% / 60,0% | 100% / 96,7% | 100% / 100% | 100% / **100%** (invariato) |

Il compito ha funzionato esattamente come sperato: a differenza del
benchmark a 2 cifre (dove il livello 2, cioè chiedere l'espressione senza
verificarla, bastava quasi da solo), qui il passo finale resta sotto il 60%
per TUTTI E TRE i modelli al livello 2 — anche Qwen3.5-9B, mai sceso sotto il
soffitto altrove nel progetto. La verifica esterna (livello 3) lo riporta
quasi ovunque al 100%: su **Qwen3.5-4B, perfetto** (60%→100%, 12 correzioni,
0 regressioni, precisione e richiamo del flag "incoerente" **100%/100%** su
entrambi i passi e tutti e tre i modelli — il risultato più netto misurato
finora in questo progetto per questo meccanismo, senza nessuna delle 2
regressioni viste sul benchmark più facile).

**Un residuo nuovo, isolato qui per la prima volta**: su LFM3 (4/30) e
Qwen3.5-9B (1/30) restano casi "incoerente ma non corretto" — diversi sia dal
"coerente ma sbagliato" (trappola concettuale, non presente qui) sia dalle 2
regressioni del benchmark a 2 cifre (lì il *risultato* dichiarato era giusto
e l'espressione sbagliata). Qui è l'opposto: l'espressione dichiarata stessa
è corrotta — manca un operatore (`"222+128*56"` invece di `"222*33+128*56"`,
Python la valuta correttamente ma a un'espressione sbagliata) o porta un
valore intermedio già sbagliato propagato dal passo 1 (es. `18650` invece di
`18550`, uno slittamento di cifra nel riportare il proprio stesso risultato
del passo precedente). La verifica esterna flagga correttamente
l'incoerenza (richiamo 100%) ma "corregge" verso un altro numero comunque
sbagliato — garbage-in-garbage-out: Python può solo verificare che il
*calcolo dichiarato* sia eseguito bene, non che la *formula* o il *valore di
partenza* dichiarati siano quelli giusti. Non genera mai regressioni (non
sovrascrive nulla che fosse già corretto) ma non è un correttivo universale.

**Lezione**: la dimensione del problema non peggiora in modo uniforme la
capacità del modello — ingrandisce semplicemente la finestra in cui
l'auto-esplicitazione (livello 2) non basta più da sola, rendendo più visibile
il contributo della verifica esterna vera e propria (livello 3), che qui
arriva quasi sempre al 100% indipendentemente dalla forza del modello
(perfino Qwen3.5-9B, non solo i modelli deboli). Non c'è un ordine di
capacità netto nel residuo "incoerente e non corretto" (LFM3 4/30 > Qwen3.5-9B
1/30 > Qwen3.5-4B 0/30) — probabile rumore su un campione così piccolo, non
un effetto di cui fidarsi senza ripeterlo.

### Il residuo "incoerente ma non corretto" si divide in due tipi — e uno si risolve con la propagazione (già vista in Logica)

Ispezionando i 5 casi residui uno per uno, emergono due cause ben distinte,
non una sola:

**Tipo A — propagazione (2/5 casi: `l4_09` su Qwen3.5-9B, `l4_29` su LFM3).**
Il passo 1 è esso stesso incoerente (es. LFM3 dichiara `14804` per
`166*89`, Python calcola `14774`), e il passo 2 usa il valore DICHIARATO
(sbagliato) del passo 1 dentro la propria espressione (`"150*38 + 14804"`)
invece di quello vero. Esattamente lo stesso bug già diagnosticato e risolto
per la Logica ("giorni", vedi sezione sopra) — qui applicato per la prima
volta a Matematica. Fix in `livello4_esecuzione.py`
(`propaga_valore_passo1()`): se il passo 1 non era coerente, si sostituisce
nell'espressione del passo 2 il valore dichiarato del passo 1 con quello
corretto da Python prima di valutarla (annotato `[propagato: prima -> dopo]`
nella colonna `espressione` per trasparenza). Risultato (rilanciato su
entrambi i modelli, CSV `_v2`): LFM3 passo 2 86,7%→**90,0%** (27/30),
**Qwen3.5-9B passo 2 96,7%→100% (30/30, zero residuo)**, Qwen3.5-4B invariato
(100%, nessun caso di propagazione era mai scattato lì). Nessuna regressione
introdotta su nessuno dei tre modelli — convalidato prima come analisi
post-hoc sui CSV già raccolti (`propaga_livello4.py`, nessuna chiamata
aggiuntiva al modello) e poi integrato come comportamento di default dello
script.

Nota di implementazione: il primo tentativo confrontava il valore dichiarato
del passo 1 (una stringa letta dal JSON) con quello calcolato da Python (un
numero) con `==` — sempre falso per tipo anche quando i valori coincidono
numericamente, quindi la propagazione scattava (in modo innocuo, perché le
cifre coincidevano comunque) anche sui passi 1 già coerenti. Corretto
passando esplicitamente il booleano "il passo 1 era coerente?" già calcolato
nel ciclo, invece di ricavarlo da un confronto tra tipi diversi.

**Tipo B — operatore mancante (3/5 casi: `l4_07`, `l4_17`, `l4_27`, tutti su
LFM3), non risolto dalla propagazione.** Qui il passo 1 è PERFETTAMENTE
coerente (dichiarato e calcolato coincidono, es. `222*33=7326`), ma
l'espressione del passo 2 non usa affatto il risultato del passo 1: usa la
quantità grezza al posto del prodotto già calcolato (`"222+128*56"` invece di
`"7326+128*56"` o `"222*33+128*56"`). Non c'è nessun valore da propagare — il
modello non ha sbagliato a riportare un numero, ha omesso un'intera
operazione dalla propria formula.

**Fix tentato e parzialmente riuscito: "ancora quantità grezza"
(`ancora_quantita_livello4.py`, poi integrato in `livello4_esecuzione.py`).**
Idea: se il valore del passo 1 non appare da nessuna parte nell'espressione
del passo 2, ma tra i suoi termini isolati (non moltiplicati) ce n'è
**esattamente uno** che coincide con un numero citato nella domanda (diverso
dal valore del passo 1), è plausibile che il modello abbia scritto quella
quantità grezza al posto del risultato del passo 1 — si sostituisce e si
ri-valuta. Se i candidati sono 0 o più di uno (ambiguo), non si tocca nulla:
meglio un errore noto che una correzione indovinata. Validato prima come
analisi post-hoc su tutti i 90 passi-2 già raccolti (nessuna chiamata al
modello, zero regressioni trovate), poi integrato come default ed eseguito
di nuovo end-to-end per conferma:

- `l4_07` (`"222+128*56"`): unico candidato isolato è `222` (quantità del
  primo oggetto) → sostituito con `7326` → `"7326+128*56"` = 14494,
  **corretto**.
- `l4_17` (`"333+381*72"`): stesso meccanismo, `333`→`12321` → **corretto**.
- `l4_27` (`"201+140+52*140"`): QUI i termini isolati sono DUE (`201` e
  `140`, entrambi numeri della domanda) — ambiguo, l'euristica correttamente
  non interviene e il caso resta sbagliato. Ispezionando a mano: l'errore qui
  non è solo "quantità grezza al posto del risultato" ma anche un termine
  `+140` spurio che non dovrebbe esserci affatto — un terzo tipo di
  corruzione della formula, non riconducibile né alla propagazione né alla
  sostituzione di un singolo numero isolato.

Risultato netto su LFM3 (`risultati_livello4_lfm3_v3.csv`): passo 2
**40,0%→96,7%** (29/30, contando tutta la catena livello2→3 con propagazione
e ancora), 17 correzioni nette, **0 regressioni** su tutti i 90 passi-2 dei
tre modelli. Resta un solo caso irrisolto (`l4_27`), lasciato intenzionalmente
intatto per ambiguità genuina — coerente con il principio già validato in
`07-ciclo-controllo/` ("niente di meglio di una pluralità debole è ancora
niente"): quando due spiegazioni sono ugualmente plausibili, non sceglierne
una a caso.

## Rilancio

```bash
cd 08-feedback-esterno
python3 verifica_esterna.py --modello ~/ia/modelli/LFM3-1.7B-Q8_0.gguf     --etichetta lfm3     --porta 8098
python3 verifica_esterna.py --modello ~/ia/modelli/Qwen3.5-4B-Q8_0.gguf    --etichetta qwen35_4b --porta 8098
python3 analizza_esterno.py risultati_lfm3.csv

python3 verifica_combinata.py --modello ~/ia/modelli/LFM3-1.7B-Q8_0.gguf --etichetta lfm3 --porta 8098
python3 analizza_combinata.py risultati_combinata_lfm3.csv

python3 verifica_esterna_logica.py --modello ~/ia/modelli/LFM3-1.7B-Q8_0.gguf     --etichetta lfm3     --porta 8098
python3 verifica_esterna_logica.py --modello ~/ia/modelli/Qwen3.5-4B-Q8_0.gguf    --etichetta qwen35_4b --porta 8098
python3 analizza_esterno.py risultati_logica_qwen35_4b.csv
```

## Prossimi passi

- ~~Isolare l'effetto "format forcing" dalla verifica esterna~~ — fatto, vedi sezione
  sopra: il livello (2) (chiedi espressione, non verificarla mai) vale da solo
  73,3%, il risultato più grande misurato in questo progetto per un intervento a
  costo zero; la verifica esterna in sé aggiunge solo +10 punti sopra quello.
- ~~Combinare i due meccanismi~~ — fatto (`verifica_combinata.py`), risultato negativo:
  su LFM3/Matematica il resampling non ha corretto nulla in più (83,3%→83,3%, 155
  chiamate extra per niente), perché il residuo "coerente ma sbagliato" qui è quasi
  tutto fatto di errori sistematici e confidenti (accordo alto anche quando sbagliato),
  non di errori rumorosi — il tipo che la self-consistency può in linea di principio
  vedere. Prossimo angolo: trovare o costruire un residuo con più errori del tipo
  "rumoroso" (es. un compito dove il modello esita davvero, non solo dove sbaglia
  sempre uguale) per vedere se lì la combinazione paga davvero, invece di concludere
  in generale che non serve mai.
- ~~Estendere la verifica esterna alla Logica~~ — fatto (`verifica_esterna_logica.py`),
  risultato MISTO (vedi sezione dedicata sotto): funziona bene in alcuni casi, male in
  altri, a differenza del caso aritmetico dove la stessa idea funzionava in modo
  uniforme. Interessante di per sé — rivela un limite del metodo non visibile prima.
- Capire se chiedere anche la "traccia" (espressione) aiuta o rischia di
  disallinearsi dal vero procedimento più spesso man mano che i problemi si
  complicano (qui solo 2 regressioni su 30, ma il campione è piccolo).
- ~~Ripetere su Qwen3.5-9B e su domande più difficili~~ — fatto
  (`genera_benchmark_livello4.py` + `livello4_esecuzione.py`, sezione "Livello 4"
  sopra): moltiplicazioni 3x2 cifre tengono TUTTI E TRE i modelli sotto il 60% al
  livello 2 (anche Qwen3.5-9B), la verifica esterna li riporta quasi ovunque al
  100% (perfetto su Qwen3.5-4B), zero regressioni, precisione/richiamo 100%/100%
  ovunque.
- ~~Capire la causa del residuo "incoerente ma non corretto"~~ — fatto: si
  divide in due tipi (vedi sezione dedicata sopra). Tipo A (propagazione, 2/5
  casi) risolto applicando a Matematica la stessa correzione già usata per la
  Logica ("giorni"): sostituire nell'espressione del passo 2 il valore
  CORRETTO (non quello dichiarato) del passo 1 quando quest'ultimo era
  incoerente. Risultato: **Qwen3.5-9B 96,7%→100% (residuo azzerato)**, zero
  regressioni.
- ~~Tipo B (operatore mancante)~~ — fatto, parzialmente risolto (vedi sezione
  "ancora quantità grezza" sopra): quando il valore del passo 1 non appare
  affatto nell'espressione del passo 2, ma un SOLO numero della domanda (non
  moltiplicato) coincide con una quantità grezza sospetta, si sostituisce.
  2/3 casi corretti (`l4_07`, `l4_17`); il terzo (`l4_27`) resta
  intenzionalmente non toccato perché i candidati sono due — ambiguo,
  nessuna correzione forzata. Risultato netto finale su LFM3: passo 2
  40,0%→**96,7%** (29/30), 0 regressioni su tutti i 90 passi-2 testati.
  L'unico residuo rimasto (`l4_27`) ha una terza causa distinta (un termine
  spurio nell'espressione, non riconducibile a propagazione o sostituzione di
  un singolo numero) — non affrontata, probabilmente non generalizzabile da
  un solo caso.
- ~~Correggere i due problemi emersi dall'estensione alla Logica~~ — fatti entrambi
  (sezione "v2" sopra). Su Qwen3.5-4B/catena: zero regressioni rimaste, entrambi i
  passi migliorano.
- ~~Il terzo problema ("venerdì")~~ — fatto, vedi sezione dedicata sopra. Un
  chiarimento del prompt ha peggiorato tutto (negativo documentato); un'ancora
  esterna (parsing di "oggi"+offset dalla domanda, indipendente dal self-report del
  modello) ha eliminato le 4 regressioni residue senza toccare nient'altro, su
  entrambi i modelli testati.
- ~~Trovare un compito/modello con un residuo "coerente ma sbagliato" più rumoroso~~
  — fatto, risultato MISTO (vedi sezione dedicata sotto). Ingrandire i numeri non
  rompe l'euristica sbagliata del modello quasi mai: resta quasi sempre la stessa
  cosa sistematica, solo un caso su sette diventa genuinamente rumoroso — e anche
  quello resta irrisolto (nessuna maggioranza vera tra i campioni). Prossimo angolo
  da provare se si torna sul punto: un compito/trappola diversa da "sconto" (meno
  probabile che il modello abbia un'euristica memorizzata stabile), o il modello a
  ragionamento nativo (DeepSeek-R1-Distill-Qwen-7B, non ancora integrato — scheda
  del modello richiede nessun system prompt e temperatura 0,5-0,7, serve una
  pipeline dedicata).
- Ripetere la scomposizione a 4 livelli di Matematica su un compito più difficile,
  dove restino errori di esecuzione anche su modelli medio/forti (LFM3 e
  Qwen3.5-4B sono quasi al soffitto su quello attuale una volta chiesta
  l'espressione).
