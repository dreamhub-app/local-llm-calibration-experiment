# Opzione 3 — addestramento (sospesa)

Sospesa per limiti hardware: serve uno stack di *addestramento*, non solo di inferenza. `llama.cpp` (quello che usiamo in `00-data-collection/`) fa solo inferenza. Per il fine-tuning servirebbe PyTorch, idealmente con supporto ROCm per la GPU AMD di questa macchina (non verificato/installato), oppure l'addestramento su CPU — molto più lento.

## Perché servirebbe, in teoria
La confidenza che un modello dichiara a parole non è mai stata l'obiettivo diretto di nessuna fase di addestramento standard (né il pre-training, né l'RLHF che segue) — anzi è documentato che l'RLHF tende a peggiorare la calibrazione rispetto al modello pre-RLHF, perché viene premiato il "suonare sicuro e utile", non l'onestà sull'incertezza. Per correggerlo alla radice servirebbe:
- fine-tuning (anche leggero, LoRA) su dati tipo quelli raccolti in `00-data-collection/` (domanda, risposta, una confidenza-bersaglio calcolata dalla vera frequenza di correttezza), oppure
- un reward specifico in stile RLHF/DPO che penalizza direttamente il Brier score della confidenza dichiarata.

## Da verificare se/quando si riprende
- Se esiste già un supporto ROCm funzionante per PyTorch su questa scheda (al momento non controllato).
- Dimensione minima di dataset realistica per un LoRA di questo tipo (il benchmark attuale di 60 domande per modello è troppo piccolo).
- Come tornare da un modello fine-tuned a un `.gguf` utilizzabile da `llama-server` (la pipeline di conversione esiste in llama.cpp, ma va verificata per il modello scelto).
