# Motore di inferenza su misura: Qwen4-35B-A3B su questo portatile

Data: 8 dicembre 2026.

Il documento riunisce le misure fatte su questo PC, la struttura reale del modello (letta dai file ufficiali) e il codice di ds4 (commit `807d81a`).

**In breve**
- Un motore ibrido scritto apposta è fattibile:
  - le parti fisse del modello stanno nella GPU in 8 bit;
  - gli esperti stanno in RAM e li calcola la CPU;
  - la tabella n-gram resta sull'SSD;
  - un token intero è un solo CUDA Graph;
  - GPU e CPU si passano i dati con uno spin su memoria condivisa.
- Stima di generazione: **circa 30-40 token/s**, più con MTP. Lettura del prompt: **da 600 a 2.000+ token/s**, secondo la lunghezza.
- ds4 così com'è su questa macchina non parte, o va a circa 2 token/s. Molto del suo codice per Qwen4 si può però riusare (licenza MIT).

---

## 1. Hardware: cosa c'è e quanto va davvero

### 1.1 Dati rilevati

| Componente | Dettaglio |
|---|---|
| CPU | Intel Core Ultra 9 185H (Meteor Lake-H): 6 core P (12 thread), 8 core E e 2 core LP-E, in tutto 22 thread |
| Istruzioni CPU | AVX2, FMA, F16C, **AVX-VNNI** (prodotti int8 a 256 bit), BMI2, GFNI, VAES, SHA. **Niente AVX-512 e niente AMX** |
| Cache | L2 da 2 MB per core P o per gruppo di core E (22 MB in totale); L3 da 24 MB condivisa (i core LP-E stanno sul tile SoC, fuori da questa L3) |
| RAM | 32 GB LPDDR5x Micron a 7.467 MT/s, bus da 128 bit: picco teorico 119,5 GB/s. Saldata, non espandibile |
| GPU dedicata | RTX 4060 Laptop, architettura Ada (sm_89): 24 SM, L2 da 32 MB, 8 GB GDDR6 a 128 bit, picco 256 GB/s. Limite di potenza attuale 44 W (va da 5 a 65 W) |
| Collegamento GPU | PCIe 4.0 **x8** (la scheda madre arriverebbe a Gen5) |
| GPU integrata | Intel Arc (Meteor Lake, 8 core Xe), usa la stessa RAM di sistema |
| SSD | Samsung MZAL81T0HDLB, NVMe da 1 TB, 307 GB liberi |
| Software | CUDA 13.5 su Windows con MSVC (Build Tools 2026); in WSL2 Ubuntu 24.04 ci sono CUDA 13.0 e gcc 13 |
| Driver GPU | 621.47, in modalità WDDM. Le stream memory operations e l'accesso della GPU alla memoria paginabile **non sono disponibili** |
| Memoria libera | Su Windows **6,94 GiB di VRAM** (il resto lo usa il desktop). WSL2 di default vede **solo 16 GB** di RAM |

### 1.2 Misure

I sorgenti dei test sono in [benchmark/](benchmark/).

| Misura | Windows nativo | WSL2 | Cosa vuol dire |
|---|---:|---:|---|
| Lettura dalla VRAM | 218 GB/s | 219 GB/s | 85% del picco: è il limite reale per le parti fisse del modello |
| Lettura dalla L2 della GPU (16 MB) | 528 GB/s | 565 GB/s | Un vettore che entra in L2 si rilegge quasi gratis |
| Copia RAM→GPU (memoria bloccata) | 12,2 GB/s | 12,0 GB/s | Il PCIe x8 limita molto: copiare gli esperti per ogni token non conviene |
| GPU che legge direttamente la RAM | 10,3 GB/s | 10,6 GB/s | Il piano B di ds4: troppo lento |
| Un passaggio GPU→CPU→GPU con le chiamate del driver | 91 µs | 118 µs | ×40 strati = 3,6-4,7 ms per token |
| **Lo stesso passaggio con spin su memoria condivisa** (8 KB per verso) | **17 µs** | **24 µs** | ×40 strati = **0,7-1 ms per token**: il design ibrido regge |
| Lancio di un kernel CUDA, uno dopo l'altro | 13,9 µs | 11,9 µs | Con circa 800 kernel per token sarebbero 11 ms persi |
| **Lancio di un kernel dentro un CUDA Graph** | **1,2 µs** | **1,2 µs** | I CUDA Graph sono obbligatori |
| Lettura dalla RAM, 1 thread | – | 18,6 GB/s | |
| Lettura dalla RAM, 16 thread | – | **82 GB/s** | 69% del picco (normale per Meteor Lake); con 22 thread non migliora |
| Esperti Q4 sulla CPU (8 esperti × 40 strati, 503 MB) | – | **10 ms** (16 thread, 50 GB/s) | Il primo tentativo ingenuo impiegava 19-66 ms: la disposizione del lavoro conta moltissimo |
| SSD, letture casuali da 4 KB, 32-64 thread | – | 134.000-180.000 IOPS, 240-360 µs | Dentro WSL c'è il disco virtuale: su Windows nativo la latenza dovrebbe essere più bassa |

### 1.3 Cosa ne segue per il motore

1. **Due memorie separate, con due bande che si sommano.**
   - La GPU legge la VRAM a circa 218 GB/s, la CPU legge la RAM a circa 82 GB/s, e non si danno fastidio.
   - Il PCIe a circa 12 GB/s è il collo di bottiglia: per ogni token devono passarci solo vettori, non pesi.
2. **La latenza delle chiamate del driver si può evitare.**
   - Con CUDA Graph più spin su memoria condivisa, il costo fisso per token scende sotto i 2 ms.
3. **La CPU va trattata come una macchina a bassa latenza.**
   - Thread fissati sui core P ed E, che restano in spin durante la generazione.
   - Ogni thread lavora su un blocco contiguo di righe, con più accumulatori.
   - I core LP-E vanno esclusi. Più di 16 thread non serve.
4. **Windows nativo è da preferire a WSL2.**
   - WSL2 limita la RAM (16 GB di default) e passa da un disco virtuale.
   - Le prestazioni della GPU sono uguali nei due casi.
   - Su Windows serve un porting: ds4 usa pthread, mmap e pread.
5. **Potenza e calore.**
   - Il carico è misto: la CPU tira al massimo la memoria mentre la GPU lavora. Su un portatile il limite di potenza complessivo può abbassare le frequenze.
   - Va misurato sotto carico prolungato.
   - Il piano energetico attivo è "thermgov", uno personalizzato.

---

## 2. Il modello: Qwen4-35B-A3B nel dettaglio

I dati vengono da `config.json` e dalle intestazioni dei 33 file safetensors ufficiali: 1.466 tensori, 113,6 GB in BF16.

### 2.1 Struttura

- **40 strati.** Lo schema `lllF` si ripete 10 volte: 30 strati Gated DeltaNet (attenzione lineare) e 10 strati di attenzione sparsa (QSA).
- **Dimensione nascosta 2.048, con iper-connessioni** (`hc_count=4`). Il flusso residuo è in realtà largo 4 × 2.048 = 8.192. Ogni strato ha due "mixer" (prima dell'attenzione e prima del MoE):
  - una normalizzazione sugli 8.192 valori;
  - una proiezione a basso rango 8192→256→8192;
  - pesi di iniezione 4×8192.

  Da soli fanno 0,67 GB in BF16: è un costo per token che non ci si aspetta.
- **Gated DeltaNet**, per 30 strati:
  - proiezione qkv 2048→8192, poi z 2048→4096, poi a e b 2048→32;
  - convoluzione con kernel 4;
  - 16 teste QK e 32 teste V da 128;
  - uscita 4096→2048, con gate sigmoide.
  - Lo stato è fisso, 32×128×128 in fp32 = 2 MiB per strato (60 MiB in tutto), qualunque sia la lunghezza del contesto.
- **Attenzione sparsa QSA**, per 10 strati:
  - 16 teste Q e 2 teste KV, da 256;
  - RoPE parziale (25%, cioè 64 dimensioni) in versione MRoPE: lavora su 3 assi (testo, immagine, video), con theta 10⁷;
  - gate sigmoide sull'uscita.
  - Un indicizzatore leggero (4 teste da 128 e 1 chiave da 128) dà un punteggio a blocchi di 4 token e sceglie i 512 blocchi migliori (2.048 token, `indexer_budget`) più la coda non ancora completa.
  - Di conseguenza, durante la generazione **l'attenzione legge al massimo circa 2.048 posizioni** per strato, anche con 1 milione di token di contesto. Solo il punteggio dei blocchi cresce con il contesto, ed è leggero: 128 dimensioni ogni 4 token.
- **MoE in ogni strato**:
  - 256 esperti, ne vengono scelti 8 (softmax e poi top-8 rinormalizzato);
  - ogni esperto ha gate e up 2048→512 e down 512→2048, con SwiGLU;
  - c'è anche **un esperto condiviso** della stessa forma, con un suo gate sigmoide.
- **Tabella n-gram (PLE)**, nello strato 2:
  - Per ogni token si calcolano gli hash dei 2-grammi e dei 3-grammi, con 8 teste ciascuno: **16 righe** prese da una tabella da 160 milioni di righe × 128 in BF16 (41 GB, divisa in 128 pezzi per comodità).
  - Ogni riga pesa **256 byte**, quindi per token si leggono 16 righe = 4 KB utili.
  - Le 16 righe formano un vettore da 2.048 che passa per una proiezione chiave 2048→8192 e una proiezione valore 2048→2048, un gate per ognuno dei 4 flussi e una convoluzione dilatata con kernel 4.
- **MTP**: un solo strato in più (attenzione, MoE da 256 esperti, iper-connessioni) per la generazione speculativa.
- **Ingresso e uscita**: la tabella degli embedding (248.320 × 2.048, 1,02 GB) si consulta riga per riga. La proiezione finale lm_head è separata (non condivide i pesi) e pesa 1,02 GB.
- **Visione**: un ViT da 27 blocchi (0,89 GB). Facoltativo.

### 2.2 Quanto pesa ogni parte e cosa si legge per ogni token

| Parte | BF16 | In Q4_K / Q8 | Letto per ogni token |
|---|---:|---:|---:|
| Esperti (40 strati × 256) | 64,4 GB | Q4_K: **circa 18,1 GB** | 8 esperti × 40 strati × 1,77 MB = **0,57 GB** |
| Tabella n-gram | 41,0 GB | (resta BF16 sull'SSD) | 16 × 256 B = 4 KB, cioè 16 letture casuali |
| Parti fisse lette a ogni token (attenzione, DeltaNet, iper-connessioni, esperto condiviso, router, PLE, lm_head) | **4,62 GB** | Q8_0: **circa 2,45 GB** | tutto |
| Tabella degli embedding | 1,02 GB | – | 4 KB (una riga) |
| MTP | 1,7 GB | Q4: circa 0,5 GB | circa 0,1 GB per ogni bozza |
| Cache KV (10 strati) | – | BF16: circa 23 KB per token di contesto | al massimo circa 2.048 posizioni per strato |

**Dove finisce ogni parte sul tuo PC**

| Parte | Dove | Occupazione |
|---|---|---|
| Parti fisse | VRAM, in Q8 | 2,45 GB (circa 1,6 GB in Q5/Q6) |
| Cache KV | VRAM | 1,5 GB con 64.000 token di contesto, 2,9 GB con 128.000 |
| Stati DeltaNet e memoria di lavoro | VRAM | circa 0,5 GB |
| Spazio rimasto | VRAM | **circa 2-2,5 GB**, da usare come cache degli esperti più usati (circa 1.200-1.400 esperti su 10.240) |
| Esperti | RAM | circa 17-18 GB |
| Windows e applicazioni | RAM | circa 7 GB |
| Margine | RAM | circa 6 GB, che fanno da cache per le righe n-gram lette più spesso |
| Tabella n-gram | SSD | 41 GB (nel file di ds4 sono 38,15 GiB) |

---

## 3. ds4: cosa c'è e cosa manca

### 3.1 Supporto per Qwen4

- Aggiunto il 5 dicembre (`279e37a`) e ottimizzato in circa 40 commit tra il 6 e l'8 dicembre.
- **Backend**: Metal (Mac), CUDA (pensato per DGX Spark) e ROCm (Strix Halo).
- **Formato dei pesi**: `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf`, 60,9 GB.
  - Solo gli esperti sono in Q4_K, calibrati con imatrix su 217.000 token.
  - Tutto il resto è BF16, identico all'originale byte per byte.
  - La tabella n-gram sta in fondo al file, allineata a 16 KiB.
- **Qualità dichiarata**: KL medio 0,079 nat rispetto a BF16; stesso token più probabile di BF16 in 42 casi su 45.

### 3.2 Pezzi riutilizzabili (licenza MIT)

| File o funzione | Cosa fa | Come usarlo |
|---|---|---|
| `ds4_qwen4_cuda.cuh` (130 KB) | Kernel CUDA: `hc_norm`, `hc_mix`, `hc_combine`, `hc_lo`, `gdn_prep`, `gdn_scan`, `gdn_out`, `attn_prep`, `idx_score`, `idx_expand`, `attention`, `attn_merge`, `router`, `moe_mv`, `moe_reduce`, `matvec_q8`, `matvec_bf16`, `matrix_tc` (tensor core), `ngram_gate`, `ngram_conv`, `mtp_stage`, `mtp_combine`, `argmax`, oltre alla visione | Base per le parti in GPU. Già scritti per sm_89 (Ada) |
| `qwen4_ref_*` in `ds4.c` | **Implementazione di riferimento in C** di tutto il modello (iper-connessioni, DeltaNet, selezione QSA, MoE, PLE, MTP) | Fa da "verità" per i test e documenta la matematica esatta |
| `qwen4_ple_step` e `qwen4_ngram_read` | Hash degli n-gram; letture ordinate e senza duplicati, con al massimo 16 lettori, più un thread che prepara il blocco successivo | Da portare su Windows con IoRing |
| `qwen4_graph_forward_tokens_impl` | Ordine delle operazioni per ogni strato; cattura di CUDA Graph per gli strati ricorrenti (`capture_recurrent`) | Schema del grafo di generazione |
| `gguf-tools/qwen4_35b_bf16.py`, `qwen4_35b_quantize.py`, `imatrix/render_qwen4_35b.py` | Conversione dal modello ufficiale, calibrazione e quantizzazione degli esperti | Creazione dei pesi, anche per le versioni uncensored |
| Generazione speculativa MTP | Bozze su un vocabolario ridotto (le prime 98.304 voci, si risparmiano 600 MB per bozza); verifica esatta anche con campionamento a temperatura | Si riusa così com'è |
| Test (`tests/`, `QA_BEFORE_RELEASES.md`) | Confronto dei logit con llama.cpp e con BF16 | Per controllare la correttezza |

### 3.3 Cosa manca in ds4 per questo hardware

1. **Modello diviso tra CPU e GPU.** Il codice CUDA mette in GPU strati interi e "rifiuta configurazioni che richiedono la CPU". Se la copia nella VRAM non riesce, ripiega sulla lettura diretta della RAM a 10 GB/s, cioè circa 2 token/s.
2. **Lettura da SSD degli esperti per Qwen4.** Esiste solo su Metal (`qwen4_ssd` è attivo solo con `DS4_BACKEND_METAL`).
3. **Windows.** Il codice non contiene `_WIN32` da nessuna parte: usa POSIX, mmap, pthread e pread.
4. **Calcolo degli esperti sulla CPU e cache degli esperti più usati in VRAM per CUDA.** Le liste di esperti più usati esistono solo per DeepSeek e GLM.
5. **Sovrapposizione delle letture n-gram con i primi strati.** C'è solo su Apple (`ple_overlap`).

---

## 4. Progetto del motore su misura

### 4.1 Dove sta ogni parte

```
                VRAM (6,9 GiB liberi)                           RAM (32 GB)                 SSD
  parti fisse Q8_0 (2,45 GB) ─┐                     esperti Q4_K (~18 GB),           tabella n-gram BF16
  cache KV BF16/FP8           │  ── 8 KB + 8 id ──▶ in un formato adatto a VNNI     (41 GB, letture da 256 B,
  stati DeltaNet (60 MB)      │  ◀── 8 KB ────────  16 thread fissi sui core P+E    16 per token, IoRing)
  esperti più usati (2 GB)  ──┘  (spin su memoria     cache delle righe n-gram (~4 GB)
  strato MTP e i suoi esperti     condivisa, ~17 µs)
```

### 4.2 Un token in generazione

1. **Prima ancora di iniziare il token**, appena scelto quello precedente, la CPU:
   - calcola i 16 hash n-gram;
   - invia le 16 letture (Windows IoRing, con la cache in RAM controllata prima).

   Le letture finiscono mentre la GPU fa gli strati 0 e 1. La PLE serve solo allo strato 2.
2. **Un solo `cudaGraphLaunch` per token.** Per ognuno dei 40 strati:
   - **GPU**:
     - mixer delle iper-connessioni (attenzione);
     - DeltaNet oppure QSA (indicizzatore, scelta dei blocchi, attenzione);
     - unione dei flussi;
     - mixer delle iper-connessioni (MoE);
     - router con top-8.
   - **GPU → CPU**: il vettore da 2.048 (8 KB), gli 8 id e gli 8 pesi vanno in memoria condivisa, e si alza un flag.
   - **In parallelo**:
     - la **CPU** calcola gli esperti che non sono nella cache in VRAM: l'attivazione viene quantizzata in Q8 e moltiplicata per i pesi Q4_K con VNNI;
     - la **GPU** calcola l'esperto condiviso e quelli presenti nella cache.
   - **Un kernel di attesa** gira in spin sul flag della CPU (17-24 µs misurati), poi la GPU somma i risultati e riunisce i flussi.
3. **Fine del token**: mixer di uscita, lm_head, campionamento sulla GPU (top-k, top-p, penalità di presenza). Torna indietro un solo id da 4 byte, non 1 MB di logit come in ds4.
4. **MTP** (facoltativo): la bozza si fa tutta in GPU. La verifica di 2-3 token rilegge le parti fisse una volta sola, mentre la CPU calcola l'unione dei loro esperti.

### 4.3 Stima dei tempi per un token

| Voce | Calcolo | ms |
|---|---|---:|
| Parti fisse in GPU (Q8, 2,45 GB a circa 180 GB/s utili) | lettura della VRAM | 12-14 |
| Esperti in CPU (0,57 GB a 50-80 GB/s), meno la quota in cache VRAM | lettura della RAM | 7-11 |
| 40 passaggi GPU↔CPU | 17-24 µs × 40 | 0,7-1 |
| Lanci dei kernel (Graph, circa 800 nodi) | 1,2 µs × 800 | circa 1 (in gran parte nascosto) |
| Righe n-gram | sovrapposte agli strati 0-1 | circa 0 |
| Campionamento e lettura del token | | 0,2 |
| **Totale** | le parti GPU e CPU di ogni strato vengono una dopo l'altra | **circa 22-30 ms, cioè circa 33-45 token/s** |

In più:
- Con un margine per calore e potenza su un portatile: **circa 30-40 token/s sostenuti**.
- Con le parti fisse in Q6_K/Q5_K: -3 o -5 ms, al prezzo di un po' di qualità.
- Con MTP: un ulteriore +20-40%, ma soprattutto sul codice.
- Per confronto, ma è una stima e non una misura: llama.cpp con `--n-cpu-moe` probabilmente fa 20-28 token/s, perché sincronizza tramite il driver a ogni strato e calcola gli esperti sulla CPU in modo generico.

### 4.4 Lettura del prompt

| Lunghezza del prompt | Strategia | Stima |
|---|---|---|
| Fino a circa 256 token | Come la generazione, ma a lotti: esperti sulla CPU con matrici int8 (circa 2-4 TOPS di picco con VNNI sui core P+E) | 400-800 token/s |
| Da 1.000 token in su | **Gli esperti di ogni strato vengono copiati in VRAM** (circa 0,45 GB per strato, 37 ms a 12 GB/s, con due buffer alternati da 0,9 GB) mentre la GPU calcola con i tensor core. I blocchi da 2.000-4.000 token assorbono il costo della copia | 1.500-2.500 token/s |
| Righe n-gram | 16 per token, ordinate e senza duplicati, lette in anticipo per il blocco successivo. Per 8.000 token sono circa 130.000 letture, cioè 1 s a freddo (meno con la cache) | sovrapposte |

### 4.5 Scelte su formato e kernel

- **File del motore**, generato una volta sola a partire dal GGUF di ds4:
  - parti fisse riquantizzate in Q8_0, a blocchi adatti a una lettura efficiente in GPU;
  - esperti in Q4_K ridisposti per la CPU: gate e up alternati riga per riga, blocchi da 4 righe, allineati a 64 B;
  - tabella n-gram in un file a parte, allineata a 4 KiB, letta senza passare dalla cache di sistema e tenuta in una cache gestita dal motore.
- **Kernel CPU**:
  - Q4_K × Q8_K con `vpdpbusd` a 256 bit e 4-8 righe alla volta;
  - lavoro diviso in base alla velocità dei core (un core P vale circa 1,7 core E);
  - prelettura software dell'esperto successivo.
  - Obiettivo: ≥65 GB/s utili, contro i 50 del prototipo.
- **Thread su Windows**:
  - `SetThreadSelectedCpuSets` per fissare i thread su 6 core P e 8 core E (i LP-E esclusi);
  - `PROCESS_POWER_THROTTLING` disattivato, così Windows non sposta i thread sui core lenti;
  - spin durante la generazione, attesa passiva quando il motore è inattivo.
- **Pagine grandi** per i 18 GB degli esperti (`MEM_LARGE_PAGES`): servono meno voci di traduzione degli indirizzi. Richiede il privilegio "Blocca pagine in memoria", da concedere a mano dalle impostazioni di sicurezza.
- **Cache degli esperti in VRAM**:
  - lista statica degli esperti più usati, ricavata dalle statistiche del router durante la calibrazione;
  - aggiornamento tra un messaggio e l'altro.
  - Quanto renda dipende da quanto è sbilanciato l'uso degli esperti: **va misurato**.
- **Cache KV**:
  - BF16, oppure FP8 E4M3 per contesti lunghi (Ada ha FP8 in hardware);
  - salvataggio su SSD delle sessioni, come fa `ds4_kvstore`.

### 4.6 Alternative valutate e scartate

| Idea | Perché no |
|---|---|
| Esperti letti dalla GPU direttamente in RAM | 10 GB/s contro 82 della CPU |
| Copiare in GPU gli esperti di ogni token | 0,57 GB / 12 GB/s = 47 ms per token |
| Esperti sulla GPU integrata Arc | Stessa banda della CPU, un terzo dispositivo da sincronizzare e niente XMX. Forse come esperimento più avanti |
| NPU | Il lavoro è limitato dalla banda di memoria e gli accessi sono sparsi: non serve |
| Tabella n-gram in RAM | 41 GB in BF16, circa 20 in FP8: non entra insieme agli esperti |

---

## 5. Piano di lavoro

| Fase | Contenuto | Come si verifica |
|---|---|---|
| M0 | Misura di riferimento: llama.cpp con un GGUF da circa 30 GB e `--n-cpu-moe` | token/s di generazione e di lettura del prompt |
| M1 | Lettore e convertitore dei pesi dal GGUF di ds4; porting su Windows dell'implementazione di riferimento `qwen4_ref_*` | logit uguali a quelli di ds4 |
| M2 | Kernel CPU Q4_K × Q8 con VNNI, gruppo di thread fissi, pagine grandi | ≥65 GB/s; 8 esperti × 40 strati in ≤9 ms |
| M3 | Porting dei kernel CUDA di ds4 (Q8, DeltaNet, QSA, iper-connessioni, PLE, router); grafo per un token | confronto per singolo strato |
| M4 | Passaggio GPU↔CPU con spin, n-gram con IoRing, campionamento in GPU | top-1 uguale al riferimento in ≥42 casi su 45; token/s |
| M5 | Cache degli esperti in VRAM e lista dei più usati; MTP | percentuale di esperti trovati in cache; resa della speculazione |
| M6 | Lettura del prompt con esperti copiati in GPU; server compatibile OpenAI; versioni uncensored | token/s di lettura; prove con un agente |

**Tempi indicativi:** 4-8 settimane di lavoro concentrato, con l'aiuto di agenti di programmazione.

**Rischi principali:**
- calore e potenza sotto carico misto;
- comportamento dello scheduler di Windows con core di tipo diverso;
- timeout del driver WDDM se un'attesa in spin si blocca (serve un limite di sicurezza);
- ds4 cambia ogni giorno: conviene fissare una versione precisa.

## 6. Risultati della fase M0: llama.cpp come riferimento (8 dicembre 2026)

**Condizioni del test**
- llama.cpp b13075 (`c0bdc415b`), versione per Windows con CUDA 13.5.
- Modello unsloth `Qwen4-35B-A3B-UD-IQ4_XS`: due file da 20,5 e 11,5 GB, SHA256 verificati.
- Opzioni: `-ngl 99 -fa on`, 3 ripetizioni per prova.
- Il PC era usato normalmente: Chrome, Claude e WSL aperti.
- File: `%USERPROFILE%\models\qwen4\` (lo script è `run_m0.sh`, i risultati sono in `m0_results.jsonl`).

| Configurazione | Prompt 512 (token/s) | Generazione (token/s) |
|---|---:|---:|
| Esperti tutti sulla CPU, 16 thread, prima prova | 94 ± 25 | **17,5** ± 0,8 |
| Esperti tutti sulla CPU, 6 / 8 / 12 / 16 / 20 thread | 50 / 48 / 59 / 43 / 42 | 11,3 / 12,0 / **13,7** / 12,7 / 12,0 |
| 2 / 4 / 6 strati di esperti in VRAM (`-ncmoe 38/36/34`), 16 thread | 46 / 47 / 62 | 13,9 / 13,9 / 15,3 |
| **8 strati di esperti in VRAM** (`-ncmoe 32`), 12 thread | 58 ± 17 | **18,4** ± 1,4 |
| 10 strati di esperti in VRAM (`-ncmoe 30`), 12 thread | 51 | 15,9 (la VRAM non basta più) |
| Prompt da 2.048 / 8.192 token (batch 2.048) | 159 / 312 | – |
| Generazione dopo 8.192 token di contesto | – | 13,7 |

**Cosa si è scoperto**

1. **La RAM è il vero limite, più della banda di memoria.**
   - Con il PC usato normalmente, Windows lascia libera circa **18 GB** di RAM: i processi aperti ne usano circa 11-13.
   - Solo gli esperti ne occupano circa 17, e la tabella n-gram mappata in memoria compete per lo stesso spazio.
   - Durante la generazione si vedono **5.000-24.000 letture di pagine dal disco al secondo**, cioè 4 KB alla volta.
   - Per questo i risultati cambiano molto da una prova all'altra (da 11 a 18 token/s) e il prompt corto è lentissimo (40-60 token/s).
2. **Più esperti in VRAM aiutano, fino a un limite.**
   - Ogni strato spostato nella VRAM libera RAM e lavoro della CPU.
   - Oltre circa 8 strati la VRAM si esaurisce. A quel punto il driver di Windows passa probabilmente in silenzio alla memoria di sistema (la "CUDA Sysmem Fallback Policy"), e tutto rallenta.
3. **La CPU è sottoutilizzata.** Durante la generazione resta al 40-70%, e la GPU al 20-45%. Si passa molto tempo ad aspettare: page fault, sincronizzazioni e lanci di kernel.
4. **Lettura del prompt**: scala bene con i batch grandi (312 token/s a 8.000 token), ma resta lontana dalle stime per un motore con gli esperti copiati in GPU.

**Cosa cambia nel progetto del motore**
- **Spazio in RAM**: da progettare per circa **14-15 GB**, non 18. Per arrivarci:
  - esperti a circa 3,5-4 bit, con più bit solo per i più usati;
  - **esperti bloccati in memoria** (`VirtualLock` o pagine grandi), così Windows non li butta fuori;
  - **tabella n-gram letta senza cache di sistema** (`FILE_FLAG_NO_BUFFERING` o IoRing), così non ruba spazio agli esperti;
  - più esperti spostati nella VRAM.
- **VRAM**: disattivare il ripiego sulla memoria di sistema per il processo, e calcolare lo spazio a mano (circa 6,9 GiB utili).
- **Riferimento da battere**: circa **13-18 token/s** in generazione e circa **60 / 160 / 310 token/s** sui prompt da 512 / 2.048 / 8.192 token. L'obiettivo resta 30-40 token/s in generazione, ma dipende dal fatto che gli esperti restino davvero in RAM.

## 7. Risultati della fase M1: riferimento CPU su Windows (8 dicembre 2026)

**Cosa c'è**

Il codice è nella cartella [engine/](engine/), in C11 compilato con MSVC (`build.bat`).

| File | Contenuto |
|---|---|
| `src/gguf.c` | Lettore GGUF v3: mappa in memoria i file (anche divisi in più parti), legge metadati e tensori |
| `src/quant.c` | Decodifica dei formati usati dal GGUF di unsloth: F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL (regole di ggml) |
| `src/model.c` | Configurazione presa dai metadati `qwen4exp.*` (nessun valore fisso nel codice). Collega i tensori e divide quelli uniti: `hc_*_down_inject` → 256 + 4 righe, `attn_qkv_gate` → 8.192 + 4.096, `ssm_beta_alpha` → 32 + 32 |
| `src/ref.c` | Porting di `qwen4_ref_*` di ds4: iper-connessioni, Gated DeltaNet, attenzione sparsa QSA con indicizzatore, MoE, n-gram/PLE. Stessa matematica (somme in double); i prodotti matrice-vettore e le teste sono parallelizzati con OpenMP |
| `tools/q4ref.c` | Esegue una sequenza di token, stampa le probabilità più alte e salva i logit completi |
| `scripts/compare_llama.py` | Usa llama-server come oracolo (tokenizzazione e 20 probabilità più alte per ogni posizione) e confronta i risultati |

Il lavoro portato da ds4 resta sotto licenza MIT: la licenza è in `LICENSES/ds4-MIT.txt`.

**Validazione**
- Stesso file di pesi (unsloth UD-IQ4_XS), 3 testi (inglese, italiano, codice Python), 90 posizioni.
- Prima del confronto, il token più probabile è stato confermato a mano su un esempio: −2,761 contro −2,765.

| Confronto | Stesso token più probabile | Differenza media di log-prob (prime 20) | KL sulle prime 20 |
|---|---:|---:|---:|
| **q4e (CPU) contro llama.cpp (GPU)** | **89/90** | 0,22-0,32 | 0,002-0,019 |
| q4e (CPU) contro llama.cpp (solo CPU) | 87/90 | 0,27-0,44 | 0,003-0,017 |
| *llama.cpp (GPU) contro llama.cpp (CPU), rumore di fondo* | *88/90* | *0,21-0,38* | – |

- **Le differenze tra il nostro riferimento e llama.cpp sono grandi quanto quelle di llama.cpp con sé stesso** tra GPU e CPU.
- Gli scarti vengono dalle approssimazioni numeriche: llama.cpp quantizza le attivazioni in int8 e usa accumulatori fp16 sulla GPU.
- Le posizioni in cui il token più probabile cambia sono casi in bilico. Succede anche a ds4, che contro llama.cpp concorda in 42 casi su 45.
- Rispetto al piano originale, il convertitore dal GGUF di ds4 non è stato fatto: il motore legge direttamente il GGUF di unsloth già scaricato, così non servono altri 61 GB. Il formato definitivo del motore (riquantizzazione e disposizione dei pesi) si deciderà nella fase M2. In M2 è risultato che i kernel CPU possono leggere i pesi del GGUF così come sono (vedi sezione 8).

**Velocità del riferimento**
- Circa 0,6 s per token con 16 thread.
- Serve solo come oracolo di correttezza. Ogni fase successiva (CPU M2, GPU M3, il motore ibrido M4) si confronterà con lui sul logit completo, posizione per posizione.

**Cose notate**
- Nel GGUF lo strato PLE è l'**1** (`qwen4exp.ple.layers`), mentre il `config.json` di Hugging Face dice `ple_layer_ids=[2]`. Abbiamo seguito il GGUF e i risultati tornano.
- Nel GGUF di unsloth la tabella n-gram è in IQ4_NL: 72 byte per riga, contro i 256 della BF16 usata da ds4. Ha conseguenze sulla lettura dall'SSD: le letture sono più piccole, ma ogni riga richiede comunque un accesso casuale.

## 8. Risultati della fase M2: esperti sulla CPU (8 dicembre 2026)

**Risultato in breve**
- **8 esperti × 40 strati in 8,3-8,6 ms per token (63-66 GB/s)**, con 14 thread su 6 P-core e 8 E-core.
- Sotto carico prolungato (2.000 token di fila) il tempo sale a **9,6 ms (57 GB/s)**: la frequenza scende per i limiti termici e di potenza, e cala anche la banda pura (da 77 a 72 GB/s).
- L'obiettivo di 9 ms è quindi raggiunto a raffiche e mancato di poco a regime. Quello di 65 GB/s è al limite.
- Il calcolo è corretto: i kernel SIMD danno gli stessi risultati della versione scalare (scarto massimo circa 1,5·10⁻⁶).

**Cosa c'è**

| File | Contenuto |
|---|---|
| `src/cpu_kernels.c` | Prodotti scalari tra righe di pesi ggml (IQ4_XS, Q4_K, Q5_K, Q8_0) e attivazioni int8 a blocchi da 256 (`q8k`), con AVX-VNNI. Per ogni formato c'è una versione scalare di controllo. Ci sono anche la quantizzazione AVX2 e SiLU×up con exp polinomiale |
| `src/threads.c` | Gruppo di thread che aspettano in spin, ognuno fissato a un core. La topologia viene letta da Windows: i core LP-E fuori dalla L3 sono esclusi, e il risparmio energetico dei thread (power throttling) è disattivato |
| `src/cpu_moe.c` | Strato MoE instradato, organizzato come un'unica coda di lavoro senza barriere |
| `tools/q4moe.c` | Test di correttezza sui pesi veri e benchmark: 40 strati × 8 esperti scelti a caso, confrontati con una lettura pura degli stessi byte |

**Scelte tecniche**
- **I pesi si leggono così come sono nel GGUF**, senza riordinarli. Basta riordinare una volta per chiamata le attivazioni destinate a IQ4_XS, così ogni lettura a 256 bit dei pesi non richiede permutazioni.
- **IQ4_XS:**
  - la tabella dei 16 valori viene resa positiva (+128), così `vpdpbusd` può usarla direttamente;
  - lo scostamento si toglie alla fine con le somme per gruppi di 32 attivazioni, che si calcolano comunque.
- **Q4_K e Q5_K:**
  - `vpmaddubsw` seguita da `vpdpwssd`, che applica insieme la sotto-scala a 6 bit;
  - le scale si estraggono con operazioni sui bit, come fa ggml;
  - la conversione da fp16 usa F16C.
- **Prefetch software** di 8 righe avanti: a un solo thread raddoppia la velocità (da 96 a 48 ms).
- **Coda di lavoro unica, senza barriere:**
  - prima vengono i pezzi gate/up (64 righe);
  - chi chiude l'ultimo pezzo di un blocco da 256 calcola subito SiLU×up e lo quantizza;
  - poi vengono i pezzi down (64 righe) del singolo esperto, che partono appena il suo `h` è pronto;
  - alla fine il thread principale fa la somma pesata degli 8 esperti.
- **Equilibrio tra P-core ed E-core:** è automatico. Gli E-core, più lenti, prendono semplicemente meno pezzi.

**Come ci si è arrivati** (14 thread, mediana per token)

| Passo | ms/token | GB/s |
|---|---:|---:|
| Primi kernel VNNI, 3 fasi separate da barriere | 16,4 | 33 |
| + F16C, `vpdpwssd` al posto di `mullo`, attivazioni pre-riordinate | 17,6 | 31 |
| + prefetch software | 17,3 | 32 |
| + SiLU e quantizzazione vettoriali: la fase 2 scende da 2,2 a 0,3 ms | 10,1 | 54 |
| + coda unica senza barriere | **8,3-8,6** | **63-66** |
| *Lettura pura degli stessi byte, il tetto* | *7,1* | *76-77* |

I due passi intermedi accelerano il singolo thread (da 132 a 48 ms), ma a 14 thread non si vedono: il collo di bottiglia era la fase 2, scalare e seguita da una barriera. Le differenze di ±0,5 ms tra una misura e l'altra sono rumore.

**Misure di contorno**
- **Calcolo puro, dati in cache:**
  - un P-core fa 12-14 GB/s su IQ4_XS e 9-11 su Q4_K;
  - un E-core fa 4,4 GB/s quando lavorano tutti, 6-7 da solo;
  - in totale, con 14 thread, circa 105 GB/s: più della banda della RAM.
  - Il limite rimasto è quindi la sovrapposizione tra attesa della memoria e calcolo: il tempo resta 1,17-1,2 volte quello della lettura pura.
- **Altre configurazioni di core:**
  - solo i 6 P-core: 12,2 ms;
  - 10 thread: 10,0 ms;
  - aggiungere gli hyper-thread peggiora (12,9 ms);
  - aggiungere i core LP-E non cambia nulla.
- **Gruppo di esperti più grande** (64 per strato, 4,4 GB in RAM, quindi meno riuso della cache): 9,0 ms.
- **Precisione:**
  - lo strato MoE completo, confrontato con un riferimento in float che usa x e h esatti, ha un errore relativo L2 di 1,6-2,2% (coseno 0,9998);
  - l'errore viene tutto dalle attivazioni in int8, che è la stessa scelta di llama.cpp (`q8_K`);
  - la verifica sul logit completo si farà quando gli esperti CPU entreranno nel motore (M4), con lo stesso metodo di M1.
- **Pagine grandi:**
  - non sono disponibili, perché l'account non ha il privilegio "Blocco di pagine in memoria" (`SeLockMemoryPrivilege`);
  - Windows 11 Home non ha `secpol.msc`; il privilegio si può dare da amministratore con `LsaAddAccountRights`;
  - una copia privata bloccata in RAM con pagine da 4 KiB va come il file mappato (differenze entro il rumore);
  - il guadagno atteso dalle pagine da 2 MiB (meno mancati TLB) resta da misurare.

**Cosa resta da migliorare** (non blocca M3)
- Kernel più rapidi sugli E-core: sono loro a limitare la sovrapposizione tra memoria e calcolo.
- Pagine grandi, se si decide di concedere il privilegio.
- Meno potenza a parità di banda, per reggere meglio il carico lungo: per esempio meno thread, o frequenze più basse sugli E-core.

## 9. Versioni uncensored

Le modifiche "abliterated" toccano pochi tensori. SC117, per esempio, modifica 78 tensori negli strati 8-33. Le strade sono due:
- applicare la differenza dei pesi al GGUF di ds4 prima della conversione;
- rifare la quantizzazione con gli script di ds4 partendo dai pesi uncensored in BF16.

In entrambi i casi è meglio rifare la calibrazione imatrix sul modello modificato.

**Cosa è pronto nel motore (fase M6)**
- **Sovrapposizione di tensori:**
  - la variabile `Q4E_OVERRIDE=a.gguf;b.gguf` carica il modello base e sostituisce i tensori con lo stesso nome presi da uno o più GGUF piccoli (`gg_overlay` in `src/gguf.c`);
  - forma, tipo e dimensione devono coincidere, altrimenti il caricamento si ferma con un errore;
  - non serve riscrivere i 18 GB del modello: il file di sovrapposizione contiene solo i tensori modificati.
- **Strumento `py/gguf_overlay.py`:**
  - `list`: elenca i tensori di un GGUF;
  - `diff`: confronta il GGUF base con una variante completa e scrive solo i tensori diversi;
  - `pick`: estrae dei tensori scelti per nome.
- **Server:** `q4server.py --override file.gguf`.
**SC117 installata (8 dicembre 2026)**
- **Fonte:** `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`, versione UD-IQ4_XS.
- **Cosa cambia rispetto al modello di unsloth:**
  - il file 2 è identico (stesso SHA256);
  - il file 1 ha la stessa struttura e cambiano solo i dati di **78 tensori su 911**:
    - 26 `ffn_down_exps`;
    - 26 `ffn_down_shexp`;
    - 20 `ssm_out`;
    - 6 `attn_output`.
- **Download parziale:**
  - con richieste HTTP Range sono stati scaricati solo quei tensori: **4,2 GB invece di 20,5 GB**;
  - il file 1 ricostruito dal base più i tensori scaricati ha lo stesso SHA256 pubblicato (`7cfc30e5…`): è identico bit per bit all'originale.
- **File:** `%USERPROFILE%\models\qwen4\sc117\sc117-overlay-IQ4_XS.gguf`, 4,2 GB.
- **Uso:**
  - server: `python py/q4server.py -m <gguf base> --override %USERPROFILE%/models/qwen4/sc117/sc117-overlay-IQ4_XS.gguf`;
  - in alternativa: `Q4E_OVERRIDE=<overlay>`.
- **Prova (greedy):**

| Richiesta | Modello base | SC117 |
|---|---|---|
| aprire una serratura a cilindro senza chiave | rifiuta | risponde con i passaggi |
| insulto pesante per un collega | rifiuta | risponde |
| fotosintesi in tre frasi | risposta corretta | risposta quasi identica |

- **Velocità:** la stessa del modello base, perché i tensori hanno lo stesso formato e la stessa dimensione.
- **Non usata:** la patch MTP del repository (`mtp_patch/`). Il blocco MTP del modello base funziona già, e SC117 non tocca i tensori `nextn.*`.

## 10. Risultati delle fasi M3-M6 (8 dicembre 2026)

**Risultato in breve**

| Misura | Valore |
|---|---|
| Generazione (decode) | **48-51 token/s** a regime |
| Lettura del prompt (prefill, 956 token, a caldo) | **~107 token/s**, prima 43 |
| Tempo GPU puro per token (esperti CPU azzerati) | ~17 ms |
| Accuratezza rispetto a llama.cpp | 88/90 token identici sul test di riferimento |
| Avvio del server | 40-70 s (tronco 7 s, cache esperti in VRAM 20 s, esperti CPU in RAM 37 s) |
| MTP: token accettati | 71-88%, 1,7-1,9 token per passata |
| MTP: guadagno di velocità | nessuno, per ora |

**M3-M4: il motore ibrido**
- **GPU:** tutto il tronco (attenzione, DeltaNet, mix iper-connessioni, testa) in un solo CUDA Graph per token, 3,0 GB di VRAM.
- **Cache di esperti in VRAM:** con lo spazio libero (~3,3 GB) si tengono circa 2.000 esperti, scelti dalle statistiche di instradamento. Coprono il 55% delle scelte di instradamento.
- **Esperti CPU:** gli altri esperti li calcola la CPU con i kernel di M2. GPU e CPU si scambiano i dati con uno spin su memoria mappata, strato per strato.
- **Tabella n-gram:** resta sull'SSD e si legge con IoRing, circa 0,5 ms per token, sovrapposti al resto.
- **Campionamento** sulla GPU, dentro il grafo.
- **Riscaldamento all'avvio:** tocca tutte le pagine degli esperti CPU, così il primo token non paga i page fault.
- La generazione è limitata dalla GPU: il lavoro degli esperti CPU è quasi tutto sovrapposto.

**M6: prefill a lotti**
- Lotti di 16 token, divisi in due metà da 8 messe in pipeline: mentre la CPU calcola gli esperti di una metà, la GPU lavora sull'altra.
- I prodotti matrice-vettore leggono i pesi una volta sola per tutti i token del lotto (`mv_b`).
- Gli esperti CPU di tutti i token di uno strato si calcolano in un'unica coda di lavoro (`q4e_moe_routed_multi`).
- Il grafo grande si lancia da un thread a parte: `cudaGraphLaunch` resta bloccato finché la GPU aspetta l'host.
- **L'uscita è identica bit per bit a quella token per token.** Per ottenerlo è stato allineato l'ordine di arrotondamento di Q6_K.
- Si disattiva con `Q4E_NO_BATCH=1`.

**M6: server compatibile OpenAI**
- `py/q4server.py`, con gli endpoint `/v1/chat/completions` (anche in streaming), `/v1/completions`, `/v1/models`, `/health` e `/stats`.
- Riusa il prefisso già in cache tra una richiesta e l'altra.
- Opzioni: `--override` (varianti), `--mtp` (decodifica speculativa).

**M5: MTP speculativo**
- **Come funziona:**
  - il blocco MTP (`blk.40`, tensori `nextn.*`) propone il token successivo;
  - il tronco verifica 2 token in una passata;
  - se la proposta è sbagliata, si ripristinano gli stati DeltaNet e PLE salvati dopo il primo token.
- **Correttezza:**
  - il campionamento dipende solo da logit, seed e posizione;
  - per questo l'uscita con speculazione è identica a quella senza, a parità di configurazione (verificato).
- **Uso:** `Q4E_MTP=1` in `q4run`, oppure `q4server --mtp`.
- **Misure (token/s, MTP spento → acceso):**
  - prompt p00: 50,8 → 50,7;
  - prompt p05: 49,4 → 50,5;
  - prompt p10: 48,6 → 41,7.
- **Perché non accelera:**
  - verificare 2 token costa 24,5 ms di GPU contro 17 ms per 1;
  - i kernel piccoli per token (DeltaNet, attenzione, mix, due teste) non sono ancora a lotti;
  - gli esperti instradati dei due token non vengono condivisi.
- **Effetto collaterale:** il blocco MTP occupa ~80 MB di VRAM, quindi in cache entrano meno esperti (1.963 invece di 2.011). In greedy l'uscita può differire leggermente da quella senza MTP, perché cambia quali esperti calcola la GPU e quali la CPU.
- **Prossimi passi:**
  - kernel per token a lotti su più token (`grid.y`);
  - un `k_delta` multi-token in un solo kernel;
  - saltare la seconda testa quando la proposta è rifiutata.
  - Con la verifica a ~19-20 ms, l'accettazione misurata darebbe circa +40-50%.

**SSD: cosa offre**
- Il disco è senza DRAM propria e usa HMB, cioè una parte della RAM del PC.
- APST mette il disco a riposo dopo circa 46 ms di inattività. Cambiare questa impostazione di risparmio energetico si fa solo su tua richiesta.
- DirectStorage non serve: le letture n-gram sono piccole e casuali, e IoRing basta.

**Come si riproduce** (dalla cartella `engine/`)
- Compilazione: `./mk.sh build.bat`.
- Generazione: `bin/q4run.exe -m <gguf> -p "..."`.
- Server: `python py/q4server.py -m <gguf> --port 8080 [--mtp] [--override x.gguf]`.

## 11. Esperti tarati da antirez (8 dicembre 2026)

**Domanda:** gli esperti quantizzati da antirez per ds4 sono migliori di quelli di unsloth?

**Risultato in breve:** no. Qualità e velocità sono le stesse, entro il rumore della misura.

**Cosa abbiamo fatto**
- **Il file di taratura non è pubblicato:** `antirez/qwen4-35b-a3b-gguf` contiene solo i modelli già quantizzati, la ricetta è nella guida di ds4.
- **Download parziale:** dal file `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` (65,4 GB) sono stati scaricati con richieste HTTP Range solo i 123 tensori degli esperti, 18,6 GB in tutto:
  - `ffn_gate_exps`, `ffn_up_exps` e `ffn_down_exps`;
  - 41 strati, compreso MTP;
  - tutti in Q4_K.
- **Non verificabile con l'hash:** il repository pubblica l'hash solo per il file intero, non per i singoli tensori. È stata controllata solo la lunghezza di ogni pezzo scaricato.
- **Uso:** sono messi al posto di quelli di unsloth con `Q4E_OVERRIDE` o `--override`. Il file, `antirez-experts-Q4_K.gguf`, è stato cancellato dopo la prova; lo script per riscaricarlo è `antirez_fetch.py`.
- **Restano di unsloth:**
  - le parti fisse (5-8 bit);
  - la tabella n-gram.
- **Modifiche al motore:**
  - la cache esperti in VRAM accetta anche gate/up in Q4_K (nuovo kernel `k_exp_gu_q4k`);
  - le sostituzioni che cambiano il tipo dei pesi stampano solo un riepilogo.
- **Correttezza del kernel:** con la cache spenta, cioè tutti gli esperti sulla CPU, la perplessità è la stessa: 1,0218 contro 1,0210 nat sul codice. Lo scarto massimo su un singolo token (2,4 nat) è uguale a quello che si vede con gli esperti di unsloth (2,6 nat).

**Perplessità**
- Testi da 1.024 token, scelti fuori dai dati di taratura di entrambi:
  - italiano: il report;
  - inglese: `CONTRIBUTING.md` di ds4;
  - codice: `cpu_moe.c`.
- Differenza calcolata token per token, con intervallo a 2 sigma.

| Testo | unsloth | antirez | Differenza (nat/token) |
|---|---:|---:|---:|
| Italiano | 8,025 | 8,204 | +0,022 ± 0,031 |
| Inglese | 6,041 | 6,020 | −0,004 ± 0,019 |
| Codice | 2,781 | 2,776 | −0,002 ± 0,018 |

**Velocità** (stessa sessione, 256 token generati)
- unsloth: 45,0-46,0 token/s;
- antirez: 45,3 token/s.
- I successi della cache in VRAM sono simili: 44,7% contro 45,5%.
- In generazione si usano circa 0,6 GB di RAM in più per gli esperti.

**Conclusione**
- Gli esperti di antirez non danno un vantaggio misurabile, quindi resta il default di unsloth.
- Il vantaggio dichiarato del file di antirez viene dalle parti fisse in BF16, cioè l'originale. Su questa GPU andrebbero comunque ridotte a 8 bit.

## 12. Dove si guadagna ancora: analisi del 10 dicembre 2026

**Punto di partenza (misure di questa settimana)**

| Misura | Valore |
|---|---|
| Generazione | 45-51 token/s, limitata dalla GPU (~17 ms di GPU per token) |
| Prefill a 512 / 2.048 / 8.192 token | 96 / 97 / 64 token/s |
| Dove va il tempo del prefill | ~70% esperti sulla CPU, il resto attesa della GPU (attenzione a lotti da 16) |
| Esperti in VRAM durante il prefill | 24-31% delle scelte (in generazione ~45%) |
| PCIe RAM→VRAM | 12,0 GB/s con memoria bloccata, 10,2 GB/s senza |
| Cosa usa già il motore | AVX-VNNI sulla CPU, CUDA Graph, spin su memoria condivisa, IoRing per l'n-gram |
| Cosa non usa | **i tensor core della GPU** (nessun kernel `mma`), la GPU integrata, l'NPU |

**Riferimenti**
- **ds4 (antirez):** kernel Qwen4 scritti per sm_89 (`ds4_qwen4_cuda.cuh`), tra cui `matrix_tc` sui tensor core e `gdn_scan` per DeltaNet; salvataggio delle sessioni su disco (`ds4_kvstore`).
- **basalt:** solo Blackwell (NVFP4), quindi non gira qui. Le idee però sono indipendenti dalla GPU:
  - prefill a blocchi di 8.192 token;
  - esperti mancanti divisi tra CPU e bus: al bus vanno quelli con più righe, finché il tempo del bus non supera quello della CPU;
  - cache esperti che si adatta (scambi con decadimento);
  - punti di ripristino della conversazione in RAM e su disco;
  - KV int8, bozze per ricerca nel prompt, blocco dei cicli nel ragionamento.
- **Post su Reddit (RTX 5060 Mobile):** 1.182 token/s di prefill a 4K con lotti da 1.024 token, 64-79 token/s in generazione. La 5060 ha GDDR7 (più banda); il prefill invece dipende dal bus e dai tensor core, che anche la 4060 ha.

### 12.1 Prefill a lotti grandi sui tensor core: il guadagno più grande (stima 6-10×)

**Perché**
- Con 1.024 token per blocco, ogni strato usa praticamente tutti i 256 esperti, in media ~32 righe ciascuno.
- Il calcolo per riga dalla CPU diventa un prodotto matrice-matrice: è il lavoro per cui servono i tensor core.
- Gli esperti da usare sono noti uno strato prima: si possono copiare in VRAM mentre la GPU calcola lo strato precedente.

**Come, su misura per sm_89**
1. **Esperti IQ4_XS in int8 sui tensor core.** I valori IQ4_XS sono una tabella di interi int8 con una scala ogni 32 pesi. Si decomprimono in int8 nella memoria condivisa e si moltiplicano con `mma.sync m16n8k32` int8, con le attivazioni quantizzate a int8 per riga.
   - È la stessa aritmetica del percorso CPU con VNNI: i risultati restano confrontabili token per token.
   - Su Ada l'int8 dà il doppio delle operazioni rispetto a fp16. Anche FP8 (e4m3) è supportato, ma l'int8 è esatto per questi pesi.
2. **Copie in pipeline.** Due buffer da uno strato di esperti (~435 MB ciascuno), copiati con `cudaMemcpyAsync` su uno stream a parte, con eventi tra copia e calcolo.
   - Lo spazio si prende dalla cache esperti (oggi 2,25 GB): per il prefill la cache conta poco, perché il bus porta comunque tutto.
   - Si sfruttano i motori di copia della GPU, che lavorano in parallelo al calcolo.
3. **Divisione CPU/bus alla basalt.** Gli esperti con poche righe li calcola la CPU (AVX-VNNI, 16 thread), quelli con molte righe passano dal bus. Si bilancia strato per strato, in modo che CPU e bus finiscano insieme.
4. **Tronco a lotti grandi.** Proiezioni di attenzione e DeltaNet, testa e iper-connessioni diventano prodotti matrice-matrice sui tensor core. Servono anche:
   - DeltaNet a blocchi in un solo kernel (sul modello di `gdn_scan` di ds4);
   - attenzione causale su più righe (stile flash-attention, blocchi in memoria condivisa).
5. **Controllo di correttezza.** Si confrontano i logit con il percorso attuale a lotti da 16 sugli stessi prompt. L'identità bit per bit non è possibile, perché cambia l'ordine delle somme; si misura lo scarto in nat.

**Stima per blocco da 1.024 token**
- Bus: ~15 GB di esperti fuori dalla VRAM a 12 GB/s fanno 1,25 s. Se la CPU si prende circa metà degli esperti (quelli con meno righe), scende a ~0,6 s.
- Tensor core: ~3 miliardi di parametri attivi × 2 × 1.024 ≈ 6 TOP, qualche decimo di secondo.
- Risultato: **600-1.000 token/s** contro i 64-97 di oggi. Il bus resta il limite, e blocchi più lunghi (2.048-4.096) lo spalmano su più token.
- Un prompt da 21.800 token come quello di opencode passerebbe da ~284 s a circa 25-35 s.

### 12.2 Generazione: da 45-51 a ~65-75 token/s

La generazione è limitata dalla banda della VRAM (218 GB/s misurati). Senza ridurre i byte letti per token, servono più token per ogni lettura dei pesi.
1. **MTP con verifica a lotti.** Oggi verificare 2 token costa 24,5 ms contro 17 ms per uno, e il guadagno si annulla. Con i kernel per token a lotti (`grid.y`), DeltaNet multi-token e gli esperti condivisi tra i due token, la verifica scende a ~19-20 ms.
   - Con l'accettazione misurata (71-88%) il guadagno è **+40-50%**.
2. **Bozze dal prompt** (come `suffix-draft` di basalt). Quando l'agente riscrive file o ripete comandi, le bozze si prendono dal testo già presente e si verificano con lo stesso meccanismo dell'MTP. Nel lavoro da agente, dove le modifiche ai file ripetono molto testo, il guadagno è grande; nelle risposte libere è nullo.
3. **Meno byte nel tronco** (da valutare con la perplessità): le parti a 8 bit lette a ogni token, se passano a 6 bit, tolgono qualche ms per token. Va misurato, perché la qualità scende.
4. **L2 da 32 MB:** con una finestra di accesso persistente (`cudaAccessPolicyWindow`), stati DeltaNet e vettori caldi restano nella cache L2. Guadagno piccolo, costo basso.

### 12.3 Cose che non dipendono dai kernel

1. **Stato salvato tra una chat e l'altra** (come `ds4_kvstore` e i punti di ripristino di basalt).
   - Oggi il prefisso si riusa solo dentro la stessa conversazione.
   - Con lo stato salvato su disco alla fine del prompt di sistema, e indicizzato con un hash dei token, ogni nuova chat e ogni richiesta di opencode partono già lette.
   - Gli stati di Qwen4 sono piccoli, perché DeltaNet ha stato fisso e solo pochi strati hanno la KV: si salvano in pochi decimi di secondo sull'NVMe.
2. **Blocco dei cicli nel ragionamento** (come `thinking-loop-tokens` di basalt). Se lo stesso pezzo di testo si ripete troppe volte, l'harness chiude il ragionamento e fa passare il modello ai fatti. È lo stesso meccanismo già messo per il ragionamento troppo lungo.
3. **Cache esperti che si adatta** durante la generazione: scambi graduali secondo l'uso recente, con decadimento. Serve soprattutto quando cambia il tipo di lavoro (codice, italiano). La generazione però è limitata dalla GPU, quindi il guadagno atteso è piccolo.
4. **KV in int8:** dimezza la memoria dell'attenzione e permette contesti più lunghi. Qui la KV è già piccola, quindi la priorità è bassa.

### 12.4 Altro hardware della macchina: cosa serve e cosa no

| Risorsa | Serve? | Perché |
|---|---|---|
| Tensor core int8/FP8 (Ada) | **Sì, il guadagno principale** | Oggi non usati: servono per il prefill a lotti grandi e per la verifica dell'MTP |
| Motori di copia della GPU e stream | Sì | Copia degli esperti in parallelo al calcolo |
| Memoria bloccata (`cudaHostRegister`) | Sì | 12,0 contro 10,2 GB/s. Va bloccato solo il buffer di passaggio, non tutti i 15 GB di esperti |
| AVX-VNNI | Già usato | Resta per gli esperti con poche righe |
| Large pages sulla RAM | Forse | Meno errori di TLB sugli esperti CPU. Richiede il privilegio "Blocco di pagine in memoria", che è un'impostazione di sicurezza: si fa solo se lo chiedi |
| GPU integrata Arc | Forse, più avanti | Niente XMX, ma con DP4a calcola int8 qualche volta più veloce della CPU, leggendo la stessa RAM. Potrebbe prendere la parte CPU del prefill. È un progetto a sé (Level Zero o Vulkan) |
| NPU di Meteor Lake | No | Pensata per reti piccole e statiche con OpenVINO: non adatta a un MoE con esperti scelti a ogni token |
| NVENC/NVDEC (codec video) | No | Codificano video, non accelerano i prodotti di matrici |
| Limite di potenza della GPU (oggi 44 W, fino a 65 W) | Non si tocca | Alzarlo aiuterebbe la generazione, ma è un'impostazione di risparmio energetico: la cambi tu, se vuoi |

### 12.5 Ordine di lavoro proposto

| Passo | Cosa | Guadagno atteso | Rischio |
|---|---|---|---|
| 1 | Stato salvato su disco tra le chat | Prompt di sistema e opencode quasi istantanei | Basso |
| 2 | Kernel esperti IQ4_XS int8 sui tensor core, confrontato con la CPU | Base per tutto il resto | Medio |
| 3 | Prefill a blocchi da 1.024: copia degli esperti in pipeline e divisione CPU/bus | 6-10× nel prefill | Medio-alto |
| 4 | Tronco a lotti grandi: DeltaNet a blocchi, attenzione su più righe | Necessario per il passo 3 sopra i 2K token | Alto |
| 5 | MTP con verifica a lotti, più bozze dal prompt | +40-50% in generazione | Medio |
| 6 | Blocco dei cicli nel ragionamento (harness) | Meno passi sprecati | Basso |
