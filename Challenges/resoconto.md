# Resoconto: Challenge 1 (banknote authentication)

Verifica di `challenge_one.ipynb` rispetto alla consegna contenuta nel notebook e a `guideline.md`.

## Esito

**Il codice è corretto e i risultati sono riproducibili, ma la challenge non è ancora completa.** Mancano alcune risposte scritte richieste dalla consegna e tre commenti contengono affermazioni smentite dagli output.

Ho rieseguito tutte le celle in ordine, da zero, su una copia del notebook: nessun errore e gli stessi valori numerici salvati. Il notebook originale non è stato modificato.

| Parte | Codice | Commento scritto |
|---|---|---|
| 1. Pretreatment | corretto | **incompleto**: mancano le risposte su scaling e ordinamento |
| 2. Unsupervised | corretto | PCA e k-means corretti; t-SNE e DBSCAN interpretati in modo troppo debole |
| 3. Supervised | corretto, tutti e 4 i modelli presenti | **da correggere** (ID3); manca Naive Bayes |
| 4. Confronto finale | corretto, con baseline | **da correggere** (conteggio degli errori, legame con l'unsupervised) |

## Risultati verificati (test set, 372 esempi)

| Modello | Accuracy CV | Accuracy | Precision | Recall | F1 | Errori |
|---|---|---|---|---|---|---|
| Baseline | 0.5471 ± 0.0021 | 0.5484 | 0.0000 | 0.0000 | 0.0000 | 168 |
| Logistic Regression (C=1) | 0.9949 ± 0.0056 | 0.9866 | 0.9711 | 1.0000 | 0.9853 | 5 |
| ID3 (6 bin) | 0.9836 ± 0.0088 | 0.9946 | 0.9882 | 1.0000 | 0.9941 | 2 |
| Decision Tree (CART, entropia) | 0.9775 ± 0.0147 | 0.9946 | 1.0000 | 0.9881 | 0.9940 | 2 |
| Gaussian NB | 0.8412 ± 0.0362 | 0.8602 | 0.8295 | 0.8690 | 0.8488 | 52 |
| k-NN (k=1) | 0.9980 ± 0.0041 | 0.9973 | 0.9941 | 1.0000 | 0.9970 | 1 |

## Cosa è fatto bene

- I 24 duplicati sono rimossi prima dello split.
- Il test è di 372 elementi, stratificato (classe 1: 45.3% nel training, 45.2% nel test), con un solo split per tutti i modelli.
- Non c'è leakage: scaler e discretizzazione sono fittati solo sul training, e dentro ogni fold durante la cross-validation.
- Gli outlier sono analizzati per classe e la scelta di tenerli è motivata.
- PCA, k-means e ID3 sono implementati a mano. Il k-means coincide in sostanza con quello di scikit-learn (ARI ≈ 0.018 in entrambi).
- L'effetto della regolarizzazione è studiato per logistic (C), albero (`max_depth`) e k-NN (k).

## Da correggere

### 1. Commento sull'ID3: descrive una versione precedente

Il testo parla di "una forte riduzione delle prestazioni" perché i valori continui sono trattati come categorie esatte. Questo vale per l'ID3 **senza** discretizzazione, che ho provato: accuracy 0.551, quasi come la baseline. La versione nel notebook usa 6 bin e arriva a 0.9946, come l'albero di scikit-learn. Anche la frase "un albero sklearn generalizza meglio" non è quindi supportata dai risultati.

**Correzione:** spiegare che il problema esisteva sui dati grezzi e che la discretizzazione lo risolve.

### 2. Commento finale: conteggio degli errori

Il testo dice "1, 2 e 3 errori per i modelli migliori". La tabella dà k-NN 1, ID3 2, albero 2, logistic **5**. La conclusione che le differenze siano piccole resta ragionevole, ma i numeri vanno allineati.

### 3. Commento finale: "l'unsupervised learning non recupera direttamente le classi"

È vero per k-means, non per DBSCAN e t-SNE:

- **DBSCAN** (`eps=0.5`): dei 960 punti non classificati come rumore, solo 3 stanno in un cluster dominato dall'altra classe. L'ARI si ferma a 0.668 perché le classi sono divise in 12 cluster, non perché siano mescolate. Va però detto che `eps=0.5` è stato scelto guardando l'ARI, cioè le etichette.
- **t-SNE**: nei grafici le due classi occupano regioni quasi del tutto distinte, con pochi punti fuori posto. Il commento non lo dice.

Questo è il collegamento chiesto dalla consegna: le classi formano gruppi densi e localmente puri, ma non due blocchi sferici. Perciò k-means fallisce e k-NN funziona molto bene.

### 4. Commento sulla PCA: accuracy della logistic non coerente

Il testo riporta 0.992 con quattro feature, la tabella finale 0.9866. Il primo valore si ottiene con C=1000, il secondo con C=1 (quello selezionato). Inoltre il confronto 0.777 / 0.992 non ha codice nel notebook. Con C=1 i valori sono 0.777 (PC1-PC2) e 0.987 (quattro feature): conviene usare questi e aggiungere la cella che li calcola.

## Da aggiungere

1. **Lo scaling serve? Perché?** Il codice lo applica ma la risposta non è scritta. Le scale sono diverse (deviazione standard da circa 2.1 per entropy a 5.8 per skewness): serve per PCA, k-means, DBSCAN, t-SNE, k-NN e logistic regolarizzata, non per alberi e Gaussian NB.
2. **I dati sono ordinati? Che problema crea?** Manca la risposta. Sì: nel file ci sono prima tutte le righe di classe 0 e poi tutte quelle di classe 1. Senza shuffle, split e fold sarebbero sbilanciati. Il codice lo risolve già con `shuffle=True` e la stratificazione.
3. **Commento su Naive Bayes.** È il modello peggiore (52 errori) e non è discusso. Una causa probabile è l'ipotesi di indipendenza condizionale: skewness e curtosis hanno correlazione −0.79 (misurata su tutto il training, non per classe). Anche le distribuzioni non gaussiane possono pesare. Va detto che non ha una vera regolarizzazione, salvo `var_smoothing`.
4. **Quale errore costa di più.** Manca un commento su precision e recall. Va dichiarato quale classe è positiva (nel codice è la 1) e se corrisponde alle banconote false: la descrizione dei dati nel notebook non lo specifica.

## Dettagli minori

- Nel grafico t-SNE la barra dei colori copre il terzo pannello. Basta togliere `plt.tight_layout()` e usare `layout="constrained"` in `plt.subplots`.
- La cella Naive Bayes non ha numero di esecuzione: prima di consegnare, fare *Restart & Run All*.
- La cella [48] contiene solo un import, con un commento che non corrisponde.
- Per logistic e ID3 mancano le confusion matrix, presenti per gli altri modelli e previste da `guideline.md`.
- `n_bins=6` è scritto a mano: è il valore migliore in CV, ma sarebbe meglio ricavarlo da `risultati`.
- Le proposte di miglioramento sono generiche. Più concreto: feature polinomiali per la logistic, random forest, trasformazione Yeo-Johnson per Naive Bayes.

## Priorità

Prima i quattro commenti da correggere, poi le quattro risposte mancanti. Sono quasi solo modifiche al testo: i modelli non vanno rifatti.
