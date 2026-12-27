# Challenge 1: classificazione di banconote (banknote authentication)

**Autore:** Nicolas Diminich SM3201661

## 1. Obiettivo e dati

Classificazione binaria di banconote a partire da quattro feature continue, estratte con la trasformata wavelet da immagini di banconote autentiche e contraffatte: `variance`, `skewness`, `curtosis`, `entropy`.

| | Classe 0 | Classe 1 | Totale |
|---|---|---|---|
| Dataset originale | 762 | 610 | 1372 |
| Dopo la rimozione dei duplicati | 738 | 610 | 1348 |
| Training | 534 | 442 | 976 |
| Test | 204 | 168 | 372 |

La classe positiva per precision, recall e F1 è la **classe 1**.

## 2. Pretreatment

- **Valori mancanti:** nessuno.
- **Duplicati:** 24 righe, rimosse prima dello split.
- **Split:** 372 esempi di test, con shuffle e stratificazione (`random_state=42`), uguale per tutti i modelli.
- **Validazione:** cross-validation stratificata a 5 fold, solo sul training.

Statistiche sul training:

| Feature | Media | Dev. std | Min | Max | Asimmetria |
|---|---|---|---|---|---|
| variance | 0.514 | 2.837 | -7.042 | 6.563 | -0.177 |
| skewness | 1.949 | 5.820 | -13.773 | 12.952 | -0.437 |
| curtosis | 1.305 | 4.371 | -5.286 | 17.927 | 1.138 |
| entropy | -1.164 | 2.103 | -8.548 | 2.450 | -1.042 |

![Distribuzioni delle feature per classe](figure/distribuzioni.png)

![Pairplot delle feature](figure/pairplot.png)

### 2.1 Scaling e ordinamento

<!-- Lo scaling serve? Per quali modelli e perché?
     I dati originali sono ordinati per classe? Che problema crea e come è stato risolto? -->
> **Commento:** Scaling. Le feature hanno scale diverse: la deviazione standard va da circa 2.1 (entropy) a 5.8 (skewness). Lo scaling serve ai metodi basati su distanze o varianze (PCA, k-means, DBSCAN, t-SNE, k-NN), perché altrimenti le feature con valori più ampi pesano di più, e alla logistic regression regolarizzata, perché la penalità sui pesi dipende dalle unità di misura. Non serve agli alberi, che dividono una feature alla volta, né a Gaussian Naive Bayes, che stima media e varianza separatamente per ogni feature. Si usa StandardScaler, calcolato solo sul training (in cross-validation dentro la Pipeline) per evitare data leakage.
Ordinamento. Nel file originale gli esempi sono ordinati per classe: prima tutti quelli di classe 0, poi tutti quelli di classe 1. Dividendo i dati in ordine, training e test (o i fold della cross-validation) avrebbero proporzioni molto diverse, fino a contenere una sola classe, e la valutazione non sarebbe affidabile. Il problema è risolto mescolando i dati e stratificando per classe, sia nello split (stratify, shuffle=True) sia nella cross-validation (StratifiedKFold con shuffle=True).

### 2.2 Outlier

Regola IQR, calcolata sui 1348 esempi senza duplicati. Le righe con almeno un potenziale outlier sono 91; nessuna è stata rimossa.

| Feature | Classe 0 | Classe 1 |
|---|---|---|
| variance | 0 | 0 |
| skewness | 0 | 0 |
| curtosis | 0 | 59 (9.67%) |
| entropy | 15 (2.03%) | 17 (2.79%) |

![Potenziali outlier per feature e classe](figure/outlier_per_feature.png)

<!-- In quale classe si concentrano? Perché tenerli? -->
> **Commento:** Commento: I potenziali outlier di curtosis sono valori alti presenti solo in classe 1 (59 esempi, 9.67% della classe): portano informazione utile per distinguere le classi. Quelli di entropy sono valori bassi, presenti in entrambe le classi in percentuali simili (2.03% e 2.79%), e sono compatibili con la coda di una distribuzione asimmetrica. Non ci sono elementi per considerarli rumore o errori di misura, quindi nessuna riga è stata rimossa: si sarebbero persi esempi validi. La regola è usata solo a scopo esplorativo e, non avendo modificato i dati, non influenza la valutazione sul test.

### 2.3 Correlazioni

| | variance | skewness | curtosis | entropy |
|---|---|---|---|---|
| **variance** | 1.000 | 0.293 | -0.392 | 0.261 |
| **skewness** | 0.293 | 1.000 | -0.793 | -0.512 |
| **curtosis** | -0.392 | -0.793 | 1.000 | 0.313 |
| **entropy** | 0.261 | -0.512 | 0.313 | 1.000 |

<!-- Quali coppie sono più correlate? Che conseguenze ci si aspetta per Naive Bayes? -->
> **Commento:** La coppia più correlata è skewness–curtosis (−0.79), seguita da skewness–entropy (−0.51). Gaussian Naive Bayes assume che le feature siano indipendenti data la classe, ma la correlazione tra skewness e curtosis resta forte anche dentro ciascuna classe (−0.76 in classe 0, −0.90 in classe 1). Le due feature portano informazione in parte ridondante, che il modello conta come due indizi distinti. Ci si aspetta quindi un Naive Bayes svantaggiato rispetto agli altri modelli.

## 3. Unsupervised learning

Tutte le analisi usano il training standardizzato.

### 3.1 PCA

Servono 3 componenti per spiegare almeno il 95% della varianza.

![Proiezione su PC1 e PC2](figure/pca.png)

![Varianza spiegata cumulata](figure/varianza_cumulata.png)

<!-- Le classi sono linearmente separabili su PC1-PC2? Perché la PCA può non separarle? -->
> **Commento:** Su PC1-PC2 le classi si sovrappongono e non sono separabili con una retta, anche se le due componenti spiegano circa l'87% della varianza.Essendo pca un metodo non supervisionatosceglie le direzioni di massima varianza senza conoscere le etichette, spesso non coincidono con le direzioni che separano meglio le classi.

### 3.2 k-means (k = 2)

| Spazio | ARI | Accuracy con il miglior abbinamento |
|---|---|---|
| PC1-PC2 | 0.018 | 0.570 |
| Tutte le feature | 0.018 | 0.570 |

![k-means su PC1 e PC2](figure/kmeans_2pc.png)

![k-means su tutte le feature](figure/kmeans_tutte.png)

<!-- I cluster corrispondono alle classi? (classe più frequente: 0.547)
     Cambia qualcosa usando tutte le feature? Che forma di cluster assume k-means? -->
> **Commento:** I cluster non corrispondono alle classi, l'ARI è 0.018 e l'accuracy con il miglior abbinamento è 0.570, poco sopra quella che si ottiene assegnando tutto alla classe più frequente (0.547). Usare la totalita' delle features lascia il risultato invariato. k-means assegna ogni punto al centroide più vicino, cerca gruppi compatti, divisi da un confine lineare, mentre le classi di questo dataset non hanno quella forma.

### 3.3 t-SNE

![t-SNE con perplexity 5, 30 e 70](figure/tsne.png)

<!-- Le classi occupano regioni distinte? Cosa cambia con la perplexity? Quali limiti ha il metodo? -->
> **Commento:**Le due classi occupano regioni quasi del tutto distinte, con pochi punti fuori posto. Con perplexity=5 ogni classe è disposta in molti piccoli frammenti, mentre con 30 e 70 i frammenti si uniscono in gruppi più grandi e collegati, dato che si considera un vicinato più ampio. t-SNE conserva soprattutto la struttura locale, le distanze tra gruppi e le loro dimensioni non sono interpretabili, e il risultato dipende da perplexity e inizializzazione. Serve per visualizzare, non dimostra da solo che le classi siano separabili nello spazio originale.

### 3.4 DBSCAN (min_samples = 5)

| eps | Cluster | Rumore | ARI |
|---|---|---|---|
| 0.3 | 37 | 178 (18.24%) | 0.102 |
| 0.4 | 24 | 53 (5.43%) | 0.410 |
| **0.5** | **12** | **16 (1.64%)** | **0.668** |
| 0.6 | 5 | 3 (0.31%) | 0.021 |
| 0.8 | 1 | 1 (0.10%) | -0.000 |

![k-distance plot](figure/k_distance.png)

<!-- Perché con eps=0.5 va meglio di k-means? Quanto pesa la scelta di eps?
     Nota: eps=0.5 è stato scelto guardando l'ARI, quindi usando le etichette. -->
> **Commento:**
Il risultato dipende molto da eps. Con valori piccoli pochi punti hanno abbastanza vicini, e si ottengono molti cluster e molto rumore (37 cluster con eps=0.3). Con valori grandi le zone dense si collegano tra loro, fino a un unico cluster (eps=0.8). Con eps=0.5 si ottengono 12 cluster e ARI 0.668, molto meglio di k-means: DBSCAN segue gruppi di forma arbitraria, mentre k-means cerca gruppi compatti attorno a un centro. L'ARI non arriva a 1 perché i cluster sono quasi tutti di una sola classe, ma ogni classe è divisa in più gruppi. eps=0.5 è stato scelto guardando l'ARI, quindi usando le etichette: il risultato è ottimistico rispetto a un clustering davvero non supervisionato.
## 4. Supervised learning

Gli iperparametri sono scelti in base all'accuracy in cross-validation sul training.

### 4.1 Logistic Regression

- **Iperparametro:** `C` (inverso della regolarizzazione L2), da 10⁻⁴ a 10⁴.
- **Scelta:** `C = 1`, il valore più piccolo entro una deviazione standard dal massimo (raggiunto con `C = 1000`).

![Effetto di C](figure/logistic_curva_C.png)

<!-- Cosa succede con C piccolo e con C grande? Perché preferire C=1? -->
> **Commento:** Con C molto ottengo una  regolarizzazione forte, i pesi sono quasi nulli e il modello va in underfitting, con un'accuracy vicina alla baseline. Aumentando C i pesi sono più liberi e l'accuracy cresce fino a stabilizzarsi. Il massimo si ottiene con C=1000, ma il guadagno rispetto a C=1 è inferiore a una deviazione standard quindi si è scelto C=1.

### 4.2 Decision tree

**ID3 implementato a mano**, con feature discretizzate in intervalli a frequenza uguale:

| Numero di bin | 3 | 4 | 5 | **6** | 8 | 10 |
|---|---|---|---|---|---|---|
| Accuracy CV | 0.9416 | 0.9775 | 0.9775 | **0.9836** | 0.9795 | 0.9652 |
| Dev. std | 0.0115 | 0.0100 | 0.0069 | **0.0088** | 0.0107 | 0.0060 |

**Albero di scikit-learn** (CART con entropia): `max_depth = 7`, accuracy CV 0.9775. Entrambi gli alberi hanno accuracy 1.0 sul training.

![Effetto di max_depth](figure/albero_curva_depth.png)

<!-- Perché ID3 ha bisogno della discretizzazione? Che effetto hanno numero di bin e profondità?
     C'è overfitting? In cosa differiscono ID3 e CART? -->
> **Commento:** ID3 crea un ramo per ogni valore della feature. Con valori continui, quasi tutti distinti, i rami contengono pochissimi esempi: l'information gain risulta alto, ma l'albero memorizza il training e non sa trattare valori mai visti. Per questo le feature sono discretizzate. Con pochi bin si perde dettaglio (CV 0.942 con 3 bin), con troppi ogni ramo ha meno esempi (0.965 con 10); il valore migliore è 6 (0.984).

Per CART l'accuracy in CV cresce con la profondità fino a max_depth=7 e poi resta costante, perché l'albero non cresce oltre. L'accuracy sul training è 1.0 contro 0.977 in CV: c'è un leggero overfitting, ma aumentare il limite di profondità non peggiora la validazione. ID3 usa rami multipli su feature discretizzate in anticipo, CART fa split binari e sceglie le soglie da sé. I due risultati in CV (0.984 ± 0.009 e 0.977 ± 0.015) sono compatibili entro una deviazione standard.
### 4.3 Gaussian Naive Bayes

Usato con i parametri predefiniti, senza ricerca di iperparametri. Accuracy CV: 0.8412 ± 0.0362.

<!-- Perché è il modello peggiore? Le ipotesi (indipendenza condizionale, distribuzioni gaussiane) reggono?
     Si può regolarizzare? -->
> **Commento:** Gaussian Naive Bayes è il modello peggiore (accuracy 0.860, 52 errori sul test), probabilmente perché entrambe le sue ipotesi sono violate. Le feature non sono indipendenti data la classe, in particolare skewness e curtosis. Inoltre diverse distribuzioni non sono gaussiane: skewness ha più picchi, mentre curtosis ed entropy sono asimmetriche. Il modello non ha un vero parametro di regolarizzazione: var_smoothing serve alla stabilità numerica ed è stato lasciato al valore predefinito.
### 4.4 k-NN

- **Iperparametro:** `k` dispari da 1 a 19.
- **Scelta:** `k = 1`, accuracy CV 0.9980 ± 0.0041.

![Effetto di k](figure/knn_curva_k.png)

<!-- Che ruolo ha k nella regolarizzazione? k=1 è una scelta affidabile o c'è rischio di overfitting? -->
> **Commento:**k controlla la regolarizzazione: un valore piccolo dà un confine frastagliato, che segue i singoli punti, uno grande un confine più liscio. Con k=1 l'accuracy sul training puo essere unicamente 1, il punto piu' vicino a se e proprio se stessi, quindi non è informativa. Cross-validation (0.998) e test (0.997), calcolati su esempi non in memoria, mostrano che il modello generalizza bene su dati di questo tipo. Le prestazioni variano poco con k (circa 0.994–0.998) e i valori provati sono compatibili entro una deviazione standard. È stato scelto il massimo, k=1.
## 5. Confronto finale sul test set

| Modello | Accuracy CV | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Baseline (classe più frequente) | 0.5471 ± 0.0021 | 0.5484 | 0.0000 | 0.0000 | 0.0000 |
| Logistic Regression (C = 1) | 0.9949 ± 0.0056 | 0.9866 | 0.9711 | 1.0000 | 0.9853 |
| ID3 (6 bin) | 0.9836 ± 0.0088 | 0.9946 | 0.9882 | 1.0000 | 0.9941 |
| Decision tree (CART, entropia) | 0.9775 ± 0.0147 | 0.9946 | 1.0000 | 0.9881 | 0.9940 |
| Gaussian Naive Bayes | 0.8412 ± 0.0362 | 0.8602 | 0.8295 | 0.8690 | 0.8488 |
| **k-NN (k = 1)** | **0.9980 ± 0.0041** | **0.9973** | **0.9941** | **1.0000** | **0.9970** |

Errori sui 372 esempi di test:

| Modello | Veri negativi | Falsi positivi | Falsi negativi | Veri positivi | Errori totali |
|---|---|---|---|---|---|
| Baseline | 204 | 0 | 168 | 0 | 168 |
| Logistic Regression | 199 | 5 | 0 | 168 | 5 |
| ID3 | 202 | 2 | 0 | 168 | 2 |
| Decision tree (CART) | 204 | 0 | 2 | 166 | 2 |
| Gaussian Naive Bayes | 174 | 30 | 22 | 146 | 52 |
| k-NN | 203 | 1 | 0 | 168 | 1 |

### 5.1 Prestazioni dei modelli

<!-- Quali modelli battono la baseline e di quanto? Le differenze tra i migliori sono significative?
     (1 errore = circa 0.27% di accuracy) I risultati sul test sono coerenti con la CV? -->
> **Commento:**Tutti i modelli superano nettamente la baseline (accuracy 0.548): Naive Bayes arriva a 0.860, gli altri sono tutti sopra 0.98. Il k-NN ha il risultato migliore (1 errore), ma le differenze con ID3 e CART (2 errori) e con la logistic (5) sono di pochi esempi su 372, e con un altro split la classifica tra questi modelli potrebbe cambiare. Il distacco di Naive Bayes (52 errori) è invece troppo grande per dipendere dallo split: deriva dalle ipotesi del modello. I risultati sul test sono coerenti con la cross-validation, con scarti di circa due punti al massimo.

### 5.2 Tipo di errore

<!-- Che cosa rappresenta la classe 1? Costa di più un falso positivo o un falso negativo?
     Quale modello conviene di conseguenza? -->
> **Commento:** La classe 1 è trattata come positiva. La descrizione dei dati usata non specifica se corrisponda alle banconote false, quindi l'analisi assume che sia così: un falso positivo è una banconota vera scartata, un falso negativo una falsa accettata. Si considera più grave il falso positivo, ad esempio dove rifiutare banconote vere blocca il servizio ai clienti: è preferibile il CART, l'unico senza falsi positivi

### 5.3 Collegamento con l'unsupervised learning

<!-- PCA, k-means, t-SNE e DBSCAN facevano prevedere questi risultati?
     Perché k-means fallisce mentre k-NN funziona bene? -->
> **Commento:** t-SNE e DBSCAN mostravano che le classi formano gruppi densi e quasi puri, anche se numerosi e di forma irregolare. Questo faceva prevedere buoni risultati per i metodi locali, come il k-NN, che decide in base agli esempi vicini. k-means fallisce perché cerca due gruppi compatti attorno a due centri, senza usare le etichette, e le classi non sono fatte così. Il suo fallimento, come la sovrapposizione su PC1-PC2, non implica che il problema sia difficile per un modello supervisionato: la logistic, con un confine lineare sulle quattro feature, raggiunge 0.987.

### 5.4 Possibili miglioramenti

<!-- Es. feature polinomiali per la logistic, random forest, trasformazione Yeo-Johnson per Naive Bayes -->
> **Commento:** Per Gaussian Naive Bayes si può applicare la PCA prima del modello, che rende le feature non correlate (ma non necessariamente indipendenti data la classe, né gaussiane): in cross-validation l'accuracy passa da 0.841 a 0.977.

## 6. Conclusioni

<!-- 3-5 frasi: modello scelto e perché, cosa si è capito dei dati, limiti principali -->
> Si sceglie il CART (max_depth=7): sul test ha accuracy 0.995 e precision 1, cioè nessun falso positivo, l'errore ritenuto più grave, con 2 falsi negativi; inoltre le sue regole sono leggibili. Le classi sono ben separate localmente, ma non formano due blocchi compatti: per questo k-means fallisce, mentre k-NN e alberi funzionano molto bene.
I limiti principali: le differenze tra i modelli migliori sono di pochi esempi e possono dipendere dallo split (random_state); il CART è stato preferito guardando i risultati sul test, che quindi per questa scelta sono una stima ottimistica, e in cross-validation è il più basso dopo Naive Bayes (0.977); il dataset è piccolo, con sole quattro feature.
