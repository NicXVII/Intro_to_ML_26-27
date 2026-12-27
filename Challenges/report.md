# Challenge 1: classificazione di banconote (banknote authentication)

**Autore:** _da completare_  
**Data:** _da completare_  
**Codice:** [challenge_one.ipynb](challenge_one.ipynb)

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
> **Commento:** _da scrivere_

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
> **Commento:** _da scrivere_

### 2.3 Correlazioni

| | variance | skewness | curtosis | entropy |
|---|---|---|---|---|
| **variance** | 1.000 | 0.293 | -0.392 | 0.261 |
| **skewness** | 0.293 | 1.000 | -0.793 | -0.512 |
| **curtosis** | -0.392 | -0.793 | 1.000 | 0.313 |
| **entropy** | 0.261 | -0.512 | 0.313 | 1.000 |

<!-- Quali coppie sono più correlate? Che conseguenze ci si aspetta per Naive Bayes? -->
> **Commento:** _da scrivere_

## 3. Unsupervised learning

Tutte le analisi usano il training standardizzato.

### 3.1 PCA

Servono 3 componenti per spiegare almeno il 95% della varianza.

![Proiezione su PC1 e PC2](figure/pca.png)

![Varianza spiegata cumulata](figure/varianza_cumulata.png)

<!-- Le classi sono linearmente separabili su PC1-PC2? Perché la PCA può non separarle? -->
> **Commento:** _da scrivere_

### 3.2 k-means (k = 2)

| Spazio | ARI | Accuracy con il miglior abbinamento |
|---|---|---|
| PC1-PC2 | 0.018 | 0.570 |
| Tutte le feature | 0.018 | 0.570 |

![k-means su PC1 e PC2](figure/kmeans_2pc.png)

![k-means su tutte le feature](figure/kmeans_tutte.png)

<!-- I cluster corrispondono alle classi? (classe più frequente: 0.547)
     Cambia qualcosa usando tutte le feature? Che forma di cluster assume k-means? -->
> **Commento:** _da scrivere_

### 3.3 t-SNE

![t-SNE con perplexity 5, 30 e 70](figure/tsne.png)

<!-- Le classi occupano regioni distinte? Cosa cambia con la perplexity? Quali limiti ha il metodo? -->
> **Commento:** _da scrivere_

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
> **Commento:** _da scrivere_

## 4. Supervised learning

Gli iperparametri sono scelti in base all'accuracy in cross-validation sul training.

### 4.1 Logistic Regression

- **Iperparametro:** `C` (inverso della regolarizzazione L2), da 10⁻⁴ a 10⁴.
- **Scelta:** `C = 1`, il valore più piccolo entro una deviazione standard dal massimo (raggiunto con `C = 1000`).

![Effetto di C](figure/logistic_curva_C.png)

<!-- Cosa succede con C piccolo e con C grande? Perché preferire C=1? -->
> **Commento:** _da scrivere_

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
> **Commento:** _da scrivere_

### 4.3 Gaussian Naive Bayes

Usato con i parametri predefiniti, senza ricerca di iperparametri. Accuracy CV: 0.8412 ± 0.0362.

<!-- Perché è il modello peggiore? Le ipotesi (indipendenza condizionale, distribuzioni gaussiane) reggono?
     Si può regolarizzare? -->
> **Commento:** _da scrivere_

### 4.4 k-NN

- **Iperparametro:** `k` dispari da 1 a 19.
- **Scelta:** `k = 1`, accuracy CV 0.9980 ± 0.0041.

![Effetto di k](figure/knn_curva_k.png)

<!-- Che ruolo ha k nella regolarizzazione? k=1 è una scelta affidabile o c'è rischio di overfitting? -->
> **Commento:** _da scrivere_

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
> **Commento:** _da scrivere_

### 5.2 Tipo di errore

<!-- Che cosa rappresenta la classe 1? Costa di più un falso positivo o un falso negativo?
     Quale modello conviene di conseguenza? -->
> **Commento:** _da scrivere_

### 5.3 Collegamento con l'unsupervised learning

<!-- PCA, k-means, t-SNE e DBSCAN facevano prevedere questi risultati?
     Perché k-means fallisce mentre k-NN funziona bene? -->
> **Commento:** _da scrivere_

### 5.4 Possibili miglioramenti

<!-- Es. feature polinomiali per la logistic, random forest, trasformazione Yeo-Johnson per Naive Bayes -->
> **Commento:** _da scrivere_

## 6. Conclusioni

<!-- 3-5 frasi: modello scelto e perché, cosa si è capito dei dati, limiti principali -->
> _Da scrivere_
