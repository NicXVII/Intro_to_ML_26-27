# Challenge 1: cosa viene fatto e come

Guida di ripasso a [challenge_one.ipynb](challenge_one.ipynb). Segue l'ordine del notebook; i numeri tra parentesi quadre sono le posizioni delle celle, contando da 0. I risultati completi sono in [report.md](report.md).

## In breve

Il problema è decidere a quale di due classi appartiene una banconota, partendo da quattro numeri estratti dalla sua immagine. Il notebook:

1. pulisce i dati e mette da parte 372 esempi di test;
2. esplora il training senza usare le etichette per l'addestramento (PCA, k-means, t-SNE, DBSCAN);
3. addestra logistic regression, alberi di decisione, Naive Bayes e k-NN, scegliendo gli iperparametri con la cross-validation;
4. confronta i modelli sul test.

**Risultato:** k-NN, alberi e logistic regression sbagliano da 1 a 5 esempi su 372, Naive Bayes 52. Le classi sono ben separate, ma non formano due gruppi compatti: per questo k-means non le trova.

## 1. Preparazione dei dati [5-14]

**Le feature.** `variance`, `skewness`, `curtosis` ed `entropy` descrivono l'immagine (le prime tre dopo una trasformata wavelet). Attenzione al nome: `skewness` è una feature, mentre `X_train.skew()` calcola l'asimmetria della distribuzione di ogni feature.

**Controlli [8].** Nessun valore mancante e classi solo 0 e 1. Ci sono 24 righe duplicate, eliminate *prima* dello split: altrimenti la stessa riga potrebbe stare sia nel training sia nel test, rendendo il test troppo facile. Restano 1348 righe.

**Outlier [9-11].** Con la regola IQR un valore è sospetto se sta fuori da [Q1 − 1.5·IQR, Q3 + 1.5·IQR], dove IQR = Q3 − Q1. I 59 casi di `curtosis` sono tutti di classe 1: sono informazione utile, non errori, quindi si tengono.

**Split [12].** 976 esempi di training e 372 di test, con due accorgimenti:

- `shuffle=True`: nel file ci sono prima tutte le righe di classe 0 e poi quelle di classe 1. Senza mescolare, il test conterrebbe una sola classe.
- `stratify=y`: mantiene le stesse proporzioni delle classi nelle due parti.

**Scaling [16].** `StandardScaler` porta ogni feature a media 0 e deviazione standard 1. Serve ai metodi che usano distanze, varianze o penalità sui pesi: PCA, k-means, DBSCAN, t-SNE, k-NN e logistic regolarizzata. Non serve ad alberi e Gaussian Naive Bayes. Media e deviazione si calcolano solo sul training, per non far trapelare informazioni dal test (*data leakage*).

## 2. Unsupervised learning [15-34]

Qui gli algoritmi non vedono le classi. Le etichette servono dopo, per colorare i grafici e misurare la corrispondenza tra cluster e classi.

**La metrica: ARI.** L'Adjusted Rand Index confronta due raggruppamenti: vale 1 se coincidono e circa 0 se l'accordo è casuale. Non dipende dai nomi dei cluster.

### PCA, implementata a mano [17-20]

Cerca le direzioni lungo cui i dati variano di più:

1. centra i dati;
2. calcola la matrice di covarianza;
3. ne trova autovettori (le direzioni) e autovalori (la varianza lungo ciascuna);
4. li ordina per varianza decrescente e proietta i dati.

Servono 3 componenti per il 95% della varianza. Su PC1-PC2 le classi si sovrappongono: la PCA conserva la varianza, non la separazione tra classi, che non conosce.

### k-means, implementato a mano [21-27]

1. sceglie k punti a caso come centroidi;
2. assegna ogni punto al centroide più vicino;
3. sposta ogni centroide nella media dei suoi punti;
4. ripete finché i centroidi non si muovono più.

Con k = 2 ottiene ARI 0.018, sia su PC1-PC2 sia su tutte le feature: quasi come tirare a caso. Il motivo è che k-means cerca gruppi compatti e tondeggianti attorno a un centro, e le classi non hanno quella forma.

### t-SNE [29-30]

Proietta i dati in 2D cercando di tenere vicini i punti che erano vicini. La `perplexity` (provata a 5, 30 e 70) indica all'incirca quanti vicini considerare. Nei grafici le classi occupano regioni quasi del tutto distinte. È uno strumento visivo: le distanze tra gruppi lontani non vanno interpretate.

### DBSCAN [32-34]

Unisce le zone dense: un punto è centrale se ha almeno `min_samples` punti (5, lui compreso) entro distanza `eps`. I punti isolati diventano rumore. Non richiede il numero di cluster e trova forme qualsiasi.

Con `eps = 0.5` trova 12 cluster e ARI 0.668. I cluster sono quasi puri, ma ogni classe è divisa in più pezzi e questo abbassa l'ARI. Due cautele: il risultato cambia molto con `eps`, e 0.5 risulta il migliore in base all'ARI, cioè usando le etichette.

## 3. Supervised learning [35-47]

**Cross-validation.** Il training è diviso in 5 parti: a turno si addestra su 4 e si valuta sulla quinta, poi si fa la media. Serve a scegliere gli iperparametri senza toccare il test. La `Pipeline` rifà lo scaling dentro ogni fold, evitando il leakage.

**Regolarizzazione.** Limita la complessità del modello. Se è troppo semplice non cattura la struttura (*underfitting*), se è troppo complesso impara anche il rumore (*overfitting*).

| Modello | Cosa controlla la complessità | Valore scelto |
|---|---|---|
| Logistic regression | `C`: più è piccolo, più si regolarizza | 1 |
| ID3 | numero di bin | 6 |
| Albero scikit-learn | `max_depth` | 7 |
| Naive Bayes | quasi nulla (solo `var_smoothing`, non toccato) | predefinito |
| k-NN | `k`: più è grande, più il modello è semplice | 1 |

### Logistic regression [37]

Calcola una somma pesata delle feature e la trasforma in probabilità con la sigmoide. La frontiera è lineare.

Il massimo in cross-validation è a `C = 1000`, ma si sceglie `C = 1`: il valore più piccolo entro una deviazione standard dal massimo. A prestazioni simili si preferisce il modello più semplice.

### ID3, implementato a mano [40-42]

A ogni nodo sceglie la feature con il maggiore *information gain*, cioè quella che riduce di più l'entropia (il disordine delle classi). Crea un ramo per ogni valore e ripete finché il nodo è puro o finiscono le feature. Ogni feature si usa al massimo una volta per percorso; se incontra un valore mai visto, risponde con la classe più frequente.

ID3 è pensato per feature categoriche. Con numeri continui quasi ogni valore è unico, quindi nel test cade quasi sempre nel caso "mai visto" (accuracy circa 0.55, come la baseline). La soluzione è `KBinsDiscretizer`, che divide ogni feature in 6 intervalli con circa lo stesso numero di esempi: l'accuracy sale a 0.9946.

> Il commento nella cella [42] descrive la versione senza discretizzazione, non quella finale.

### Albero di scikit-learn [43]

Usa CART con criterio entropia. A differenza di ID3 fa split binari su soglie (`variance <= 0.3`, per esempio), quindi gestisce direttamente i numeri continui e può riusare la stessa feature.

### Gaussian Naive Bayes [45]

Applica il teorema di Bayes con due ipotesi forti: dentro ogni classe le feature sono indipendenti e hanno distribuzione gaussiana. Probabilmente qui non reggono: `skewness` e `curtosis` hanno correlazione −0.79 (misurata su tutto il training) e alcune distribuzioni sono asimmetriche. È il modello peggiore, con 52 errori.

### k-NN [47]

Non costruisce una formula: assegna a un nuovo punto la classe più comune tra i `k` esempi di training più vicini. Con `k = 1` copia la classe del vicino più prossimo. Di solito è una scelta a rischio di overfitting; qui funziona perché le classi sono localmente ben separate, come conferma la cross-validation (0.998).

## 4. Valutazione [48-49]

Precision, recall e F1 considerano positiva la classe 1:

- **Accuracy:** quota di risposte corrette.
- **Precision:** tra gli esempi predetti 1, quanti lo sono davvero.
- **Recall:** tra i veri 1, quanti sono stati trovati.
- **F1:** media armonica di precision e recall.

La **baseline** risponde sempre con la classe più frequente (accuracy 0.548): è il minimo da superare.

| Modello | Accuracy | F1 | Errori su 372 |
|---|---|---|---|
| Baseline | 0.5484 | 0.0000 | 168 |
| Logistic regression | 0.9866 | 0.9853 | 5 |
| ID3 | 0.9946 | 0.9941 | 2 |
| Albero scikit-learn | 0.9946 | 0.9940 | 2 |
| Naive Bayes | 0.8602 | 0.8488 | 52 |
| k-NN | 0.9973 | 0.9970 | 1 |

**Come leggerla.** Un errore vale circa lo 0.27% di accuracy: tra i modelli migliori la differenza è di pochi esempi e non basta per proclamare un vincitore. Naive Bayes è invece nettamente peggiore.

**Il filo conduttore.** Le classi formano gruppi densi e localmente puri, ma non due blocchi compatti. Questo spiega insieme il fallimento di k-means, i buoni risultati di DBSCAN e t-SNE e l'ottimo k-NN. Anche una frontiera lineare funziona bene, purché usi tutte e quattro le feature e non solo PC1-PC2.

## 5. Domande probabili

**Hai normalizzato prima o dopo lo split?** Dopo, con lo scaler calcolato solo sul training e, per logistic e k-NN, dentro ogni fold.

**Perché l'accuracy come metrica?** Le classi sono abbastanza bilanciate (circa 55% e 45%). Precision, recall e F1 completano il quadro distinguendo i tipi di errore.

**Perché non hai tolto gli outlier?** Quelli di `curtosis` sono tutti nella classe 1: toglierli eliminerebbe quasi il 10% di quella classe, e proprio esempi caratteristici.

**k = 1 non è overfitting?** L'accuracy sul training è 1 per costruzione e non dice nulla. Contano cross-validation e test, entrambi sopra 0.99. Anche k = 3 e k = 5 sono compatibili entro una deviazione standard.

**Perché la regola "entro una deviazione standard" solo per la logistic?** È un'incoerenza del notebook: per gli altri modelli si prende il massimo della cross-validation. Applicarla anche a k-NN porterebbe a un `k` più grande.

**La PCA aiuterebbe Naive Bayes?** Forse: rende le feature non correlate sull'insieme dei dati, ma non garantisce l'indipendenza dentro ogni classe. Non è stato provato.

**Quali sono i limiti?** Un solo split, un test piccolo, solo quattro feature e dati raccolti in un'unica condizione. Le prestazioni su banconote o macchine diverse non sono garantite.

**Come miglioreresti?** Feature polinomiali per la logistic, random forest al posto del singolo albero, trasformazione Yeo-Johnson per Naive Bayes.
